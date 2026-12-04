"""Single-GPU and DDP Sonata pretraining with resumable global data steps.

Reference orchestration: Pointcept Sonata v1m1 (commit 96e109d).
The optimizer, checkpoint format, and LitePT BN-buffer EMA are project adapters.
"""

import copy
import errno
import hashlib
import json
import os
import random
import shutil
import tempfile
import warnings
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from builder import build_dataset, build_model
from registry import TRAINERS
from .data import StepBatchSampler, collate_ssl_views, seed_worker
from .logging import WandbLogger
from .optim import layerwise_parameter_groups
from .schedules import ScalarSchedule


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def move_to_device(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device, non_blocking=True)
    if isinstance(value, dict):
        return {key: move_to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [move_to_device(item, device) for item in value]
    return value


@TRAINERS.register_module()
class SSLTrainer:
    def __init__(self, config, *, model=None, dataset=None):
        self.config = copy.deepcopy(config)
        self.total_steps = int(config["total_steps"])
        self.seed = int(config.get("seed", 42))
        seed_everything(self.seed)
        self.device = torch.device(config.get("device", "cuda"))
        self.world_size = dist.get_world_size() if dist.is_initialized() else 1
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.is_distributed = self.world_size > 1
        self.is_primary = self.rank == 0
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for LitePT's sparse convolutions")
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.model = (build_model(config["model"]) if model is None else model).to(self.device)
        self.dataset = build_dataset(config["dataset"]) if dataset is None else dataset
        feature_dim = getattr(self.dataset, "feature_dim", None)
        model_input_dim = config.get("model", {}).get("backbone", {}).get("in_channels")
        if feature_dim is not None and model_input_dim is not None and feature_dim != model_input_dim:
            raise ValueError(
                f"dataset produces {feature_dim} input channels but backbone.in_channels={model_input_dim}; "
                "enable dataset.rgb for seven-channel XYZ+intensity+RGB inputs"
            )
        self.dataset_size = len(self.dataset)
        initial_sampler = self._make_batch_sampler(start_step=0)
        self.batches_per_epoch = initial_sampler.batches_per_epoch
        self._sampling_plan = copy.deepcopy(getattr(initial_sampler, "progress_config", None))
        self.local_batch_size = config.get("batch_size", 2) // self.world_size
        tokens = getattr(self.dataset, "sample_tokens", None)
        self._dataset_fingerprint = (
            hashlib.sha256(json.dumps(list(tokens), separators=(",", ":")).encode()).hexdigest()
            if tokens is not None else None
        )
        self.save_every_epoch = config.get("save_every_epoch", True)
        if not isinstance(self.save_every_epoch, bool):
            raise ValueError("save_every_epoch must be a boolean")
        self._stop_requested = False
        self._stop_reason = None
        optimizer_cfg = dict(config.get("optimizer", {}))
        optimizer_type = optimizer_cfg.pop("type", "AdamW")
        if optimizer_type != "AdamW":
            raise ValueError("The training recipe currently supports AdamW")
        optimizer_cfg.setdefault("lr", 1e-4)
        optimizer_cfg.setdefault("weight_decay", 0.04)
        layer_decay = optimizer_cfg.pop("layer_decay", None)
        parameters = (p for p in self.model.student.parameters() if p.requires_grad)
        if layer_decay is not None:
            parameters = layerwise_parameter_groups(
                self.model.student, optimizer_cfg["lr"], layer_decay
            )
        self.optimizer = torch.optim.AdamW(parameters, **optimizer_cfg)
        lr_cfg = dict(config.get("lr_schedule", {}))
        schedule_type = lr_cfg.pop("type", "ScalarSchedule")
        self.lr_scheduler = None
        self.lr_schedule = None
        if schedule_type == "OneCycleLR":
            # Construction installs step-zero LR and Adam beta1. The scheduler
            # advances only after successful optimizer updates, matching the
            # official trainer's AMP-overflow guard. Data curricula use step.
            self.lr_scheduler = torch.optim.lr_scheduler.OneCycleLR(
                self.optimizer,
                max_lr=[group["lr"] for group in self.optimizer.param_groups],
                total_steps=self.total_steps, **lr_cfg,
            )
        elif schedule_type == "ScalarSchedule":
            self.lr_schedule = ScalarSchedule(
                self.total_steps, optimizer_cfg["lr"],
                final_value=lr_cfg.get("final_value", 1e-6),
                start_value=lr_cfg.get("start_value", 1e-6),
                warmup_ratio=lr_cfg.get("warmup_ratio", 0.05),
            )
        else:
            raise ValueError(f"Unsupported lr_schedule.type: {schedule_type}")
        wd_cfg = config.get("weight_decay_schedule")
        self.weight_decay_schedule = None
        if wd_cfg is not None:
            wd_cfg = dict(wd_cfg)
            wd_cfg.setdefault("base_value", optimizer_cfg["weight_decay"])
            self.weight_decay_schedule = ScalarSchedule(self.total_steps, **wd_cfg)
        self.temperature_schedule = ScalarSchedule(
            self.total_steps, **config.get("teacher_temperature", {
                "base_value": 0.07, "start_value": 0.04, "warmup_ratio": 0.05,
            })
        )
        self.momentum_schedule = ScalarSchedule(
            self.total_steps, **config.get("teacher_momentum", {
                "base_value": 0.994, "final_value": 1.0,
            })
        )
        self.amp = config.get("amp", "float16")
        if self.amp not in ("none", "float16", "bfloat16"):
            raise ValueError("amp must be none, float16 or bfloat16")
        if self.device.type == "cpu" and self.amp == "float16":
            raise ValueError("CPU smoke models require amp=none or bfloat16")
        self.scaler = torch.cuda.amp.GradScaler(
            enabled=self.device.type == "cuda" and self.amp == "float16"
        )
        self.global_step = 0
        self.optimizer_steps = 0
        self.lr_scheduler_steps = 0
        self.wandb_run_id = None
        self.output_dir = Path(config.get("output_dir", "runs/nuscenes_ssl_litept_s"))
        self._primary_call(lambda: self.output_dir.mkdir(parents=True, exist_ok=True))
        self.distributed_model = self.model
        if self.is_distributed:
            # Check ordered data/config agreement before starting the collective
            # forward path. Rank-local device indices are the only difference.
            signature = dict(self.config, device=self.device.type,
                             data_progress=self.data_progress())
            signatures = [None] * self.world_size
            dist.all_gather_object(signatures, signature)
            if any(value != signatures[0] for value in signatures[1:]):
                raise ValueError("Distributed ranks disagree on configuration or dataset order")
            if any(isinstance(module, torch.nn.modules.batchnorm._BatchNorm)
                   for module in self.model.modules()):
                raise ValueError("Distributed SSL requires the LayerNorm backbone; BatchNorm needs an explicit synchronization policy")
            self.distributed_model = DistributedDataParallel(
                self.model,
                device_ids=[self.device.index] if self.device.type == "cuda" else None,
                broadcast_buffers=False,
                find_unused_parameters=True,
            )
            # Identical initial parameters, independent dropout streams. Loading
            # a checkpoint later restores the saved stream for this rank.
            seed_everything(self.seed + self.rank)

    def _primary_call(self, action):
        """One writer; propagate I/O/logging failures to every waiting rank."""
        if not self.is_distributed:
            return action()
        outcome = [None]
        if self.is_primary:
            try:
                outcome[0] = (True, action())
            except Exception as error:
                outcome[0] = (False, f"{type(error).__name__}: {error}")
        dist.broadcast_object_list(outcome, src=0)
        succeeded, value = outcome[0]
        if not succeeded:
            raise RuntimeError(f"Rank-zero operation failed: {value}")
        return value

    def _all_true(self, condition):
        if not self.is_distributed:
            return bool(condition)
        flag = torch.tensor(int(bool(condition)), device=self.device, dtype=torch.int32)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
        return bool(flag.item())

    def _reduce_metrics(self, metrics):
        if not self.is_distributed:
            return metrics
        keys = sorted(metrics)
        values = torch.tensor([metrics[key] for key in keys], device=self.device,
                              dtype=torch.float64)
        dist.all_reduce(values)
        # Losses are already scaled by global valid views inside the model;
        # averaging the rank scalars gives the global view mean. Counts sum.
        return {key: float(value) if key.endswith(("_matched", "_matched_views"))
                else float(value) / self.world_size for key, value in zip(keys, values)}

    def _next_batch(self, iterator):
        """Make a failed/missing shard fail coherently before model collectives."""
        if not self.is_distributed:
            return next(iterator)
        error, ended, batch = None, False, None
        try:
            batch = next(iterator)
        except StopIteration:
            ended = True
        except Exception as exception:
            error = f"rank {self.rank}: {type(exception).__name__}: {exception}"
        status = torch.tensor([int(error is not None), int(ended)], device=self.device)
        dist.all_reduce(status)
        errors, exhausted = status.tolist()
        if errors:
            messages = [None] * self.world_size
            dist.all_gather_object(messages, error)
            raise RuntimeError("Distributed input failure: " + "; ".join(
                message for message in messages if message))
        if exhausted == self.world_size:
            raise StopIteration
        if exhausted:
            raise RuntimeError("Distributed input shards ended at different global steps")
        return batch

    def _make_batch_sampler(self, *, start_step):
        options = dict(seed=self.seed, start_step=start_step,
                       drop_last=self.config.get("drop_last", False),
                       rank=self.rank, world_size=self.world_size)
        factory = getattr(self.dataset, "make_batch_sampler", None)
        if factory is not None:
            return factory(self.config.get("batch_size", 2), self.total_steps, **options)
        return StepBatchSampler(len(self.dataset), self.config.get("batch_size", 2),
                                self.total_steps, **options)

    def make_loader(self):
        sampler = self._make_batch_sampler(start_step=self.global_step)
        workers = int(self.config.get("num_workers", 4))
        options = {}
        if workers:
            options["prefetch_factor"] = self.config.get("prefetch_factor", 2)
            options["persistent_workers"] = True
            if self.is_distributed:
                # Forking a process after NCCL/Gloo started its threads can
                # deadlock. RGB readers reopen their SQLite handles on spawn.
                options["multiprocessing_context"] = "spawn"
        # Loader seed draws must not advance the model's dropout RNG on resume.
        generator = torch.Generator().manual_seed(self.seed)
        return DataLoader(
            self.dataset, batch_sampler=sampler, num_workers=workers,
            collate_fn=collate_ssl_views, worker_init_fn=seed_worker,
            generator=generator, pin_memory=self.device.type == "cuda", **options,
        )

    def request_stop(self, reason="requested"):
        """Defer a requested stop until a batch finishes; never save in a handler."""
        if not self._stop_requested:
            self._stop_reason = str(reason)
            self._stop_requested = True

    def _check_stop_file(self, stop_file):
        if stop_file is not None and Path(stop_file).exists():
            self.request_stop(f"stop file: {stop_file}")
        if not self._all_true(not self._stop_requested):
            self.request_stop("stop requested by a distributed rank")

    def data_progress(self):
        """Describe the next data batch, independently of AMP-skipped updates."""
        completed_epochs, batches_into_epoch = divmod(self.global_step, self.batches_per_epoch)
        progress = {
            "dataset_size": self.dataset_size,
            "dataset_fingerprint": self._dataset_fingerprint,
            "batch_size": self.config.get("batch_size", 2),
            "drop_last": self.config.get("drop_last", False),
            "batches_per_epoch": self.batches_per_epoch,
            "completed_epochs": completed_epochs,
            "batches_into_epoch": batches_into_epoch,
        }
        if self._sampling_plan is not None:
            progress["sampling_plan"] = copy.deepcopy(self._sampling_plan)
        return progress

    def train_step(self, batch):
        step = int(batch["step"])
        if step != self.global_step:
            raise ValueError(f"Expected planned step {self.global_step}, received {step}")
        if self.lr_schedule is not None:
            lr = self.lr_schedule(step)
            for group in self.optimizer.param_groups:
                group["lr"] = lr * group.get("lr_scale", 1.0)
        if self.weight_decay_schedule is not None:
            weight_decay = self.weight_decay_schedule(step)
            for group in self.optimizer.param_groups:
                group["weight_decay"] = weight_decay
        # Record values used for this update, before advancing OneCycleLR.
        learning_rates = [group["lr"] for group in self.optimizer.param_groups]
        lr = max(learning_rates)
        weight_decay = self.optimizer.param_groups[0]["weight_decay"]
        beta1 = self.optimizer.param_groups[0]["betas"][0]
        temperature = self.temperature_schedule(step)
        momentum = self.momentum_schedule(step)
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        batch = move_to_device(batch, self.device)
        context = nullcontext() if self.amp == "none" else torch.autocast(
            device_type=self.device.type,
            dtype=torch.float16 if self.amp == "float16" else torch.bfloat16,
        )
        with context:
            result = self.distributed_model(batch, teacher_temp=temperature)
            loss = result["loss"]
        if not self._all_true(torch.isfinite(loss).item()):
            raise FloatingPointError(f"Non-finite SSL loss at step {step}")
        match_counts = [v for key, v in result.items() if key.endswith("_matched")]
        has_matches = not match_counts or sum(int(v) for v in match_counts) > 0
        if self.is_distributed:
            flag = torch.tensor(int(has_matches), device=self.device, dtype=torch.int32)
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
            has_matches = bool(flag.item())
        stepped = False
        # Every DDP forward must finish its reducer, even for an all-empty
        # global batch. The loss primitives keep a differentiable zero path.
        if has_matches or self.is_distributed:
            self.scaler.scale(loss).backward()
        if has_matches:
            self.scaler.unscale_(self.optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.model.student.parameters(), self.config.get("gradient_clip", 3.0)
            )
            old_scale = self.scaler.get_scale()
            if self.scaler.is_enabled():
                if self.is_distributed and not self._all_true(torch.isfinite(grad_norm).item()):
                    # Public scaler APIs avoid a local optimizer update when
                    # another rank detected overflow. Reset growth just as the
                    # native found-inf path does, and clear per-step state.
                    self.scaler.update(new_scale=old_scale * self.scaler.get_backoff_factor())
                    scaler_state = self.scaler.state_dict()
                    scaler_state["_growth_tracker"] = 0
                    self.scaler.load_state_dict(scaler_state)
                else:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    stepped = self.scaler.get_scale() >= old_scale
            else:
                if not self._all_true(torch.isfinite(grad_norm).item()):
                    raise FloatingPointError(f"Non-finite gradient at step {step}")
                self.optimizer.step()
                stepped = True
            if stepped:
                self.model.update_teacher(momentum)
                self.optimizer_steps += 1
        else:
            grad_norm = loss.new_zeros(())
        self.global_step = step + 1
        if self.lr_scheduler is not None and stepped:
            self.lr_scheduler.step()
            self.lr_scheduler_steps += 1
        metrics = {key: float(value.detach()) if isinstance(value, torch.Tensor)
                   else float(value) for key, value in result.items()}
        metrics = self._reduce_metrics(metrics)
        metrics.update(step=step, lr=lr, teacher_temp=temperature, ema_momentum=momentum,
                       lr_min=min(learning_rates), lr_max=max(learning_rates),
                       weight_decay=weight_decay, adam_beta1=beta1,
                       grad_norm=float(grad_norm), optimizer_step=stepped,
                       optimizer_steps=self.optimizer_steps,
                       lr_scheduler_steps=self.lr_scheduler_steps)
        return metrics

    def save_checkpoint(self, path=None):
        path = Path(path) if path is not None else self.output_dir / "last.pt"
        rng = self._rng_state()
        distributed_state = None
        if self.is_distributed:
            rank_states = [None] * self.world_size
            dist.all_gather_object(rank_states, rng)
            distributed_state = {"world_size": self.world_size,
                                 "backend": dist.get_backend(),
                                 "local_batch_size": self.local_batch_size,
                                 "rng_by_rank": rank_states}
        state = {
            "format_version": 4 if self.is_distributed else 3, "config": self.config,
            "global_step": self.global_step, "optimizer_steps": self.optimizer_steps,
            "lr_scheduler_steps": self.lr_scheduler_steps,
            "data_progress": self.data_progress(),
            "stop_reason": self._stop_reason,
            "wandb": {"run_id": self.wandb_run_id},
            "model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
            "scaler": self.scaler.state_dict(),
            "lr_scheduler": self.lr_scheduler.state_dict() if self.lr_scheduler is not None else None,
            "rng": rng,
        }
        if distributed_state is not None:
            state["distributed"] = distributed_state
        # All ranks participate in RNG collection; only rank zero serializes.
        return self._primary_call(lambda: self._write_checkpoint(path, state))

    def _rng_state(self):
        rng = {"python": random.getstate(), "numpy": np.random.get_state(),
               "torch": torch.get_rng_state(), "cuda": None}
        if self.is_distributed and self.device.type == "cuda":
            # Do not initialize CUDA contexts on other ranks' visible devices.
            rng["cuda"] = [torch.cuda.get_rng_state(self.device)]
            rng["cuda_current_device_only"] = True
        elif torch.cuda.is_available():
            rng["cuda"] = torch.cuda.get_rng_state_all()
        return rng

    def _write_checkpoint(self, path, state):
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
        temporary = Path(name)
        try:
            with os.fdopen(fd, "wb") as stream:
                torch.save(state, stream)
                stream.flush()
                os.fsync(stream.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        return path

    def _archive_epoch_checkpoint(self, latest):
        return self._primary_call(lambda: self._write_epoch_checkpoint(latest))

    def _write_epoch_checkpoint(self, latest):
        """Retain a complete epoch snapshot without serializing the state twice.

        Subsequent atomic replacements of last.pt leave this inode untouched.
        A copy fallback supports checkpoint subdirectories on another filesystem.
        """
        epoch = self.global_step // self.batches_per_epoch
        path = self.output_dir / "checkpoints" / f"epoch_{epoch:04d}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
        os.close(fd)
        temporary = Path(name)
        try:
            temporary.unlink()
            try:
                os.link(latest, temporary)
            except OSError as error:
                if error.errno != errno.EXDEV:
                    raise
                shutil.copyfile(latest, temporary)
                with temporary.open("rb+") as stream:
                    os.fsync(stream.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        return path

    def load_checkpoint(self, path):
        if self.is_distributed:
            state, digest, error = None, None, None
            try:
                # Hash and deserialize the same open inode. Atomic last.pt
                # replacement during startup cannot silently mix checkpoints.
                with Path(path).open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                    stream.seek(0)
                    state = torch.load(stream, map_location="cpu", weights_only=False)
            except Exception as exception:
                error = f"rank {self.rank}: {type(exception).__name__}: {exception}"
            reports = [None] * self.world_size
            dist.all_gather_object(reports, (error, digest))
            failures = [report[0] for report in reports if report[0]]
            if failures:
                raise RuntimeError("Distributed checkpoint read failed: " + "; ".join(failures))
            if len({report[1] for report in reports}) != 1:
                raise ValueError("Distributed ranks read different checkpoint contents")
        else:
            state = torch.load(path, map_location="cpu", weights_only=False)
        topology = state.get("distributed") or {}
        saved_world_size = topology.get("world_size", 1)
        rank_states = topology.get("rng_by_rank")
        if state.get("format_version", 1) >= 4 and (
                not isinstance(rank_states, list) or len(rank_states) != saved_world_size):
            raise ValueError("Distributed checkpoint is missing per-rank RNG states")
        if saved_world_size != self.world_size:
            if not (self.config.get("distributed") or {}).get("allow_world_size_change", False):
                raise ValueError("Resume world_size differs; explicitly enable distributed.allow_world_size_change to change topology with the same global batch")
            if self.is_primary:
                warnings.warn("Changing resume world size preserves the global batch and schedules, but changes rank RNG streams and floating-point reduction order", RuntimeWarning)
        # Schedule horizons and sampling must remain stable on resume.
        for key in ("total_steps", "seed", "batch_size", "model", "dataset",
                    "lr_schedule", "teacher_temperature", "teacher_momentum", "optimizer",
                    "weight_decay_schedule"):
            if state["config"].get(key) != self.config.get(key):
                raise ValueError(f"Resume configuration differs for {key}")
        for key, default in (("drop_last", False), ("amp", "float16"),
                             ("gradient_clip", 3.0)):
            if state["config"].get(key, default) != self.config.get(key, default):
                raise ValueError(f"Resume configuration differs for {key}")
        # The deterministic sampler needs the same ordered dataset, not just
        # the same config path. Older checkpoints lack this additive metadata.
        progress = state.get("data_progress")
        if progress is not None:
            expected = self.data_progress()
            for key in ("dataset_size", "dataset_fingerprint", "batch_size", "drop_last", "batches_per_epoch"):
                if progress.get(key) != expected[key]:
                    raise ValueError(f"Resume data_progress differs for {key}")
            if progress.get("sampling_plan") != expected.get("sampling_plan"):
                raise ValueError("Resume data_progress differs for sampling_plan")
            epoch, within_epoch = divmod(state["global_step"], self.batches_per_epoch)
            if progress.get("completed_epochs") != epoch or progress.get("batches_into_epoch") != within_epoch:
                raise ValueError("Checkpoint data_progress disagrees with global_step")
        scheduler_state = state.get("lr_scheduler")
        scheduler_steps = 0
        if self.lr_scheduler is not None:
            if scheduler_state is None:
                raise ValueError("OneCycleLR checkpoint is missing lr_scheduler state")
            legacy_clock = "lr_scheduler_steps" not in state
            if legacy_clock and state.get("format_version", 1) >= 3:
                raise ValueError("OneCycleLR checkpoint is missing lr_scheduler_steps")
            # Legacy format 2 stepped on consumed batches. Preserve its saved
            # LR/beta1 position rather than rewinding previous optimizer work.
            scheduler_steps = state["global_step"] if legacy_clock else state["lr_scheduler_steps"]
            if (not isinstance(scheduler_steps, int)
                    or not 0 <= state["optimizer_steps"] <= scheduler_steps <= state["global_step"] <= self.total_steps
                    or scheduler_state.get("last_epoch") != scheduler_steps):
                raise ValueError("OneCycleLR state differs from the checkpoint's scheduler-step counter")
            if legacy_clock and scheduler_steps > state["optimizer_steps"]:
                warnings.warn(
                    "Legacy checkpoint advanced OneCycleLR on skipped updates; "
                    "preserving its saved LR position. Future skipped updates "
                    "will not advance the scheduler.", RuntimeWarning,
                )
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        if self.lr_scheduler is not None:
            self.lr_scheduler.load_state_dict(scheduler_state)
        self.lr_scheduler_steps = scheduler_steps
        self.scaler.load_state_dict(state["scaler"])
        self.global_step = state["global_step"]
        self.optimizer_steps = state["optimizer_steps"]
        self.wandb_run_id = (state.get("wandb") or {}).get("run_id")
        if self.rank >= saved_world_size:
            seed_everything(self.seed + self.rank)
        else:
            rng = rank_states[self.rank] if rank_states is not None else state["rng"]
            random.setstate(rng["python"])
            np.random.set_state(rng["numpy"])
            torch.set_rng_state(rng["torch"])
            if rng["cuda"] is not None and torch.cuda.is_available():
                if rng.get("cuda_current_device_only") or len(rng["cuda"]) != torch.cuda.device_count():
                    torch.cuda.set_rng_state(rng["cuda"][0], device=self.device)
                else:
                    torch.cuda.set_rng_state_all(rng["cuda"])

    def run(self, *, stop_after=None, stop_file=None):
        self._primary_call(lambda: (self.output_dir / "config.json").write_text(
            json.dumps(self.config, indent=2) + "\n"))
        stop = self.total_steps if stop_after is None else min(
            self.total_steps, self.global_step + stop_after
        )
        if self.global_step >= stop:
            return []
        history = []
        log_every = int(self.config.get("log_every", 10))
        save_every = int(self.config.get("save_every", 1000))
        if save_every < 1:
            raise ValueError("save_every must be positive")
        logger = WandbLogger(self.config, self.output_dir, run_id=self.wandb_run_id) if self.is_primary else None
        succeeded = False
        try:
            def start_logger():
                logger.start()
                return logger.run_id

            self.wandb_run_id = self._primary_call(start_logger)
            self._check_stop_file(stop_file)
            iterator = iter(self.make_loader()) if not self._stop_requested else iter(())
            last_saved_step = None
            while self.global_step < stop:
                self._check_stop_file(stop_file)
                if self._stop_requested:
                    break
                try:
                    batch = self._next_batch(iterator)
                except StopIteration:
                    break
                # A warning can arrive while waiting on the input workers.
                self._check_stop_file(stop_file)
                if self._stop_requested:
                    break
                metrics = self.train_step(batch)
                self._check_stop_file(stop_file)
                final = self.global_step >= stop or self._stop_requested

                def log_metrics():
                    with (self.output_dir / "metrics.jsonl").open("a") as stream:
                        stream.write(json.dumps(metrics) + "\n")
                    if metrics["step"] % log_every == 0 or final:
                        print(json.dumps(metrics), flush=True)
                    logger.log(metrics, final=final)

                self._primary_call(log_metrics)
                history.append(metrics)
                epoch_boundary = self.global_step % self.batches_per_epoch == 0
                if self.global_step % save_every == 0 or (self.save_every_epoch and epoch_boundary):
                    latest = self.save_checkpoint()
                    last_saved_step = self.global_step
                    if self.save_every_epoch and epoch_boundary:
                        self._archive_epoch_checkpoint(latest)
                if final:
                    break
            if last_saved_step != self.global_step:
                self.save_checkpoint()
            if self._stop_requested and self.is_primary:
                print(json.dumps({"event": "checkpoint_stop", "reason": self._stop_reason,
                                  "global_step": self.global_step,
                                  "checkpoint": str(self.output_dir / "last.pt")}), flush=True)
            succeeded = True
            return history
        finally:
            if logger is not None:
                logger.finish(exit_code=0 if succeeded else 1)
