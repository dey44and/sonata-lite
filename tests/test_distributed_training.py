"""End-to-end distributed SSL correctness on two CPU/Gloo ranks.

These exercise the real three-branch SSL objective and trainer without sparse
CUDA dependencies or network logging. They are correctness checks, not timing
or hardware-capacity benchmarks.
"""

from copy import deepcopy
from datetime import timedelta
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch import nn
import torch.distributed as dist

from trainer.data import StepBatchSampler, collate_ssl_views
from trainer.engine import SSLTrainer
from trainer.ssl import SSLModel


class DistributedTinyBackbone(nn.Module):
    """Pointwise LayerNorm avoids per-rank batch-statistic differences."""

    def __init__(self, dropout=0.0):
        super().__init__()
        self.linear = nn.Linear(4, 6)
        self.norm = nn.LayerNorm(6)
        self.mask_token = nn.Parameter(torch.tensor([[.1, -.2, .3, -.1, .2, -.3]]))
        self.dropout = nn.Dropout(dropout)

    def forward(self, point):
        feat = self.linear(point["feat"])
        if "mask" in point:
            feat = torch.where(point["mask"][:, None], self.mask_token, feat)
        point["feat"] = self.dropout(self.norm(feat))
        return point


class DistributedTinyDataset:
    feature_dim = 4
    sample_tokens = tuple(f"scene-{index}" for index in range(8))

    def __init__(self, missing=()):
        self.missing = frozenset(missing)

    def __len__(self):
        return len(self.sample_tokens)

    def __getitem__(self, request):
        index, step = request
        # Unequal point counts test packed local offsets and global view means.
        count = 3 + index % 3
        xyz = np.column_stack((np.arange(count) * .1,
                               np.full(count, index * 2.0),
                               np.full(count, .03 * step))).astype(np.float32)
        view = {"coord": xyz, "origin_coord": xyz.copy(),
                "grid_coord": np.column_stack((np.arange(count),
                                               np.zeros((count, 2)))).astype(np.int64),
                "grid_size": .1,
                "feat": np.column_stack((xyz, np.full(count, .2 + index * .07))).astype(np.float32)}
        masked = deepcopy(view)
        masked["mask"] = np.arange(count) % 2 == 0
        local = deepcopy(view)
        if index in self.missing:
            masked["origin_coord"] += 1000
            local["origin_coord"] += 1000
        return {"global_views": [deepcopy(view) for _ in range(2)],
                "masked_global_views": [deepcopy(masked) for _ in range(2)],
                "local_views": [deepcopy(local) for _ in range(2)],
                "meta": {"sample_token": self.sample_tokens[index]},
                "training_step": step}


def make_distributed_tiny_trainer(path, *, missing=(), dropout=0.0, **overrides):
    torch.manual_seed(17)
    model = SSLModel(
        DistributedTinyBackbone(dropout), head_in_channels=6, up_cast_level=0,
        head_hidden_channels=10, head_embed_channels=5, head_num_prototypes=5,
        num_local_view=2,
    )
    config = {"seed": 17, "device": "cpu", "total_steps": 4,
              "batch_size": 4, "drop_last": True, "num_workers": 0,
              "amp": "none", "gradient_clip": 1000000.0,
              "save_every": 1, "save_every_epoch": True,
              "output_dir": str(path), "model": {}, "dataset": {},
              "optimizer": {"lr": .0002, "weight_decay": .01},
              "lr_schedule": {"type": "OneCycleLR", "pct_start": .5,
                              "div_factor": 10.0, "final_div_factor": 100.0},
              **overrides}
    return SSLTrainer(config, model=model, dataset=DistributedTinyDataset(missing))


def global_requests(step=0):
    return list(StepBatchSampler(8, 4, 4, seed=17, drop_last=True))[step]


def snapshot(trainer):
    return {"model": {name: tensor.detach().clone()
                      for name, tensor in trainer.model.state_dict().items()},
            "grads": {name: parameter.grad.detach().clone()
                      for name, parameter in trainer.model.student.named_parameters()
                      if parameter.grad is not None},
            "optimizer": deepcopy(trainer.optimizer.state_dict()),
            "global_step": trainer.global_step,
            "optimizer_steps": trainer.optimizer_steps,
            "lr_scheduler_steps": trainer.lr_scheduler_steps}


def assert_nested_equal(actual, expected):
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            assert_nested_equal(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for left, right in zip(actual, expected):
            assert_nested_equal(left, right)
    else:
        assert actual == expected


def init_two_ranks(rank, path):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method="file://" + str(path),
                            rank=rank, world_size=2, timeout=timedelta(seconds=40))


def _global_batch_worker(rank, directory, missing):
    directory = Path(directory)
    init_two_ranks(rank, directory / "store")
    try:
        trainer = make_distributed_tiny_trainer(directory / "distributed", missing=missing)
        batch = next(iter(trainer.make_loader()))
        metrics = trainer.train_step(batch)
        reference = torch.load(directory / "reference.pt", weights_only=False)
        actual = snapshot(trainer)
        assert actual["global_step"] == actual["optimizer_steps"] == actual["lr_scheduler_steps"] == 1
        assert actual["grads"].keys() == reference["grads"].keys()
        for name, gradient in actual["grads"].items():
            torch.testing.assert_close(gradient, reference["grads"][name], rtol=3e-4, atol=3e-5,
                                       msg=lambda message: f"{name}: {message}")
        for name, value in actual["model"].items():
            torch.testing.assert_close(value, reference["model"][name], rtol=3e-4, atol=3e-5,
                                       msg=lambda message: f"{name}: {message}")
        for key in ("loss", "mask_loss", "roll_mask_loss", "unmask_loss"):
            assert metrics[key] == pytest.approx(reference["metrics"][key], rel=3e-5, abs=3e-6)
        for key, value in reference["metrics"].items():
            if key.endswith(("_matched", "_matched_views")):
                assert metrics[key] == value
        # Every replica must agree, not only agree approximately with baseline.
        replicas = [None, None]
        dist.all_gather_object(replicas, actual["model"])
        assert_nested_equal(replicas[0], replicas[1])
        assert all(parameter.grad is None for parameter in trainer.model.teacher.parameters())
    finally:
        dist.destroy_process_group()


pytestmark = pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(), reason="requires distributed Gloo")


@pytest.mark.parametrize("empty_rank", [False, True], ids=["all-ranks-matched", "one-rank-empty"])
def test_two_rank_training_matches_single_global_batch(tmp_path, empty_rank):
    # Rank zero gets the first half of each deterministic global batch.
    missing = tuple(index for index, _ in global_requests()[:2]) if empty_rank else ()
    trainer = make_distributed_tiny_trainer(tmp_path / "reference", missing=missing)
    metrics = trainer.train_step(collate_ssl_views([trainer.dataset[request] for request in global_requests()]))
    torch.save(dict(snapshot(trainer), metrics=metrics), tmp_path / "reference.pt")
    torch.multiprocessing.spawn(_global_batch_worker,
                               args=(str(tmp_path), missing), nprocs=2, join=True)


def _skip_worker(rank, directory):
    directory = Path(directory)
    init_two_ranks(rank, directory / "store")
    try:
        empty = make_distributed_tiny_trainer(directory / "empty", missing=range(8))
        before = snapshot(empty)["model"]
        iterator = iter(empty.make_loader())
        for step in range(2):
            metrics = empty.train_step(next(iterator))
            assert not metrics["optimizer_step"]
            assert metrics["loss"] == 0
            assert empty.global_step == step + 1
            assert empty.optimizer_steps == empty.lr_scheduler_steps == 0
        assert_nested_equal(snapshot(empty)["model"], before)

        overflow = make_distributed_tiny_trainer(directory / "overflow")
        overflow.scaler = torch.amp.GradScaler("cpu", init_scale=16.0, growth_interval=2)
        before = snapshot(overflow)["model"]
        parameter = next(overflow.model.student.parameters())
        hook = parameter.register_hook(lambda gradient: gradient * float("inf")) if rank == 1 else None
        iterator = iter(overflow.make_loader())
        metrics = overflow.train_step(next(iterator))
        if hook is not None:
            hook.remove()
        assert not metrics["optimizer_step"]
        assert overflow.global_step == 1
        assert overflow.optimizer_steps == overflow.lr_scheduler_steps == 0
        assert overflow.scaler.get_scale() == 8.0
        assert overflow.scaler.state_dict()["_growth_tracker"] == 0
        assert_nested_equal(snapshot(overflow)["model"], before)
        metrics = overflow.train_step(next(iterator))
        assert metrics["optimizer_step"]
        assert overflow.global_step == 2
        assert overflow.optimizer_steps == overflow.lr_scheduler_steps == 1
        replicas = [None, None]
        dist.all_gather_object(replicas, snapshot(overflow)["model"])
        assert_nested_equal(replicas[0], replicas[1])

        # A nonfinite forward on one rank must be reported on every rank before
        # any peer enters a backward collective and waits indefinitely.
        invalid = make_distributed_tiny_trainer(directory / "invalid")
        def nonfinite_on_one_rank(module, arguments, result):
            if rank == 1:
                result["loss"] = result["loss"] * result["loss"].new_tensor(float("nan"))
            return result
        handle = invalid.model.register_forward_hook(nonfinite_on_one_rank)
        with pytest.raises(FloatingPointError, match="[Nn]on-finite"):
            invalid.train_step(next(iter(invalid.make_loader())))
        handle.remove()
        assert invalid.global_step == invalid.optimizer_steps == invalid.lr_scheduler_steps == 0
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_distributed_empty_batches_amp_overflow_and_nonfinite_loss_are_coordinated(tmp_path):
    torch.multiprocessing.spawn(_skip_worker, args=(str(tmp_path),), nprocs=2, join=True)


def _checkpoint_worker(rank, directory):
    directory = Path(directory)
    init_two_ranks(rank, directory / "store")
    events = []

    class FakeRun:
        id = "distributed-test-run"
        def define_metric(self, *args, **kwargs):
            random.random(); np.random.random(); torch.rand(1)
        def log(self, metrics):
            events.append(("log", deepcopy(metrics)))
            random.random(); np.random.random(); torch.rand(1)
        def finish(self, *, exit_code):
            events.append(("finish", exit_code))

    def init(**options):
        events.append(("init", options.get("id")))
        return FakeRun()

    previous_sdk = sys.modules.get("wandb")
    sys.modules["wandb"] = SimpleNamespace(init=init)
    try:
        def reset_streams():
            random.seed(100 + rank)
            np.random.seed(200 + rank)
            torch.manual_seed(300 + rank)
        def draw():
            return (random.random(), float(np.random.random()), float(torch.rand(())))

        logging = {"enabled": True, "project": "distributed-unit-test", "log_every": 1}
        full = make_distributed_tiny_trainer(directory / "full", dropout=.2, wandb=logging)
        reset_streams()
        full.run()
        expected = snapshot(full)
        expected_rng = draw()

        partial = make_distributed_tiny_trainer(directory / "partial", dropout=.2, wandb=logging)
        reset_streams()
        partial.run(stop_after=2)
        state = torch.load(directory / "partial/last.pt", map_location="cpu", weights_only=False)
        assert state["format_version"] == 4
        assert state["distributed"]["world_size"] == 2
        assert len(state["distributed"]["rng_by_rank"]) == 2
        assert not torch.equal(state["distributed"]["rng_by_rank"][0]["torch"],
                               state["distributed"]["rng_by_rank"][1]["torch"])
        assert state["wandb"]["run_id"] == "distributed-test-run"
        resumed = make_distributed_tiny_trainer(directory / "resumed", dropout=.2, wandb=logging)
        resumed.load_checkpoint(directory / "partial/last.pt")
        assert resumed.global_step == resumed.optimizer_steps == resumed.lr_scheduler_steps == 2
        resumed.run()
        assert_nested_equal(snapshot(resumed), expected)
        assert draw() == expected_rng
        if rank == 0:
            rows = [json.loads(line) for line in (directory / "full/metrics.jsonl").read_text().splitlines()]
            assert [row["step"] for row in rows] == [0, 1, 2, 3]
            assert len([event for event in events if event[0] == "init"]) == 3
            assert [event for event in events if event[0] == "init"][-1] == ("init", "distributed-test-run")
            assert (directory / "partial/checkpoints/epoch_0001.pt").is_file()
            assert (directory / "resumed/checkpoints/epoch_0002.pt").is_file()
        else:
            assert events == []
        replicas = [None, None]
        dist.all_gather_object(replicas, snapshot(resumed)["model"])
        assert_nested_equal(replicas[0], replicas[1])
    finally:
        if previous_sdk is None:
            sys.modules.pop("wandb", None)
        else:
            sys.modules["wandb"] = previous_sdk
        dist.destroy_process_group()


def test_distributed_checkpoint_resume_preserves_rank_rng_and_rank_zero_logging(tmp_path):
    torch.multiprocessing.spawn(_checkpoint_worker, args=(str(tmp_path),), nprocs=2, join=True)


def _migration_worker(rank, directory):
    directory = Path(directory)
    init_two_ranks(rank, directory / "store")
    try:
        source = directory / "single/last.pt"
        default = make_distributed_tiny_trainer(directory / "rejected")
        with pytest.raises(ValueError, match="[Ww]orld[_ -]?size"):
            default.load_checkpoint(source)
        allowed = make_distributed_tiny_trainer(
            directory / "converted", distributed={"allow_world_size_change": True})
        allowed.load_checkpoint(source)
        saved = torch.load(source, map_location="cpu", weights_only=False)
        assert_nested_equal(snapshot(allowed)["model"], saved["model"])
        assert allowed.global_step == allowed.optimizer_steps == allowed.lr_scheduler_steps == 1
        metrics = allowed.train_step(next(iter(allowed.make_loader())))
        assert metrics["step"] == 1 and metrics["optimizer_step"]
        assert allowed.global_step == allowed.optimizer_steps == allowed.lr_scheduler_steps == 2
        allowed.save_checkpoint()
    finally:
        dist.destroy_process_group()


def test_world_size_migration_requires_explicit_opt_in_and_keeps_training_state(tmp_path):
    source = make_distributed_tiny_trainer(tmp_path / "single")
    source.run(stop_after=1)
    torch.multiprocessing.spawn(_migration_worker, args=(str(tmp_path),), nprocs=2, join=True)
    default = make_distributed_tiny_trainer(tmp_path / "single-rejected")
    with pytest.raises(ValueError, match="[Ww]orld[_ -]?size"):
        default.load_checkpoint(tmp_path / "converted/last.pt")
    allowed = make_distributed_tiny_trainer(
        tmp_path / "single-converted", distributed={"allow_world_size_change": True})
    allowed.load_checkpoint(tmp_path / "converted/last.pt")
    assert allowed.global_step == allowed.optimizer_steps == allowed.lr_scheduler_steps == 2
    allowed.run()
    assert allowed.global_step == allowed.optimizer_steps == allowed.lr_scheduler_steps == 4


def _stop_and_io_failure_worker(rank, directory):
    directory = Path(directory)
    init_two_ranks(rank, directory / "store")
    try:
        stopped = make_distributed_tiny_trainer(directory / "stopped")
        if rank == 1:
            stopped.request_stop("rank-one allocation warning")
        assert stopped.run() == []
        assert stopped.global_step == stopped.optimizer_steps == stopped.lr_scheduler_steps == 0
        saved = torch.load(directory / "stopped/last.pt", map_location="cpu", weights_only=False)
        assert saved["global_step"] == 0 and saved["stop_reason"]
        assert len(saved["distributed"]["rng_by_rank"]) == 2

        failing = make_distributed_tiny_trainer(directory / "io-failure")
        if rank == 0:
            # Trigger a real rank-zero writer failure after all ranks finish
            # one training batch; peers must receive the failure rather than
            # wait for another forward/checkpoint collective.
            (directory / "io-failure/metrics.jsonl").mkdir()
        dist.barrier()
        with pytest.raises(RuntimeError, match="Rank-zero operation failed.*IsADirectoryError"):
            failing.run()
        assert failing.global_step == failing.optimizer_steps == failing.lr_scheduler_steps == 1
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_one_rank_stop_saves_all_rank_state_and_writer_failures_reach_all_ranks(tmp_path):
    torch.multiprocessing.spawn(_stop_and_io_failure_worker,
                               args=(str(tmp_path),), nprocs=2, join=True)


def _input_failure_worker(rank, directory):
    directory = Path(directory)
    init_two_ranks(rank, directory / "store")
    try:
        for failure in ("missing-file", "early-end"):
            trainer = make_distributed_tiny_trainer(directory / failure)
            before = snapshot(trainer)["model"]
            forwards = []
            handle = trainer.model.register_forward_pre_hook(
                lambda module, arguments: forwards.append(True))

            def iterator():
                if rank == 1:
                    if failure == "missing-file":
                        raise FileNotFoundError("missing-lidar-scan.bin")
                    return
                yield collate_ssl_views([trainer.dataset[request] for request in global_requests()[:2]])

            trainer.make_loader = iterator
            message = ("Distributed input failure.*rank 1.*FileNotFoundError.*missing-lidar-scan.bin"
                       if failure == "missing-file" else "Distributed input shards ended")
            with pytest.raises(RuntimeError, match=message):
                trainer.run()
            handle.remove()
            assert trainer.global_step == trainer.optimizer_steps == trainer.lr_scheduler_steps == 0
            assert forwards == []
            assert_nested_equal(snapshot(trainer)["model"], before)
            dist.barrier()
    finally:
        dist.destroy_process_group()


def test_missing_input_or_early_end_on_one_rank_fails_before_any_forward(tmp_path):
    torch.multiprocessing.spawn(_input_failure_worker,
                               args=(str(tmp_path),), nprocs=2, join=True)


def _checkpoint_read_failure_worker(rank, directory):
    directory = Path(directory)
    init_two_ranks(rank, directory / "store")
    try:
        source = make_distributed_tiny_trainer(directory / "source")
        checkpoint = source.save_checkpoint()
        missing = make_distributed_tiny_trainer(directory / "missing")
        selected = checkpoint if rank == 0 else directory / "absent-checkpoint.pt"
        with pytest.raises(RuntimeError, match="Distributed checkpoint read failed.*rank 1.*FileNotFoundError"):
            missing.load_checkpoint(selected)
        assert missing.global_step == missing.optimizer_steps == missing.lr_scheduler_steps == 0

        alternate = directory / "different-checkpoint.pt"
        if rank == 0:
            state = torch.load(checkpoint, map_location="cpu", weights_only=False)
            # Another internally consistent state after one consumed batch
            # with no optimizer update. Each rank could read such different
            # snapshots if a shared last.pt were replaced during loading.
            state["global_step"] = 1
            state["data_progress"]["batches_into_epoch"] = 1
            torch.save(state, alternate)
        dist.barrier()
        inconsistent = make_distributed_tiny_trainer(directory / "inconsistent")
        with pytest.raises(ValueError, match="Distributed ranks read different checkpoint contents"):
            inconsistent.load_checkpoint(checkpoint if rank == 0 else alternate)
        assert inconsistent.global_step == inconsistent.optimizer_steps == inconsistent.lr_scheduler_steps == 0
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_unreadable_or_different_checkpoints_fail_coherently_before_restoring_state(tmp_path):
    torch.multiprocessing.spawn(_checkpoint_read_failure_worker,
                               args=(str(tmp_path),), nprocs=2, join=True)
