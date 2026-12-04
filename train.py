"""Train the LitePT Sonata-style SSL model from a JSON configuration."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import signal


@contextmanager
def training_stop_signals(trainer):
    """Request a stop at a completed-batch boundary; never save in a handler.

    Forked DataLoader workers retain their previous signal behavior. In
    particular, a main-process SIGTERM handler must not prevent worker shutdown.
    """
    owner_pid = os.getpid()
    previous = {}

    def request_stop(signum, frame):
        if os.getpid() == owner_pid:
            trainer.request_stop(signal.Signals(signum).name)
            return
        handler = previous[signum]
        if callable(handler):
            handler(signum, frame)
        elif handler == signal.SIG_DFL:
            signal.signal(signum, signal.SIG_DFL)
            os.kill(os.getpid(), signum)

    try:
        for signum in (signal.SIGUSR1, signal.SIGTERM):
            previous[signum] = signal.signal(signum, request_stop)
        yield
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def _dataset_leaves(dataset, parser):
    """Visit leaf source configs without manufacturing mixed-dataset keys."""
    if not isinstance(dataset, dict):
        parser.error("dataset and source dataset configurations must be JSON objects")
    if dataset.get("type") == "MixedSSLDataset":
        sources = dataset.get("sources")
        if not isinstance(sources, list) or not sources:
            parser.error("MixedSSLDataset requires a nonempty sources list")
        for source in sources:
            if not isinstance(source, dict) or "dataset" not in source:
                parser.error("Each mixture source must provide its own dataset configuration")
            yield from _dataset_leaves(source["dataset"], parser)
    else:
        yield dataset


def _dataset_cli_overrides(config, args, parser):
    dataset = config["dataset"]
    source_overrides = ("dataroot", "version", "split", "max_samples")
    if dataset.get("type") == "MixedSSLDataset" and any(
            getattr(args, key) is not None for key in source_overrides):
        parser.error("For MixedSSLDataset, set dataroot/version/split/max_samples in each source's dataset/reader configuration")
    if args.max_points is not None and args.max_points < 1:
        parser.error("--max-points must be a positive integer")
    for leaf in _dataset_leaves(dataset, parser):
        kind = leaf.get("type")
        if kind == "OutdoorSSLDataset":
            reader = leaf.get("reader")
            if any(getattr(args, key) is not None for key in ("dataroot", "version", "split")):
                if not isinstance(reader, dict):
                    parser.error("OutdoorSSLDataset overrides require an explicit reader configuration")
                for key in ("dataroot", "version"):
                    value = getattr(args, key)
                    if value is not None:
                        if key == "version" and reader.get("type") == "AV2Reader":
                            parser.error("AV2Reader has no metadata --version; select its --split instead")
                        reader[key] = value
                if args.split is not None:
                    leaf["split"] = args.split
                    if reader.get("type") == "AV2Reader":
                        reader["split"] = args.split
            if args.max_samples is not None:
                leaf["max_samples"] = args.max_samples
        else:
            if kind == "AV2SSLDataset" and args.version is not None:
                parser.error("AV2SSLDataset has no metadata --version; select its --split instead")
            for key in source_overrides:
                value = getattr(args, key)
                if value is not None:
                    leaf[key] = value
        augmentation = leaf.get("augmentation")
        if augmentation is None and args.max_points is not None:
            augmentation = leaf["augmentation"] = {"type": "NuScenesSSLViews"}
        if augmentation is not None:
            if not isinstance(augmentation, dict):
                parser.error("Leaf dataset augmentation must be a JSON object")
            if args.max_points is not None:
                augmentation["max_size"] = args.max_points
            schedule = augmentation.get("mask_schedule")
            if schedule is not None:
                if not isinstance(schedule, dict):
                    parser.error("mask_schedule must be a JSON object")
                schedule["total_steps"] = config["total_steps"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--steps", type=int, help="Total schedule horizon; keep fixed on resume")
    parser.add_argument("--stop-after", type=int, help="Run only this many additional batches")
    parser.add_argument(
        "--stop-file", type=Path, default=os.environ.get("SONATA_STOP_FILE"),
        help="Checkpoint and stop between batches when this file exists (default: SONATA_STOP_FILE)",
    )
    parser.add_argument("--dataroot")
    parser.add_argument("--version")
    parser.add_argument("--split")
    parser.add_argument("--device")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--max-points", type=int, help="Crop cap, useful for a smoke test")
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--amp", choices=("none", "float16", "bfloat16"))
    parser.add_argument("--output-dir")
    parser.add_argument("--wandb", action="store_true", help="Enable Weights & Biases logging")
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"))
    parser.add_argument("--wandb-project")
    parser.add_argument("--wandb-entity")
    parser.add_argument("--wandb-name")
    parser.add_argument("--distributed-backend", choices=("auto", "nccl", "gloo"),
                        help="CUDA transport: NCCL for full GPUs, Gloo for MIG; CPU uses Gloo")
    parser.add_argument("--distributed-timeout", type=float,
                        help="Process-group timeout in seconds (default: 900)")
    parser.add_argument("--allow-world-size-change", action="store_true",
                        help="Explicitly allow resume on a different GPU count, keeping the global batch and schedules")
    args = parser.parse_args(argv)
    # Keep --help available without importing the CUDA model dependencies.
    import torch
    from builder import build_trainer

    if args.resume and args.config is None:
        config = torch.load(args.resume, map_location="cpu", weights_only=False)["config"]
        # A previous topology migration is provenance, not permission for the
        # next allocation to migrate again without an explicit request.
        if config.get("distributed"):
            config["distributed"].pop("allow_world_size_change", None)
    else:
        path = args.config or Path(__file__).parent / "configs/nuscenes_ssl_litept_s.json"
        config = json.loads(path.read_text())
    for arg, key in (("steps", "total_steps"), ("device", "device"),
                     ("workers", "num_workers"), ("batch_size", "batch_size"),
                     ("amp", "amp"), ("output_dir", "output_dir")):
        value = getattr(args, arg)
        if value is not None:
            config[key] = value
    _dataset_cli_overrides(config, args, parser)
    wandb_options = {
        key: getattr(args, "wandb_" + key)
        for key in ("mode", "project", "entity", "name")
        if getattr(args, "wandb_" + key) is not None
    }
    if args.wandb or wandb_options:
        logging = dict(config.get("wandb", {}))
        logging.update(wandb_options)
        if args.wandb and "mode" not in wandb_options and logging.get("mode") == "disabled":
            logging["mode"] = "online"
        logging["enabled"] = logging.get("mode", "online") != "disabled"
        config["wandb"] = logging
    distributed = dict(config.get("distributed") or {})
    if args.distributed_backend is not None:
        distributed["backend"] = args.distributed_backend
    if args.distributed_timeout is not None:
        distributed["timeout_seconds"] = args.distributed_timeout
    if args.allow_world_size_change:
        distributed["allow_world_size_change"] = True
    if distributed:
        config["distributed"] = distributed
    run_options = {"stop_after": args.stop_after}
    if args.stop_file is not None:
        run_options["stop_file"] = args.stop_file
    from trainer.distributed import distributed_training

    with distributed_training(config) as runtime_config:
        trainer = build_trainer({"type": "SSLTrainer", "config": runtime_config})
        if args.resume:
            trainer.load_checkpoint(args.resume)
        with training_stop_signals(trainer):
            trainer.run(**run_options)


if __name__ == "__main__":
    main()
