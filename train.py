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
    for key in ("dataroot", "version", "split", "max_samples"):
        value = getattr(args, key)
        if value is not None:
            config["dataset"][key] = value
    if args.max_points is not None:
        config["dataset"]["augmentation"]["max_size"] = args.max_points
    schedule = config["dataset"]["augmentation"].get("mask_schedule")
    if schedule is not None:
        schedule["total_steps"] = config["total_steps"]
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
