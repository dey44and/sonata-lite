"""Process-group lifecycle for plain Python, torchrun and per-device Slurm tasks.

Gloo's CUDA operations use pinned-host staging in the installed PyTorch 2.4.1
implementation. This provides a transport option for MIG without assuming
that the bundled NCCL supports communication between MIG instances.
"""

from contextlib import contextmanager
from copy import deepcopy
from datetime import timedelta
import math
import os

import torch
import torch.distributed as dist


def _environment_integer(name, default):
    value = int(os.environ.get(name, default))
    if value < 0:
        raise ValueError(f"{name} must be nonnegative")
    return value


@contextmanager
def distributed_training(config):
    """Select this process's device and initialize an owned environment group.

    ``batch_size`` remains the global batch; this helper does not rescale any
    learning rate or schedule. A normal one-process invocation retains its
    configuration and does not create a process group. An externally created
    group is reused and its owner remains responsible for destroying it.
    """
    runtime = deepcopy(config)
    options = dict(runtime.get("distributed") or {})
    requested_backend = options.get("backend", "auto")
    if requested_backend not in ("auto", "nccl", "gloo"):
        raise ValueError("distributed.backend must be auto, nccl or gloo")
    timeout = float(options.get("timeout_seconds", 900))
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("distributed.timeout_seconds must be finite and positive")

    existing = dist.is_available() and dist.is_initialized()
    world_size = dist.get_world_size() if existing else _environment_integer("WORLD_SIZE", 1)
    rank = dist.get_rank() if existing else _environment_integer("RANK", 0)
    if world_size < 1 or rank >= world_size:
        raise ValueError("Expected WORLD_SIZE >= 1 and 0 <= RANK < WORLD_SIZE")
    if world_size == 1:
        yield runtime
        return
    if not dist.is_available():
        raise RuntimeError("This PyTorch build does not provide torch.distributed")
    if "LOCAL_RANK" not in os.environ:
        raise ValueError("Multi-process training requires LOCAL_RANK; use torchrun or the Slurm launchers")
    local_rank = _environment_integer("LOCAL_RANK", 0)
    device = torch.device(runtime.get("device", "cuda"))
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Distributed training supports CPU/Gloo or CUDA/NCCL/Gloo")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Distributed CUDA training requires a visible GPU per process")
        visible = torch.cuda.device_count()
        if local_rank >= visible:
            raise RuntimeError(
                f"LOCAL_RANK={local_rank} but only {visible} CUDA device(s) are visible. "
                "For MIG use the per-task Slurm launcher so each process receives its own MIG device."
            )
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
        is_mig = "mig" in torch.cuda.get_device_properties(device).name.lower()
        backend = ("gloo" if is_mig else "nccl") if requested_backend == "auto" else requested_backend
        if is_mig and backend == "nccl":
            raise RuntimeError(
                "This runtime uses Gloo for MIG. The bundled NCCL 2.20.5 is older than NVIDIA's "
                "experimental MIG support; use --distributed-backend gloo."
            )
        runtime["device"] = str(device)
    else:
        backend = "gloo" if requested_backend == "auto" else requested_backend
        if backend != "gloo":
            raise ValueError("CPU distributed training requires the Gloo backend")
    if backend == "nccl" and not dist.is_nccl_available():
        raise RuntimeError("NCCL is unavailable in this PyTorch build")
    if backend == "gloo" and not dist.is_gloo_available():
        raise RuntimeError("Gloo is unavailable in this PyTorch build")

    owned = False
    try:
        if existing:
            if str(dist.get_backend()) != backend:
                raise ValueError("The existing process-group backend differs from distributed.backend")
        else:
            dist.init_process_group(
                backend=backend, init_method="env://", rank=rank,
                world_size=world_size, timeout=timedelta(seconds=timeout),
            )
            owned = True
        # Exercise the actual training tensor transport before model or dataset
        # construction, including CUDA-to-host staging on the Gloo/MIG path.
        probe = torch.tensor(float(rank + 1), device=device)
        dist.all_reduce(probe)
        if probe.item() != world_size * (world_size + 1) / 2:
            raise RuntimeError("Distributed collective preflight returned an unexpected result")
        yield runtime
    finally:
        # No final barrier: a failed rank must not leave peers waiting for it.
        if owned and dist.is_initialized():
            dist.destroy_process_group()
