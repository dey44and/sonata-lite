"""Verify rank/device setup and process-group ownership without a GPU allocation."""

from copy import deepcopy
from datetime import timedelta
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from trainer import distributed as runtime


@pytest.fixture(autouse=True)
def clean_rank_environment(monkeypatch):
    for key in ("WORLD_SIZE", "RANK", "LOCAL_RANK"):
        monkeypatch.delenv(key, raising=False)


def test_plain_single_process_keeps_configuration_and_owns_no_group(monkeypatch):
    config = {"device": "cuda", "batch_size": 16, "dataset": {"seed": 42}}
    before = deepcopy(config)
    monkeypatch.setattr(runtime.dist, "init_process_group", lambda **kw: pytest.fail("unexpected group"))
    with runtime.distributed_training(config) as actual:
        assert actual == before and actual is not config
        actual["dataset"]["seed"] = 1
    assert config == before


@pytest.mark.parametrize("options", [
    {"backend": "invalid"}, {"timeout_seconds": 0},
    {"timeout_seconds": float("inf")}, {"timeout_seconds": -1},
])
def test_invalid_distributed_options_fail_without_a_group(options):
    with pytest.raises(ValueError):
        with runtime.distributed_training({"distributed": options}):
            pytest.fail("invalid options accepted")


@pytest.mark.parametrize("environment", [
    {"WORLD_SIZE": "0"}, {"WORLD_SIZE": "2", "RANK": "2"},
    {"WORLD_SIZE": "2", "RANK": "-1"},
])
def test_invalid_rank_environment_fails(environment, monkeypatch):
    for key, value in environment.items():
        monkeypatch.setenv(key, value)
    with pytest.raises(ValueError):
        with runtime.distributed_training({"device": "cpu"}):
            pytest.fail("invalid rank accepted")


def test_multi_process_requires_explicit_local_rank(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "2")
    with pytest.raises(ValueError, match="LOCAL_RANK"):
        with runtime.distributed_training({"device": "cpu"}):
            pass


def fake_group(monkeypatch, *, existing=False):
    state = {"initialized": existing, "destroyed": False}
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setattr(runtime.dist, "is_initialized", lambda: state["initialized"])
    monkeypatch.setattr(runtime.dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(runtime.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(runtime.dist, "get_backend", lambda: "gloo")
    def initialize(**options):
        state["options"] = options
        state["initialized"] = True
    def destroy():
        state["destroyed"] = True
        state["initialized"] = False
    monkeypatch.setattr(runtime.dist, "init_process_group", initialize)
    monkeypatch.setattr(runtime.dist, "destroy_process_group", destroy)
    monkeypatch.setattr(runtime.dist, "all_reduce", lambda tensor: tensor.fill_(3))
    return state


def test_cpu_group_uses_env_setup_and_is_destroyed_after_exception(monkeypatch):
    state = fake_group(monkeypatch)
    with pytest.raises(RuntimeError, match="training failure"):
        with runtime.distributed_training({"device": "cpu", "distributed": {"timeout_seconds": 123}}):
            assert state["options"] == {"backend": "gloo", "init_method": "env://", "rank": 0,
                                         "world_size": 2, "timeout": timedelta(seconds=123)}
            raise RuntimeError("training failure")
    assert state["destroyed"]


def test_externally_owned_group_is_retained(monkeypatch):
    state = fake_group(monkeypatch, existing=True)
    with runtime.distributed_training({"device": "cpu"}):
        assert "options" not in state
    assert state["initialized"] and not state["destroyed"]


def test_bad_collective_result_fails_before_trainer(monkeypatch):
    state = fake_group(monkeypatch)
    monkeypatch.setattr(runtime.dist, "all_reduce", lambda tensor: tensor.fill_(-1))
    with pytest.raises(RuntimeError, match="preflight"):
        with runtime.distributed_training({"device": "cpu"}):
            pytest.fail("preflight failed to validate transport")
    assert state["destroyed"]


def test_cuda_local_rank_outside_visibility_fails_with_mig_guidance(monkeypatch):
    fake_group(monkeypatch)
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setattr(runtime.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(runtime.torch.cuda, "device_count", lambda: 1)
    with pytest.raises(RuntimeError, match="per-task Slurm"):
        with runtime.distributed_training({"device": "cuda"}):
            pass


def test_mig_nccl_is_rejected_before_group_initialization(monkeypatch):
    state = fake_group(monkeypatch)
    monkeypatch.setattr(runtime.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(runtime.torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(runtime.torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(runtime.torch.cuda, "get_device_properties", lambda device: SimpleNamespace(name="NVIDIA H200 MIG 3g.71gb"))
    with pytest.raises(RuntimeError, match="Gloo for MIG"):
        with runtime.distributed_training({"device": "cuda", "distributed": {"backend": "nccl"}}):
            pass
    assert "options" not in state


def test_actual_two_process_gloo_lifecycle(tmp_path):
    root = Path(__file__).resolve().parents[1]
    script = tmp_path / "rank.py"
    script.write_text('''
import json, os
from pathlib import Path
import torch.distributed as dist
from trainer.distributed import distributed_training
with distributed_training({'device':'cpu','batch_size':16}) as config:
    assert dist.is_initialized() and dist.get_world_size()==2
    record={'rank':dist.get_rank(),'backend':dist.get_backend(),'batch_size':config['batch_size']}
assert not dist.is_initialized()
Path(os.environ['RESULT_DIR'],f'rank{record["rank"]}.json').write_text(json.dumps(record))
''')
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    processes = []
    try:
        for rank in range(2):
            env = dict(os.environ, RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE="2",
                       MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RESULT_DIR=str(tmp_path),
                       PYTHONPATH=str(root), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
            processes.append(subprocess.Popen([sys.executable, str(script)], cwd=root, env=env,
                                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))
        for process in processes:
            _, stderr = process.communicate(timeout=30)
            assert process.returncode == 0, stderr
        assert [json.loads((tmp_path / f'rank{rank}.json').read_text()) for rank in range(2)] == [
            {'rank': rank, 'backend': 'gloo', 'batch_size': 16} for rank in range(2)]
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=5)


def test_cli_exposes_explicit_backend_timeout_and_topology_migration(tmp_path, monkeypatch):
    import train
    source = tmp_path / 'config.json'
    source.write_text(json.dumps({'total_steps': 100, 'dataset': {'augmentation': {}}}))
    received = {}
    def build(spec):
        received.update(spec['config'])
        return SimpleNamespace(run=lambda **options: None)
    monkeypatch.setitem(sys.modules, 'builder', SimpleNamespace(build_trainer=build))
    train.main(['--config', str(source), '--distributed-backend', 'gloo',
                '--distributed-timeout', '123', '--allow-world-size-change'])
    assert received['distributed'] == {'backend': 'gloo', 'timeout_seconds': 123.0,
                                       'allow_world_size_change': True}


@pytest.mark.parametrize('arguments,allowed', [([], False), (['--allow-world-size-change'], True)])
def test_checkpoint_topology_permission_requires_new_cli_optin(tmp_path, monkeypatch, arguments, allowed):
    import train
    source = tmp_path / 'last.pt'
    torch.save({'config': {'total_steps': 100, 'dataset': {'augmentation': {}},
                           'distributed': {'backend': 'gloo', 'allow_world_size_change': True}}}, source)
    received = {}
    def build(spec):
        received.update(spec['config'])
        return SimpleNamespace(run=lambda **options: None, load_checkpoint=lambda path: None)
    monkeypatch.setitem(sys.modules, 'builder', SimpleNamespace(build_trainer=build))
    train.main(['--resume', str(source), *arguments])
    assert received['distributed'].get('allow_world_size_change', False) is allowed
