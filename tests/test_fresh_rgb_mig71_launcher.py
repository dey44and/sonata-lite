"""Validate fresh-run routing and guards without Slurm or GPU training."""

import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "slurm/train_rgb_mig71_b16_fresh.sbatch"
CONFIG_NAME = "nuscenes_ssl_litept_s_rgb_mig71_fresh.json"


@pytest.fixture
def wrapper(tmp_path):
    root = tmp_path / "workspace with spaces"
    for name in ("slurm", "configs", ".venv/bin"):
        (root / name).mkdir(parents=True)
    python = root / ".venv/bin/python"
    python.write_text("#!/usr/bin/env bash\nexec " + shlex.quote(sys.executable) + ' "$@"\n')
    python.chmod(0o755)
    config = json.loads((ROOT / "configs" / CONFIG_NAME).read_text())
    config["output_dir"] = str(tmp_path / "fresh output")
    config_path = root / "configs" / CONFIG_NAME
    config_path.write_text(json.dumps(config))
    script = root / "slurm/train_rgb_mig71_b16_fresh.sbatch"
    script.write_text(LAUNCHER.read_text().replace(
        "SONATA_ROOT=/home/andreii/work/sonata-lite", f"SONATA_ROOT='{root}'"
    ))
    (root / "slurm/train_mig71.sbatch").write_text(
        '#!/usr/bin/env bash\nset -euo pipefail\n'
        '"$PWD/.venv/bin/python" - "$@" <<\'PY\'\n'
        'import json, os, sys\nfrom pathlib import Path\n'
        'Path(os.environ["CALL_RECORD"]).write_text(json.dumps({\n'
        ' "args": sys.argv[1:], "wandb_id": os.environ.get("WANDB_RUN_ID"),\n'
        ' "wandb_resume": os.environ.get("WANDB_RESUME")}))\n'
        'PY\nexit "${DELEGATE_EXIT_CODE:-0}"\n'
    )
    record = tmp_path / "delegate.json"
    env = dict(os.environ, SLURM_JOB_ID="local-fresh-wrapper-test", CALL_RECORD=str(record))
    return script, config_path, config, env, record


def run(wrapper, *arguments, **extra_env):
    script, _, _, env, _ = wrapper
    return subprocess.run(
        ["bash", str(script), *arguments], cwd=script.parent,
        env=dict(env, **extra_env), capture_output=True, text=True, timeout=30,
    )


def test_fresh_config_changes_only_output_and_wandb_name():
    original = json.loads((ROOT / "configs/nuscenes_ssl_litept_s_rgb_mig71.json").read_text())
    fresh = json.loads((ROOT / "configs" / CONFIG_NAME).read_text())
    assert fresh["output_dir"] == "/projects/nedevschi/andreii/sonata-lite/runs/mig71_b16_80ep_rgb_fresh"
    assert fresh["wandb"]["name"] == "mig71-b16-80ep-rgb-fresh"
    fresh["output_dir"] = original["output_dir"]
    fresh["wandb"]["name"] = original["wandb"]["name"]
    assert fresh == original


def test_routes_exact_fresh_config_and_clears_inherited_wandb_identity(wrapper):
    result = run(wrapper, WANDB_RUN_ID="old-run", WANDB_RESUME="must",
                 SONATA_BATCH_SIZE="auto", SONATA_EPOCHS="999")
    assert result.returncode == 0, result.stderr
    data = json.loads(wrapper[-1].read_text())
    assert data == {"args": ["prepared", str(wrapper[1])], "wandb_id": None, "wandb_resume": None}


@pytest.mark.parametrize("arguments", [("resume", "last.pt"), ("--resume", "last.pt"), ("train",)])
def test_checkpoint_or_other_arguments_are_rejected_before_delegate(wrapper, arguments):
    result = run(wrapper, *arguments)
    assert result.returncode == 2
    assert "fresh run" in result.stderr
    assert not wrapper[-1].exists()


@pytest.mark.parametrize("name", ["last.pt", "metrics.jsonl", "config.json", "checkpoints", "wandb"])
def test_preexisting_training_artifacts_are_rejected_before_delegate(wrapper, name):
    output = Path(wrapper[2]["output_dir"])
    output.mkdir()
    if name in {"checkpoints", "wandb"}:
        (output / name).mkdir()
    else:
        (output / name).touch()
    result = run(wrapper)
    assert result.returncode != 0
    assert "Fresh output already contains training artifacts" in result.stderr
    assert not wrapper[-1].exists()


@pytest.mark.parametrize("kind", ["run-id", "wandb-resume", "checkpoint"])
def test_configured_resume_identity_is_rejected(wrapper, kind):
    config = wrapper[2]
    if kind == "run-id":
        config["wandb"]["id"] = "existing-run"
    elif kind == "wandb-resume":
        config["wandb"]["resume"] = "allow"
    else:
        config["checkpoint"] = "old.pt"
    wrapper[1].write_text(json.dumps(config))
    result = run(wrapper)
    assert result.returncode != 0
    assert not wrapper[-1].exists()


def test_delegate_exit_status_is_preserved(wrapper):
    result = run(wrapper, DELEGATE_EXIT_CODE="7")
    assert result.returncode == 7


def test_resource_directives_and_bash_syntax():
    source = LAUNCHER.read_text()
    for directive in (
        "#SBATCH --gres=gpu:nvidia_h200_3g.71gb:1",
        "#SBATCH --time=7-00:00:00", "#SBATCH --signal=B:USR1@300",
        "#SBATCH --cpus-per-task=12", "#SBATCH --mem=128G",
    ):
        assert directive in source
    result = subprocess.run(["bash", "-n", str(LAUNCHER)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
