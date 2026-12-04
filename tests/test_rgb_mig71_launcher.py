"""The dedicated RGB launcher routes exact config/resume arguments without Slurm."""

import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "slurm/train_rgb_mig71_b16.sbatch"


@pytest.fixture
def wrapper(tmp_path):
    root = tmp_path / "workspace with spaces"
    (root / "slurm").mkdir(parents=True)
    (root / "configs").mkdir()
    (root / ".venv/bin").mkdir(parents=True)
    python = root / ".venv/bin/python"
    python.write_text("#!/usr/bin/env bash\nexec " + shlex.quote(sys.executable) + ' "$@"\n')
    python.chmod(0o755)
    config = json.loads((ROOT / "configs/nuscenes_ssl_litept_s_rgb_mig71.json").read_text())
    config_path = root / "configs/nuscenes_ssl_litept_s_rgb_mig71.json"
    config_path.write_text(json.dumps(config))
    source = LAUNCHER.read_text()
    source = source.replace("SONATA_ROOT=/home/andreii/work/sonata-lite", f"SONATA_ROOT='{root}'")
    script = root / "slurm/train_rgb_mig71_b16.sbatch"
    script.write_text(source)
    # This delegate records routing and exits without running srun or a GPU model.
    (root / "slurm/train_mig71.sbatch").write_text(
        '#!/usr/bin/env bash\nset -euo pipefail\n'
        '"$PWD/.venv/bin/python" - "$@" <<\'PY\'\n'
        'import json, os, sys\nfrom pathlib import Path\n'
        'Path(os.environ["CALL_RECORD"]).write_text(json.dumps(sys.argv[1:]))\n'
        'PY\nexit "${DELEGATE_EXIT_CODE:-0}"\n'
    )
    record = tmp_path / "delegate.json"
    env = dict(os.environ, SLURM_JOB_ID="local-wrapper-test", CALL_RECORD=str(record))
    return script, config_path, config, env, record


def run(wrapper, *arguments, **extra_env):
    script, _, _, env, _ = wrapper
    env = dict(env, **extra_env)
    return subprocess.run(["bash", str(script), *map(str, arguments)], cwd=script.parent,
                          env=env, capture_output=True, text=True, timeout=30)


@pytest.mark.parametrize("arguments", [(), ("train",)])
def test_fresh_run_selects_exact_rgb_config_and_bypasses_auto_search(wrapper, arguments):
    result = run(wrapper, *arguments, SONATA_BATCH_SIZE="auto", SONATA_EPOCHS="999")
    assert result.returncode == 0, result.stderr
    _, config, _, _, record = wrapper
    assert json.loads(record.read_text()) == ["prepared", str(config)]


@pytest.mark.parametrize("mode", ["resume", "--resume"])
def test_resume_quotes_checkpoint_path_and_delegates_original_state(wrapper, mode):
    torch = pytest.importorskip("torch")
    script, _, config, _, record = wrapper
    checkpoint = script.parent / "saved state.pt"
    torch.save({"config": config}, checkpoint)
    result = run(wrapper, mode, checkpoint)
    assert result.returncode == 0, result.stderr
    assert json.loads(record.read_text()) == ["resume", str(checkpoint)]


@pytest.mark.parametrize("change", ["batch", "channels", "rgb"])
def test_incompatible_fresh_recipe_is_rejected_before_delegate(wrapper, change):
    _, config_path, config, _, record = wrapper
    if change == "batch":
        config["batch_size"] = 8
    elif change == "channels":
        config["model"]["backbone"]["in_channels"] = 4
    else:
        config["dataset"]["rgb"]["enabled"] = False
    config_path.write_text(json.dumps(config))
    result = run(wrapper)
    assert result.returncode != 0
    assert "batch_size=16" in result.stderr
    assert not record.exists()


def test_old_four_channel_checkpoint_cannot_enter_rgb_launcher(wrapper):
    torch = pytest.importorskip("torch")
    script, _, config, _, record = wrapper
    config["model"]["backbone"]["in_channels"] = 4
    checkpoint = script.parent / "old-state.pt"
    torch.save({"config": config}, checkpoint)
    result = run(wrapper, "resume", checkpoint)
    assert result.returncode != 0
    assert "input_channels=7" not in result.stdout
    assert "backbone.in_channels=7" in result.stderr
    assert not record.exists()


@pytest.mark.parametrize("arguments", [("resume",), ("resume", "missing.pt"),
                                        ("train", "extra"), ("profile",)])
def test_invalid_arguments_do_not_reach_training_delegate(wrapper, arguments):
    result = run(wrapper, *arguments)
    assert result.returncode == 2
    assert not wrapper[-1].exists()


def test_exec_preserves_delegate_failure_status(wrapper):
    result = run(wrapper, DELEGATE_EXIT_CODE="7")
    assert result.returncode == 7


def test_batch_resources_and_shell_warning_are_declared_on_submitted_wrapper():
    source = LAUNCHER.read_text()
    for directive in (
        "#SBATCH --gres=gpu:nvidia_h200_3g.71gb:1",
        "#SBATCH --time=7-00:00:00",
        "#SBATCH --signal=B:USR1@300",
        "#SBATCH --cpus-per-task=12",
        "#SBATCH --mem=128G",
    ):
        assert directive in source
    result = subprocess.run(["bash", "-n", str(LAUNCHER)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
