"""Graceful signal requests and Slurm shell handoff without training a GPU model."""

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from types import SimpleNamespace

import pytest

import train


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("signum", [signal.SIGUSR1, signal.SIGTERM])
def test_main_process_signals_only_request_stop_and_restore_handlers(signum):
    requests = []
    trainer = SimpleNamespace(request_stop=requests.append)
    previous = {number: signal.getsignal(number) for number in (signal.SIGUSR1, signal.SIGTERM)}
    with train.training_stop_signals(trainer):
        os.kill(os.getpid(), signum)
        assert requests == [signal.Signals(signum).name]
    assert {number: signal.getsignal(number) for number in previous} == previous


def test_signal_handlers_are_restored_after_run_raises():
    trainer = SimpleNamespace(request_stop=lambda reason: None)
    previous = signal.getsignal(signal.SIGTERM)
    with pytest.raises(RuntimeError, match="model failed"):
        with train.training_stop_signals(trainer):
            raise RuntimeError("model failed")
    assert signal.getsignal(signal.SIGTERM) == previous


@pytest.mark.parametrize("signum", [signal.SIGUSR1, signal.SIGTERM])
def test_real_subprocess_signal_leaves_saving_to_completed_batch(tmp_path, signum):
    output = tmp_path / "saved.json"
    code = r'''
import json
from pathlib import Path
import signal
import sys
import time
from train import training_stop_signals

class Trainer:
    reason = None
    in_batch = True
    def request_stop(self, reason):
        self.reason = reason
    def save_checkpoint(self):
        assert not self.in_batch
        Path(sys.argv[1]).write_text(json.dumps({'reason': self.reason}))

trainer = Trainer()
old = signal.getsignal(signal.SIGTERM)
with training_stop_signals(trainer):
    print('READY', flush=True)
    deadline = time.monotonic() + 5
    while trainer.reason is None and time.monotonic() < deadline:
        time.sleep(.01)
    assert trainer.reason
    assert not Path(sys.argv[1]).exists()
    trainer.in_batch = False
    trainer.save_checkpoint()
assert signal.getsignal(signal.SIGTERM) == old
'''
    process = subprocess.Popen([sys.executable, "-u", "-c", code, str(output)], cwd=ROOT,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        assert process.stdout.readline().strip() == "READY"
        process.send_signal(signum)
        _, stderr = process.communicate(timeout=10)
        assert process.returncode == 0, stderr
        assert json.loads(output.read_text()) == {"reason": signal.Signals(signum).name}
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="Linux DataLoader fork behavior")
def test_forked_worker_keeps_default_sigterm_behavior():
    requests = []
    old = signal.signal(signal.SIGTERM, signal.SIG_DFL)
    try:
        with train.training_stop_signals(SimpleNamespace(request_stop=requests.append)):
            pid = os.fork()
            if pid == 0:
                os.kill(os.getpid(), signal.SIGTERM)
                os._exit(99)
            _, status = os.waitpid(pid, 0)
        assert os.WIFSIGNALED(status)
        assert os.WTERMSIG(status) == signal.SIGTERM
        assert requests == []
    finally:
        signal.signal(signal.SIGTERM, old)


@pytest.mark.parametrize("source", ["argument", "environment", "none"])
def test_cli_passes_stop_file_and_installs_handlers_only_around_run(tmp_path, monkeypatch, source):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"total_steps": 2, "dataset": {"augmentation": {}}}))
    stop = tmp_path / "stop-requested"
    monkeypatch.delenv("SONATA_STOP_FILE", raising=False)
    requests, calls = [], []
    original = signal.getsignal(signal.SIGUSR1)

    def run(**options):
        handler = signal.getsignal(signal.SIGUSR1)
        assert handler != original
        handler(signal.SIGUSR1, None)
        calls.append(options)

    trainer = SimpleNamespace(run=run, request_stop=requests.append)
    monkeypatch.setitem(sys.modules, "builder", SimpleNamespace(build_trainer=lambda spec: trainer))
    arguments = ["--config", str(config_path)]
    if source == "argument":
        arguments += ["--stop-file", str(stop)]
    elif source == "environment":
        monkeypatch.setenv("SONATA_STOP_FILE", str(stop))
    train.main(arguments)
    expected = {"stop_after": None}
    if source != "none":
        expected["stop_file"] = stop
    assert calls == [expected]
    assert requests == ["SIGUSR1"]
    assert signal.getsignal(signal.SIGUSR1) == original


@pytest.mark.parametrize("launcher", ["train_mig71.sbatch", "resume_ssl_recovery_mig71.sbatch"])
@pytest.mark.parametrize("signum", [signal.SIGUSR1, signal.SIGTERM])
def test_launcher_waits_for_checkpoint_after_warning_and_retains_child_status(tmp_path, launcher, signum):
    source = (ROOT / "slurm" / launcher).read_text()
    assert "#SBATCH --signal=B:USR1@300" in source
    start = source.index("SONATA_STOP_SIGNALS=0")
    # The first GPU preflight srun follows the shared stop/trap/wait definitions.
    end = source.index("srun --ntasks=1", start)
    helper = source[start:end]
    if launcher == "train_mig71.sbatch":
        # This launcher has argument validation between the helper and srun.
        helper = helper[:helper.index('export MPLCONFIGDIR=')]
    stop = tmp_path / "stop"
    ready = tmp_path / "ready"
    completed = tmp_path / "saved"
    child = tmp_path / "child.py"
    child.write_text(
        "from pathlib import Path\nimport sys, time\n"
        "stop, ready, saved = map(Path, sys.argv[1:])\n"
        "ready.write_text('ready')\n"
        "deadline=time.monotonic()+5\n"
        "while not stop.exists() and time.monotonic()<deadline: time.sleep(.01)\n"
        "assert stop.exists()\n"
        "time.sleep(.1)\n"
        "saved.write_text('checkpoint complete')\n"
        "raise SystemExit(7)\n"
    )
    script = tmp_path / "launcher.sh"
    script.write_text("set -euo pipefail\nexport SONATA_STOP_FILE=\"$1\"\n" + helper
                      + '\nrun_training "$2" "$3" "$1" "$4" "$5"\n')
    process = subprocess.Popen(["bash", str(script), str(stop), sys.executable, str(child),
                                str(ready), str(completed)], stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True)
    import time
    try:
        deadline = time.monotonic() + 5
        while not ready.exists() and process.poll() is None and time.monotonic() < deadline:
            time.sleep(.01)
        assert ready.exists()
        process.send_signal(signum)
        _, stderr = process.communicate(timeout=10)
        assert process.returncode == 7, stderr
        assert completed.read_text() == "checkpoint complete"
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)
