"""Schedule sizing and bounded batch-search behavior, without CUDA."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

SPEC = importlib.util.spec_from_file_location(
    "prepare_mig71", Path(__file__).resolve().parents[1] / "scripts/prepare_mig71.py")
PREPARE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PREPARE)


def test_recipe_uses_real_split_size_and_preserves_template(tmp_path):
    template = {"optimizer": {"lr": 0.0001, "weight_decay": .04},
                "dataset": {"augmentation": {"max_size": 16384,
                    "mask_schedule": {"total_steps": 10000}}}}
    config = PREPARE.resolve_config(template, 28130, 16, 200, tmp_path)
    assert config["total_steps"] == 351600
    assert config["batch_size"] == 16
    assert config["drop_last"] is True
    assert config["optimizer"]["lr"] == pytest.approx(.004 * 16 / 96)
    assert config["lr_schedule"] == {"type": "OneCycleLR", "pct_start": .05,
                                    "div_factor": 10., "final_div_factor": 1000.}
    assert config["weight_decay_schedule"]["final_value"] == .2
    assert config["dataset"]["augmentation"]["mask_schedule"]["total_steps"] == 351600
    assert config["dataset"]["augmentation"]["max_size"] == 16384
    assert template["dataset"]["augmentation"]["mask_schedule"]["total_steps"] == 10000


@pytest.mark.parametrize("limit,maximum", [(1, 96), (13, 96), (96, 96), (7, 7)])
def test_search_finds_highest_passing_integer(limit, maximum):
    seen = []
    def probe(batch):
        assert batch not in seen
        seen.append(batch)
        return batch <= limit
    assert PREPARE.largest_passing_batch(probe, maximum) == min(limit, maximum)
    assert len(seen) < 16


def test_search_fails_if_batch_one_cannot_fit():
    with pytest.raises(RuntimeError, match="Batch size 1"):
        PREPARE.largest_passing_batch(lambda batch: False, 96)


def test_search_propagates_native_errors():
    def probe(batch):
        raise RuntimeError("FlashAttention ABI mismatch")
    with pytest.raises(RuntimeError, match="ABI mismatch"):
        PREPARE.largest_passing_batch(probe, 96)


def test_extension_errors_are_not_all_classified_as_memory_failures():
    assert PREPARE.is_cuda_oom(RuntimeError("CUDA error: out of memory"))
    assert PREPARE.is_cuda_oom(RuntimeError("cudaErrorMemoryAllocation"))
    assert not PREPARE.is_cuda_oom(RuntimeError("no kernel image is available"))
    assert not PREPARE.is_cuda_oom(RuntimeError("CUDA error: illegal memory access"))


def test_batch_larger_than_dataset_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="exceeds"):
        PREPARE.resolve_config({}, 1, 2, 200, tmp_path)


def test_probe_allows_scaler_backoff_before_required_successes():
    def attempt(offset):
        return {"optimizer_step": offset >= 5, "amp_overflow": offset < 5}
    report = PREPARE.collect_successful_updates(attempt, 3)
    assert report["successful_updates"] == 3
    assert report["attempts"] == 8
    assert report["amp_overflow_attempts"] == 5


def test_probe_stabilization_is_bounded_and_keeps_failure_details():
    report = {}
    with pytest.raises(RuntimeError, match="0/3.*19 attempts.*19 AMP"):
        PREPARE.collect_successful_updates(
            lambda offset: {"optimizer_step": False, "amp_overflow": True},
            3, report=report)
    assert report["attempts"] == 19
    assert report["successful_updates"] == 0


def test_probe_preserves_native_failure_during_stabilization():
    def attempt(offset):
        raise RuntimeError("illegal memory access")
    with pytest.raises(RuntimeError, match="illegal memory access"):
        PREPARE.collect_successful_updates(attempt, 3)


@pytest.fixture
def preparation_cli(tmp_path, monkeypatch):
    import builder

    scan = SimpleNamespace(stat=lambda: SimpleNamespace(st_size=20))

    class Dataset:
        sample_tokens = tuple(range(32))
        reader = SimpleNamespace(_keyframes={
            token: SimpleNamespace(lidar_path=scan) for token in sample_tokens
        })

        def __len__(self):
            return len(self.sample_tokens)

    monkeypatch.setattr(builder, "build_dataset", lambda config: Dataset())
    template = {"batch_size": 16, "optimizer": {"lr": .0001},
                "dataset": {"augmentation": {"mask_schedule": {"total_steps": 10000}}}}
    config_path, output = tmp_path / "template.json", tmp_path / "run"
    probes = []

    def run_worker(command, **kwargs):
        batch = int(command[command.index("--batch-size") + 1])
        probes.append(batch)
        result_path = Path(command[command.index("--worker-result") + 1])
        result_path.write_text(json.dumps({
            "batch_size": batch, "status": "passed" if batch <= 17 else "oom",
        }))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(PREPARE.subprocess, "run", run_worker)

    def invoke(*arguments):
        config_path.write_text(json.dumps(template))
        result = PREPARE.main(["--config", str(config_path),
                               "--output-dir", str(output), *arguments])
        assert result == 0
        return json.loads((output / "resolved_config.json").read_text())

    return SimpleNamespace(invoke=invoke, template=template, probes=probes, output=output)


@pytest.mark.parametrize("configured_batch", [8, 16])
def test_cli_probes_only_configured_batch_by_default(preparation_cli, configured_batch):
    preparation_cli.template["batch_size"] = configured_batch
    config = preparation_cli.invoke()
    assert preparation_cli.probes == [configured_batch]
    assert config["batch_size"] == configured_batch
    assert config["total_steps"] == 200 * (32 // configured_batch)
    assert config["dataset"]["augmentation"]["mask_schedule"]["total_steps"] == config["total_steps"]
    assert config["optimizer"]["lr"] == pytest.approx(.004 * configured_batch / 96)


def test_cli_searches_for_larger_batch_only_with_auto_batch(preparation_cli):
    config = preparation_cli.invoke("--auto-batch")
    assert config["batch_size"] == 17
    assert preparation_cli.probes[:5] == [1, 2, 4, 8, 16]
    assert 18 in preparation_cli.probes
    assert 17 in preparation_cli.probes


def test_cli_explicit_batch_overrides_template_without_search(preparation_cli):
    config = preparation_cli.invoke("--batch-size", "12")
    assert config["batch_size"] == 12
    assert preparation_cli.probes == [12]


def test_cpu_preparation_uses_template_batch_without_gpu_probe(preparation_cli):
    config = preparation_cli.invoke("--prepare-only")
    assert config["batch_size"] == 16
    assert config["total_steps"] == 400
    assert preparation_cli.probes == []
    calibration = json.loads((preparation_cli.output / "calibration.json").read_text())
    assert calibration["status"] == "not_run"


def test_cli_uses_configured_80_epoch_horizon_without_implicit_200_override(preparation_cli):
    preparation_cli.template["epochs"] = 80
    config = preparation_cli.invoke("--prepare-only")
    assert config["epochs"] == 80
    assert config["total_steps"] == 160  # Two batches/epoch in this fixture.
    assert config["dataset"]["augmentation"]["mask_schedule"]["total_steps"] == 160
    assert config["optimizer"]["lr"] == pytest.approx(.004 * 16 / 96)
    summary = json.loads((preparation_cli.output / "preparation.json").read_text())
    assert summary["epochs"] == 80
    assert summary["adaptation"].startswith("80 nuScenes")


def test_cli_explicit_epoch_count_overrides_configured_horizon(preparation_cli):
    preparation_cli.template["epochs"] = 80
    config = preparation_cli.invoke("--prepare-only", "--epochs", "120")
    assert config["epochs"] == 120
    assert config["total_steps"] == 240


def test_cli_rejects_invalid_configured_epoch_count(preparation_cli):
    preparation_cli.template["epochs"] = 0
    with pytest.raises(SystemExit) as error:
        preparation_cli.invoke("--prepare-only")
    assert error.value.code == 2
    assert not preparation_cli.output.exists()


@pytest.mark.parametrize("arguments", [
    ("--batch-size", "16", "--auto-batch"),
    ("--prepare-only", "--auto-batch"),
])
def test_cli_rejects_conflicting_batch_modes_before_probing(preparation_cli, arguments):
    with pytest.raises(SystemExit) as error:
        preparation_cli.invoke(*arguments)
    assert error.value.code == 2
    assert preparation_cli.probes == []
    assert not preparation_cli.output.exists()
