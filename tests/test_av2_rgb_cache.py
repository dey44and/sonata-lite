"""CPU cache preparation: full-source scope, spawned workers and safe reruns."""

from copy import deepcopy
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

import pytest

pytest.importorskip("pyarrow")

from scripts.prepare_av2_rgb import av2_reader_options, main
from test_av2_reader import write_log


@pytest.fixture
def cache_config(tmp_path):
    data = tmp_path / "av2"
    write_log(data, "train", "log-a", camera_names=("ring_front_center",))
    write_log(data, "train", "log-b", camera_names=("ring_front_center",))
    write_log(data, "val", "held-out", camera_names=("ring_front_center",))
    value = {
        "dataset": {"type": "MixedSSLDataset", "sources": [
            {"name": "nuscenes", "samples_per_epoch": 28130,
             "dataset": {"type": "OutdoorSSLDataset", "reader": {
                 "type": "NuScenesTemporalReader", "dataroot": "/not-read-or-constructed"}}},
            {"name": "av2", "samples_per_epoch": 2,
             "dataset": {"type": "OutdoorSSLDataset", "split": "train", "max_samples": 1,
                         "reader": {"type": "AV2Reader", "dataroot": str(data), "split": "train",
                                    "sweeps": 4, "max_samples": 1,
                                    "rgb": {"enabled": True, "cache_dir": str(tmp_path / "cache"),
                                            "cameras": ["ring_front_center"]}}}}]}}
    config = tmp_path / "config.json"
    config.write_text(json.dumps(value))
    return config, value


def test_dry_run_uses_all_native_train_scans_and_never_opens_other_sources(cache_config, tmp_path):
    config, _ = cache_config
    report = tmp_path / "dry.json"
    result = main(["--config", str(config), "--report", str(report), "--dry-run"])
    assert result["status"] == "planned" and not result["complete"]
    assert result["scope_is_full_configured_source"] and not result["full_configured_source_complete"]
    assert result["available_native_scans"] == result["requested_scans"] == 6
    assert result["requested_logs"] == 2
    assert result["native_sweeps_per_read"] == 1
    assert not result["epoch_subset_limit_applied"]
    assert not (tmp_path / "cache").exists()
    assert not list(tmp_path.glob("*.jsonl"))


def test_spawned_full_cache_then_validated_sequential_reuse(cache_config, tmp_path):
    config, _ = cache_config
    report = tmp_path / "spawn.json"
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    command = [sys.executable, "scripts/prepare_av2_rgb.py", "--config", str(config),
               "--report", str(report), "--workers", "2", "--log-every", "1"]
    completed = subprocess.run(command, cwd=Path(__file__).resolve().parents[1], env=env,
                               text=True, capture_output=True, timeout=60)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    first = json.loads(report.read_text())
    assert first["complete"] and first["status"] == "complete"
    assert first["full_configured_source_complete"]
    assert first["successful_scans"] == first["cache_misses"] == 6
    assert first["cache_hits"] == first["failed_scans"] == first["unprocessed_scans"] == 0
    assert first["point_count"] == 18 and first["colored_points"] == 12
    assert first["multiprocessing_context"] == "spawn"
    assert not first["gpu_or_training_started"]
    journal = [json.loads(line) for line in Path(first["records_jsonl"]).read_text().splitlines()]
    assert len(journal) == 6 and len({row["sample_token"] for row in journal}) == 6
    assert len(list((tmp_path / "cache").rglob("*.npz"))) == 6
    second = main(["--config", str(config), "--report", str(report), "--workers", "1"])
    assert second["complete"] and second["cache_hits"] == 6 and second["cache_misses"] == 0
    assert second["records_jsonl"] != first["records_jsonl"]
    assert Path(first["records_jsonl"]).exists()


def test_corrupt_entry_is_recomputed_and_not_hard_skipped(cache_config, tmp_path):
    config, _ = cache_config
    args = ["--config", str(config), "--report", str(tmp_path / "selected.json"),
            "--workers", "1", "--sample-token", "log-a/1000000000"]
    first = main(args)
    path, = list((tmp_path / "cache").rglob("*.npz"))
    path.write_bytes(b"interrupted write")
    second = main(args)
    assert first["cache_misses"] == second["cache_misses"] == 1
    assert second["cache_hits"] == 0 and second["complete"]
    assert not second["full_configured_source_complete"]
    assert path.stat().st_size > 100


def test_projection_failure_writes_failed_manifest_and_returns_nonzero(cache_config, tmp_path):
    config, value = cache_config
    data = Path(value["dataset"]["sources"][1]["dataset"]["reader"]["dataroot"])
    (data / "train/log-a/sensors/lidar/1000000000.feather").write_bytes(b"broken feather")
    report = tmp_path / "failure.json"
    with pytest.raises(SystemExit) as stopped:
        main(["--config", str(config), "--report", str(report), "--workers", "1"])
    assert stopped.value.code == 1
    result = json.loads(report.read_text())
    assert not result["complete"] and result["status"] == "failed"
    assert result["failed_scans"] == 1 and result["successful_scans"] == 0
    assert result["unprocessed_scans"] == 5
    assert result["first_error"]["sample_token"] == "log-a/1000000000"
    assert len(Path(result["records_jsonl"]).read_text().splitlines()) == 1


def test_log_shards_are_disjoint_and_cover_source(cache_config, tmp_path):
    config, _ = cache_config
    reports = [main(["--config", str(config), "--report", str(tmp_path / f"shard-{index}.json"),
                     "--workers", "1", "--shard-count", "2", "--shard-index", str(index)])
               for index in range(2)]
    sets = [{json.loads(line)["sample_token"] for line in Path(report["records_jsonl"]).read_text().splitlines()}
            for report in reports]
    assert not sets[0] & sets[1]
    assert len(sets[0] | sets[1]) == 6
    assert all(report["successful_scans"] == 3 and report["requested_logs"] == 1 for report in reports)
    assert not any(report["full_configured_source_complete"] for report in reports)


def test_interruption_reports_partial_scope_and_next_invocation_resumes(cache_config, tmp_path, monkeypatch):
    from datasets.av2 import AV2Reader
    config, _ = cache_config
    real_read = AV2Reader.read

    def interrupt_after_one(reader, token):
        item = real_read(reader, token)
        os.kill(os.getpid(), signal.SIGTERM)
        return item

    monkeypatch.setattr(AV2Reader, "read", interrupt_after_one)
    report = tmp_path / "interrupted.json"
    args = ["--config", str(config), "--report", str(report), "--workers", "1"]
    with pytest.raises(SystemExit) as stopped:
        main(args)
    assert stopped.value.code == 130
    partial = json.loads(report.read_text())
    assert partial["status"] == "interrupted" and partial["signals"] == ["SIGTERM"]
    assert partial["successful_scans"] == 1 and partial["unprocessed_scans"] == 5
    assert not partial["full_configured_source_complete"]
    monkeypatch.setattr(AV2Reader, "read", real_read)
    resumed = main(args)
    assert resumed["full_configured_source_complete"]
    assert resumed["cache_hits"] == 1 and resumed["cache_misses"] == 5


@pytest.mark.parametrize("kind", ["reader-val", "wrapper-val", "duplicate", "absent"])
def test_reader_extraction_rejects_ambiguous_or_held_out_sources(cache_config, kind):
    _, value = cache_config
    value = deepcopy(value)
    source = value["dataset"]["sources"][1]
    if kind == "reader-val":
        source["dataset"]["reader"]["split"] = "val"
    elif kind == "wrapper-val":
        source["dataset"]["split"] = "val"
    elif kind == "duplicate":
        value["dataset"]["sources"].append(deepcopy(source))
    else:
        value["dataset"]["sources"].pop()
    with pytest.raises(ValueError):
        av2_reader_options(value)


@pytest.mark.parametrize("extra", [
    ["--workers", "0"], ["--max-samples", "0"], ["--log-every", "0"],
    ["--shard-count", "0"], ["--shard-count", "2", "--shard-index", "2"],
    ["--sample-token", "held-out/1000000000"],
])
def test_invalid_cli_selections_fail_before_writing_caches(cache_config, tmp_path, extra):
    config, _ = cache_config
    report = tmp_path / "invalid.json"
    with pytest.raises(SystemExit) as stopped:
        main(["--config", str(config), "--report", str(report), *extra])
    assert stopped.value.code == 2
    assert not report.exists() and not (tmp_path / "cache").exists()
