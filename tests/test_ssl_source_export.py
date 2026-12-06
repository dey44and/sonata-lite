"""Keep archived training evidence faithful without mutating source runs."""

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.export_ssl_consolidation_sources import export_source


class SourceRun:
    state = "finished"
    id = "source123"
    path = ["entity", "project", id]
    name = "original"
    url = "https://example.test/source123"
    created_at = "2026-12-01T00:00:00Z"
    lastHistoryStep = 1

    def __init__(self):
        self.config = {"batch_size": 16}
        self.summary = {"train/step": 10}
        self._attrs = {"historyKeys": {"keys": {
            "system/cpu": {"typeCounts": [{"type": "number", "count": 2}]}
        }}}
        self.scans = 0
        self.system_reads = 0
        self.downloads = []

    def scan_history(self, **kwargs):
        assert kwargs == {"page_size": 1000, "use_cache": False}
        self.scans += 1
        return iter([
            {"train/step": 0, "train/grad_norm": math.inf, "_timestamp": 100.0},
            {"train/step": 10, "train/loss": 2.5, "_timestamp": 110.0},
        ])

    def history(self, **kwargs):
        assert kwargs == {"stream": "system", "samples": 1_000_000, "pandas": False}
        self.system_reads += 1
        return [{"_timestamp": 100.0}, {"_timestamp": 110.0, "system.cpu": 3.0}]

    def files(self):
        def file(name):
            def download(*, root, replace):
                assert replace is False
                self.downloads.append(name)
                (Path(root) / name).write_text("archived ordinary run file")
            return SimpleNamespace(name=name, download=download)
        return [file("config.yaml"), file("unrelated-private-file.txt")]


@pytest.fixture
def source(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(__version__="test"))
    run = SourceRun()
    run_dir = tmp_path / "original"
    run_dir.mkdir()
    (run_dir / "metrics.jsonl").write_text('{"step": 0, "grad_norm": Infinity}\n')
    (run_dir / "config.json").write_text('{"batch_size": 16}\n')
    api = SimpleNamespace(run=lambda path: run)
    return api, run, run_dir, tmp_path / "combined"


def archive(source):
    api, run, run_dir, output = source
    return export_source(api, output, 2245, run.id, run_dir, "entity", "project")


def test_export_preserves_original_values_and_records_system_sampling(source):
    _, run, run_dir, output = source
    original = (run_dir / "metrics.jsonl").read_bytes()
    archive(source)
    sources = output / "sources"
    rows = [json.loads(row) for row in (sources / "job2245-wandb-history.jsonl").read_text().splitlines()]
    assert rows[0]["train/grad_norm"] == math.inf
    assert rows[0]["_timestamp"] == 100.0
    assert (sources / "job2245-local-metrics.jsonl").read_bytes() == original
    assert (run_dir / "metrics.jsonl").read_bytes() == original
    assert run.downloads == ["config.yaml"]
    telemetry = json.loads((sources / "job2245-system-export.json").read_text())
    assert telemetry["total_rows_match_expected_source_cpu_count"] is True
    assert telemetry["null_cpu_is_initial_row_only"] is True
    assert "sampled" in telemetry["sampling_caveat"]


def test_repeated_export_reuses_unchanged_sources(source):
    _, run, _, output = source
    archive(source)
    original = (output / "sources/job2245-wandb-history.jsonl").read_bytes()
    archive(source)
    assert run.scans == run.system_reads == 1
    assert run.downloads == ["config.yaml"]
    assert (output / "sources/job2245-wandb-history.jsonl").read_bytes() == original


def test_changed_native_history_is_rejected_without_overwriting_archive(source):
    _, _, run_dir, output = source
    archive(source)
    preserved = (output / "sources/job2245-local-metrics.jsonl").read_bytes()
    (run_dir / "metrics.jsonl").write_text('{"step": 1}\n')
    with pytest.raises(RuntimeError, match="Archived native source differs"):
        archive(source)
    assert (output / "sources/job2245-local-metrics.jsonl").read_bytes() == preserved


def test_changed_remote_config_is_rejected(source):
    _, run, _, _ = source
    archive(source)
    run.config = {"batch_size": 64}
    with pytest.raises(RuntimeError, match="Source identity/config changed"):
        archive(source)


def test_incomplete_remote_history_is_rejected(source):
    _, run, _, output = source
    run.summary = {"train/step": 20}
    with pytest.raises(ValueError, match="does not reach source summary"):
        archive(source)
    assert not (output / "sources/job2245-wandb-history.jsonl").exists()


def test_running_source_is_rejected(source):
    _, run, _, _ = source
    run.state = "running"
    with pytest.raises(ValueError, match="must be finished"):
        archive(source)
    assert run.scans == run.system_reads == 0
