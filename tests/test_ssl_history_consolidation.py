"""Protect metric fidelity and historical clocks during W&B history import."""

import builtins
import hashlib
import json
import math
import os

import pytest

import scripts.consolidate_ssl1785_2067 as consolidation
from scripts.consolidate_ssl1785_2067 import equal, payload


@pytest.mark.parametrize("expected,observed,matches", [
    (math.inf, "Infinity", True),
    (-math.inf, "-Infinity", True),
    (math.nan, "NaN", True),
    (math.inf, math.inf, True),
    (math.inf, "-Infinity", False),
    (math.inf, None, False),
    (math.inf, 0.0, False),
    (math.nan, 0.0, False),
    (1.0, "1.0", False),
    (1.0, 1.0 + 1e-14, True),
    (1.0, 2.0, False),
])
def test_metric_comparison_preserves_nonfinite_semantics(expected, observed, matches):
    assert equal(expected, observed) is matches


@pytest.mark.parametrize("step,updates,job", [(74490, 74460, 1785), (74500, 74470, 2067)])
def test_import_keeps_original_clocks_as_provenance(step, updates, job):
    row = {"train/step": step, "train/optimizer_steps": updates, "train/loss": 2.5,
           "train/grad_norm": math.inf, "train/optimizer_step": False,
           "_step": 19, "_timestamp": 1795000000.0, "_runtime": 30.0}
    result = payload(row)
    assert all(k not in result for k in ("_step", "_timestamp", "_runtime"))
    assert result["source/wandb_step"] == 19
    assert result["source/timestamp"] == row["_timestamp"]
    assert result["source/runtime_seconds"] == 30.0
    assert result["source/job_id"] == job
    assert result["train/step"] == step
    assert result["train/amp_skipped_updates"] == 31
    assert result["train/grad_norm"] == math.inf
    assert result["train/optimizer_step"] is False
    assert row["_step"] == 19


def archive_snapshot(root):
    """Record every archive file's contents/link target and modification time."""
    result = {}
    for path in sorted(root.rglob("*")):
        relative = str(path.relative_to(root))
        if path.is_symlink():
            result[relative] = ("symlink", str(path.readlink()), path.lstat().st_mtime_ns)
        elif path.is_file():
            result[relative] = ("file", path.read_bytes(), path.stat().st_mtime_ns)
    return result


@pytest.fixture
def renamed_completed_archive(tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    original = runs / "ssl1785-2067-consolidated"
    original.mkdir()
    (original / "sources").mkdir()
    checkpoints = tmp_path / "checkpoints"
    checkpoints.mkdir()
    resume = checkpoints / "resume.pt"
    final = checkpoints / "final.pt"
    resume.write_bytes(b"resume checkpoint stub\n")
    final.write_bytes(b"final checkpoint stub\n")

    files = {
        "config.json": json.dumps({"output_dir": str(original), "consolidation": {"analysis_only": True}}) + "\n",
        "metrics.jsonl": '{"step": 0}\n',
        "history-wandb.jsonl": '{"train/step": 0}\n',
        "original-abandoned-tail.jsonl": "",
        "sources/job1785-wandb-history.jsonl": '{"train/step": 0}\n',
        "sources/job2067-wandb-history.jsonl": '{"train/step": 74500}\n',
        "README.md": "Historical archive at " + str(original) + "\n",
    }
    for relative, content in files.items():
        (original / relative).write_text(content)
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {
        "kind": "consolidated_ssl_analysis", "source_jobs": [1785, 2067],
        "source_run_ids": [consolidation.PARENT, consolidation.RESUMED],
        "global_step": consolidation.TOTAL,
        "resume_checkpoint": {"path": str(resume), "sha256": digest(resume)},
        "final_checkpoint": {"path": str(final), "sha256": digest(final)},
        "files": {relative: {"bytes": (original / relative).stat().st_size,
                              "sha256": digest(original / relative)} for relative in files},
    }
    (original / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (original / "wandb-run.json").write_text(json.dumps({
        "id": "finished-analysis", "url": "https://example.invalid/finished-analysis",
        "state": "finished", "manifest_sha256": digest(original / "manifest.json"),
    }) + "\n")
    (original / "last.pt").symlink_to(final)
    # Distinct historical times make even a same-byte rewrite observable.
    for index, path in enumerate(sorted(original.rglob("*"))):
        if path.is_file() or path.is_symlink():
            stamp = 1234567890000000000 + index
            os.utime(path, ns=(stamp, stamp), follow_symlinks=False)
    renamed = runs / "nuscenes-xyzi-80ep"
    original.rename(renamed)
    original.symlink_to(renamed, target_is_directory=True)
    return original, renamed, manifest


def prohibit_rebuild(monkeypatch):
    def unexpected_history_read(_path):
        raise AssertionError("a completed archive must not re-enter history reconstruction")

    original_import = builtins.__import__

    def lightweight_import(name, *args, **kwargs):
        if name.split(".", 1)[0] in ("torch", "wandb"):
            raise AssertionError("completed archive validation must not import Torch or W&B")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(consolidation, "read_rows", unexpected_history_read)
    monkeypatch.setattr(builtins, "__import__", lightweight_import)


def test_completed_build_reuses_renamed_archive_and_compatibility_alias_without_writes(
    renamed_completed_archive, monkeypatch,
):
    alias, renamed, manifest = renamed_completed_archive
    before = archive_snapshot(renamed)
    alias_time = alias.lstat().st_mtime_ns
    with monkeypatch.context() as guarded:
        prohibit_rebuild(guarded)
        assert consolidation.build(renamed) == manifest
        assert consolidation.build(alias) == manifest
    assert archive_snapshot(renamed) == before
    assert alias.is_symlink() and alias.resolve() == renamed
    assert alias.lstat().st_mtime_ns == alias_time
    assert json.loads((renamed / "config.json").read_text())["output_dir"] == str(alias)
    # Historical output_dir is provenance, not a live path dependency. The
    # renamed archive must also work when the user removes the old alias.
    alias.unlink()
    with monkeypatch.context() as guarded:
        prohibit_rebuild(guarded)
        assert consolidation.build(renamed) == manifest
    assert not alias.exists() and not alias.is_symlink()
    assert archive_snapshot(renamed) == before


def test_completed_build_rejects_corruption_instead_of_rewriting_the_archive(
    renamed_completed_archive, monkeypatch,
):
    alias, renamed, _manifest = renamed_completed_archive
    # Preserve the byte count; content-digest validation must detect this.
    (renamed / "metrics.jsonl").write_text('{"step": 1}\n')
    after_corruption = archive_snapshot(renamed)
    with monkeypatch.context() as guarded:
        prohibit_rebuild(guarded)
        with pytest.raises(ValueError, match="changed|missing"):
            consolidation.build(alias)
    assert archive_snapshot(renamed) == after_corruption


