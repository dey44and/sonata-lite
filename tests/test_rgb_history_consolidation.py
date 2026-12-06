"""Preserve dense RGB lineage and the off-cadence checkpoint handoff."""

from copy import deepcopy
import hashlib
import json
import math
import sys
from types import SimpleNamespace

import pytest

import scripts.consolidate_rgb2245_2471 as consolidation
from scripts.consolidate_rgb2245_2471 import (
    artifact_paths,
    build_dense_history,
    history_payload,
    merge_sparse_history,
    validate_native_state,
    validate_remote_native,
)


def remote(step, **values):
    return {"train/step": step, **values}


def native(step, **values):
    return {"step": step, "loss": 2.0, **values}


def test_sparse_remote_can_start_after_the_non_logging_boundary():
    parent = [remote(127940, **{"train/loss": 4.0}), remote(0)]
    resumed = [remote(140639), remote(127950, **{"train/loss": 3.0})]
    original = deepcopy((parent, resumed))
    canonical, abandoned = merge_sparse_history(
        parent, resumed, boundary=127941, total_steps=140640,
    )
    assert [row["train/step"] for row in canonical] == [0, 127940, 127950, 140639]
    assert abandoned == []
    assert canonical[2]["train/loss"] == 3.0
    assert (parent, resumed) == original


def test_sparse_merge_archives_the_whole_parent_tail_without_inventing_gap_rows():
    parent = [remote(0), remote(10), remote(11, branch="abandoned"), remote(12)]
    resumed = [remote(15), remote(19)]
    canonical, abandoned = merge_sparse_history(parent, resumed, boundary=11, total_steps=20)
    assert [row["train/step"] for row in canonical] == [0, 10, 15, 19]
    assert [row["train/step"] for row in abandoned] == [11, 12]
    assert canonical[0] is not parent[0]
    assert abandoned[0] is not parent[2]


def test_sparse_system_rows_are_not_treated_as_training_rows():
    canonical, _ = merge_sparse_history(
        [{"_step": 0, "system/gpu": 80}, remote(0)],
        [{"_step": 0}, remote(15)], boundary=11, total_steps=20,
    )
    assert [row["train/step"] for row in canonical] == [0, 15]


@pytest.mark.parametrize("source", ["parent", "resumed"])
def test_sparse_merge_rejects_duplicate_steps_in_either_source(source):
    parent, resumed = [remote(0)], [remote(15)]
    (parent if source == "parent" else resumed).append(remote(0 if source == "parent" else 15))
    with pytest.raises(ValueError):
        merge_sparse_history(parent, resumed, boundary=11, total_steps=20)


def test_sparse_continuation_cannot_own_steps_before_the_checkpoint():
    with pytest.raises(ValueError):
        merge_sparse_history([remote(0)], [remote(10), remote(15)], boundary=11, total_steps=20)


@pytest.mark.parametrize("source", ["parent", "resumed"])
@pytest.mark.parametrize("step", [-1, True, 1.5, float("nan"), 20])
def test_sparse_steps_must_be_valid_zero_based_steps_within_the_horizon(source, step):
    parent, resumed = [remote(0)], [remote(15)]
    (parent if source == "parent" else resumed).append(remote(step))
    with pytest.raises(ValueError):
        merge_sparse_history(parent, resumed, boundary=11, total_steps=20)


def test_dense_history_uses_both_complete_native_sources_and_the_exact_boundary():
    parent = [native(i, elapsed_seconds=100 + i, custom={"source": "parent"}) for i in range(5)]
    resumed = [native(i, elapsed_seconds=i - 3, custom={"source": "resumed"}) for i in range(3, 8)]
    before = deepcopy((parent, resumed))
    canonical = build_dense_history(
        parent, resumed, boundary=3, total_steps=8,
        parent_run_id="parent-rgb", resumed_run_id="resumed-rgb",
    )
    assert [row["step"] for row in canonical] == list(range(8))
    assert len(canonical) == 8
    assert canonical[2]["elapsed_seconds"] == 102
    assert canonical[3]["elapsed_seconds"] == 0
    assert canonical[2]["custom"] == {"source": "parent"}
    assert canonical[3]["custom"] == {"source": "resumed"}
    assert canonical[2]["_lineage"]["source_run_id"] == "parent-rgb"
    assert canonical[3]["_lineage"]["source_run_id"] == "resumed-rgb"
    assert canonical[0] is not parent[0]
    assert canonical[3] is not resumed[0]
    assert (parent, resumed) == before


@pytest.mark.parametrize("parent,resumed", [
    ([native(1), native(2)], [native(3), native(4), native(5)]),
    ([native(0), native(2)], [native(3), native(4), native(5)]),
    ([native(0), native(1), native(2)], [native(4), native(5)]),
    ([native(0), native(1), native(2)], [native(3), native(5)]),
    ([native(0), native(1), native(2)], [native(3), native(4)]),
])
def test_dense_history_does_not_interpolate_missing_native_batches(parent, resumed):
    with pytest.raises(ValueError):
        build_dense_history(
            parent, resumed, boundary=3, total_steps=6,
            parent_run_id="parent", resumed_run_id="resumed",
        )


@pytest.mark.parametrize("source", ["parent", "resumed"])
def test_dense_history_rejects_duplicate_native_steps(source):
    parent = [native(i) for i in range(3)]
    resumed = [native(i) for i in range(3, 6)]
    (parent if source == "parent" else resumed).append(native(0 if source == "parent" else 3))
    with pytest.raises(ValueError):
        build_dense_history(
            parent, resumed, boundary=3, total_steps=6,
            parent_run_id="parent", resumed_run_id="resumed",
        )


def test_dense_history_preserves_amp_diagnostics_and_boolean_flags():
    canonical = build_dense_history(
        [native(0, grad_norm=math.inf, optimizer_step=False)],
        [native(1, grad_norm=math.nan, optimizer_step=False),
         native(2, grad_norm=3., optimizer_step=True)],
        boundary=1, total_steps=3, parent_run_id="parent", resumed_run_id="resumed",
    )
    assert math.isinf(canonical[0]["grad_norm"])
    assert math.isnan(canonical[1]["grad_norm"])
    assert canonical[0]["optimizer_step"] is False
    assert canonical[1]["optimizer_step"] is False
    assert canonical[2]["optimizer_step"] is True


@pytest.fixture
def payload_options():
    return {
        "boundary": 127941, "total_steps": 140640, "batches_per_epoch": 1758,
        "parent_job_id": 2245, "resumed_job_id": 2471,
        "parent_run_id": "parent-rgb", "resumed_run_id": "resumed-rgb",
    }


@pytest.mark.parametrize("step,updates,job,run", [
    (127940, 127886, 2245, "parent-rgb"),
    (127941, 127887, 2471, "resumed-rgb"),
    (127950, 127896, 2471, "resumed-rgb"),
])
def test_payload_preserves_source_clocks_and_zero_based_batch_semantics(
    payload_options, step, updates, job, run,
):
    original = remote(step, **{
        "train/optimizer_steps": updates, "train/loss": 2.5,
        "train/grad_norm": math.inf, "train/optimizer_step": False,
        "_step": 19, "_timestamp": 1795000000., "_runtime": 30.,
    })
    before = deepcopy(original)
    result = history_payload(original, **payload_options)
    assert result["train/step"] == step
    assert result["train/completed_batches"] == step + 1
    assert result["train/epoch"] == pytest.approx((step + 1) / 1758)
    assert result["train/amp_skipped_updates"] == 55
    assert result["source/job_id"] == job
    assert result["source/run_id"] == run
    assert result["source/wandb_step"] == 19
    assert result["source/timestamp"] == 1795000000.
    assert result["source/runtime_seconds"] == 30.
    assert not {"_step", "_timestamp", "_runtime"} & result.keys()
    assert result["train/optimizer_step"] is False
    assert math.isinf(result["train/grad_norm"])
    assert original == before


def test_payload_runtime_offset_never_rewrites_the_original_source_clock(payload_options):
    row = remote(127950, **{"train/optimizer_steps": 127896, "_runtime": 7.})
    result = history_payload(row, **payload_options, runtime_offset=1000.)
    assert result["source/runtime_seconds"] == 7.
    assert result["source/joined_reported_runtime_seconds"] == 1007.
    assert row["_runtime"] == 7.


def test_parent_runtime_never_receives_the_continuation_offset(payload_options):
    row = remote(127940, **{"train/optimizer_steps": 127886, "_runtime": 7.})
    result = history_payload(row, **payload_options, runtime_offset=1000.)
    assert result["source/runtime_seconds"] == 7.
    assert result["source/joined_reported_runtime_seconds"] == 7.


@pytest.mark.parametrize("field", ["train/epoch", "train/completed_batches", "train/amp_skipped_updates"])
def test_payload_refuses_to_overwrite_an_original_metric_with_a_derived_value(payload_options, field):
    row = remote(127950, **{"train/optimizer_steps": 127896, field: 12})
    with pytest.raises(ValueError):
        history_payload(row, **payload_options)
    assert row[field] == 12


def counter_rows():
    return [
        native(10, optimizer_steps=8, lr_scheduler_steps=8, optimizer_step=True, grad_norm=2.),
        native(11, optimizer_steps=8, lr_scheduler_steps=8, optimizer_step=False, grad_norm=math.inf),
        native(12, optimizer_steps=9, lr_scheduler_steps=9, optimizer_step=True, grad_norm=3.),
    ]


def test_native_state_checks_optimizer_and_scheduler_clocks_across_amp_skip():
    rows = counter_rows()
    before = deepcopy(rows)
    validate_native_state(rows, initial_optimizer_steps=7, final_optimizer_steps=9)
    assert rows == before


@pytest.mark.parametrize("flag", [0, 1, None, "false"])
def test_native_optimizer_update_flags_must_remain_booleans(flag):
    rows = counter_rows()
    rows[1]["optimizer_step"] = flag
    with pytest.raises(ValueError):
        validate_native_state(rows, initial_optimizer_steps=7, final_optimizer_steps=9)


@pytest.mark.parametrize("change", [
    "optimizer_increment", "skip_increment", "scheduler_increment", "final_counter",
])
def test_native_state_rejects_counter_discontinuities(change):
    rows = counter_rows()
    final = 9
    if change == "optimizer_increment":
        rows[0]["optimizer_steps"] = 9
    elif change == "skip_increment":
        rows[1]["optimizer_steps"] = rows[1]["lr_scheduler_steps"] = 9
    elif change == "scheduler_increment":
        rows[1]["lr_scheduler_steps"] = 9
    else:
        final = 10
    with pytest.raises(ValueError):
        validate_native_state(rows, initial_optimizer_steps=7, final_optimizer_steps=final)


@pytest.mark.parametrize("loss", [math.inf, -math.inf, math.nan])
def test_native_state_requires_finite_loss_but_allows_infinite_gradient_diagnostics(loss):
    rows = counter_rows()
    rows[1]["loss"] = loss
    with pytest.raises(ValueError):
        validate_native_state(rows, initial_optimizer_steps=7, final_optimizer_steps=9)


def test_remote_native_comparison_preserves_metrics_and_normalizes_ieee_encoding():
    local = [native(10, optimizer_steps=8, optimizer_step=False, grad_norm=math.inf)]
    logged = [remote(10, **{
        "train/loss": 2.0, "train/optimizer_steps": 8,
        "train/optimizer_step": False, "train/grad_norm": "Infinity",
        "_step": 0, "_runtime": 7.0,
    })]
    before = deepcopy((local, logged))
    validate_remote_native(logged, local)
    assert (local, logged) == before


def test_remote_metric_without_a_native_counterpart_is_rejected():
    logged = [remote(10, **{"train/loss": 2.0, "train/unrecognized_metric": 123})]
    with pytest.raises((ValueError, KeyError)):
        validate_remote_native(logged, [native(10)])


def test_remote_training_step_without_a_native_row_is_rejected():
    with pytest.raises((ValueError, KeyError)):
        validate_remote_native([remote(11, **{"train/loss": 2.0})], [native(10)])


@pytest.mark.parametrize("native_flag,logged_flag", [(False, 0), (True, 1), (True, 1.0)])
def test_remote_verification_distinguishes_boolean_update_flags_from_numbers(native_flag, logged_flag):
    with pytest.raises(ValueError):
        validate_remote_native(
            [remote(10, **{"train/optimizer_step": logged_flag})],
            [native(10, optimizer_step=native_flag)],
        )


@pytest.mark.parametrize("value", [None, 0.0, "-Infinity"])
def test_remote_infinite_gradient_cannot_be_silently_zeroed_or_dropped(value):
    with pytest.raises(ValueError):
        validate_remote_native(
            [remote(10, **{"train/grad_norm": value})],
            [native(10, grad_norm=math.inf)],
        )


def manifest_entry(path):
    content = path.read_bytes()
    return {"bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}


@pytest.fixture
def artifact_output(tmp_path):
    output = tmp_path / "output"
    output.mkdir()
    (output / "README.md").write_text("Analysis only.\n")
    (output / "manifest.json").write_text("{}\n")
    return output


def test_artifact_can_include_normal_history_files(artifact_output):
    history = artifact_output / "history-wandb.jsonl"
    history.write_text('{"train/step": 0}\n')
    paths = list(artifact_paths(artifact_output, {"files": {history.name: manifest_entry(history)}}))
    assert any("history-wandb.jsonl" in str(path) for path in paths)


def test_artifact_refuses_a_same_size_history_change_after_manifest_creation(artifact_output):
    history = artifact_output / "history-wandb.jsonl"
    history.write_text('{"train/step": 0}\n')
    manifest = {"files": {history.name: manifest_entry(history)}}
    history.write_text('{"train/step": 1}\n')
    with pytest.raises(ValueError):
        list(artifact_paths(artifact_output, manifest))


@pytest.mark.parametrize("kind", ["checkpoint", "parent_escape", "absolute", "outside_symlink"])
def test_artifact_never_exports_weights_or_paths_outside_the_analysis_record(
    artifact_output, kind,
):
    outside = artifact_output.parent / "outside.jsonl"
    outside.write_text("outside record\n")
    if kind == "checkpoint":
        target = artifact_output / "model.pt"
        target.write_bytes(b"not-model-data-for-this-test")
        name = target.name
    elif kind == "parent_escape":
        target, name = outside, "../outside.jsonl"
    elif kind == "absolute":
        target, name = outside, str(outside.resolve())
    else:
        target = artifact_output / "external-history.jsonl"
        target.symlink_to(outside)
        name = target.name
    manifest = {"files": {name: manifest_entry(target)}}
    try:
        paths = list(artifact_paths(artifact_output, manifest))
    except (ValueError, OSError):
        return
    assert all(name not in str(path) for path in paths)
    assert all("outside.jsonl" not in str(path) for path in paths)


@pytest.fixture
def isolated_publication(monkeypatch, artifact_output):
    manifest = {"files": {}, "source_run_urls": ["parent-source", "resumed-source"]}
    calls = {"verified": 0, "paths_checked": 0, "initialized": 0}

    def verified(output, supplied):
        assert output == artifact_output.resolve()
        assert supplied is manifest
        calls["verified"] += 1
        return manifest

    def paths_checked(output, supplied):
        assert output == artifact_output.resolve()
        assert supplied is manifest
        calls["paths_checked"] += 1
        return []

    def unexpected_init(**_options):
        calls["initialized"] += 1
        raise AssertionError("existing publication must not initialize another SDK run")

    sdk = SimpleNamespace(init=unexpected_init, Settings=lambda **options: options)
    monkeypatch.setitem(sys.modules, "wandb", sdk)
    monkeypatch.setattr(consolidation, "_verify_existing", verified)
    monkeypatch.setattr(consolidation, "artifact_paths", paths_checked)
    return artifact_output, manifest, calls, sdk


def publication_record(output, **changes):
    value = {
        "id": "reserved-analysis-id", "url": "https://example.invalid/analysis",
        "state": "finished", "manifest_sha256": consolidation.sha256(output / "manifest.json"),
    }
    value.update(changes)
    path = output / "wandb-run.json"
    path.write_text(json.dumps(value) + "\n")
    return value, path.read_bytes()


def test_finished_publication_with_the_same_manifest_is_reused_without_sdk_init(isolated_publication):
    output, manifest, calls, _sdk = isolated_publication
    expected, before = publication_record(output)
    assert consolidation.publish(output, manifest) == expected
    assert calls == {"verified": 1, "paths_checked": 1, "initialized": 0}
    assert (output / "wandb-run.json").read_bytes() == before


def test_unfinished_publication_refuses_automatic_duplicate_import(isolated_publication):
    output, manifest, calls, _sdk = isolated_publication
    _record, before = publication_record(output, state="publishing")
    with pytest.raises(RuntimeError, match="unfinished"):
        consolidation.publish(output, manifest)
    assert calls["initialized"] == 0
    assert (output / "wandb-run.json").read_bytes() == before


def test_finished_publication_cannot_be_reused_after_its_manifest_changes(isolated_publication):
    output, manifest, calls, _sdk = isolated_publication
    _record, before = publication_record(output, manifest_sha256="older-manifest-digest")
    with pytest.raises(ValueError, match="manifest"):
        consolidation.publish(output, manifest)
    assert calls["initialized"] == 0
    assert (output / "wandb-run.json").read_bytes() == before


def test_sdk_initialization_failure_keeps_a_reserved_identity_and_blocks_a_second_init(isolated_publication):
    output, manifest, calls, sdk = isolated_publication
    (output / "config.json").write_text("{}\n")

    def failed_init(**options):
        calls["initialized"] += 1
        reserved = json.loads((output / "wandb-run.json").read_text())
        assert reserved["id"] == options["id"]
        assert reserved["state"] == "initializing"
        assert options["resume"] == "never"
        raise RuntimeError("simulated SDK initialization failure")

    sdk.init = failed_init
    with pytest.raises(RuntimeError, match="simulated SDK initialization failure"):
        consolidation.publish(output, manifest)
    before = (output / "wandb-run.json").read_bytes()
    with pytest.raises(RuntimeError, match="unfinished"):
        consolidation.publish(output, manifest)
    assert calls["initialized"] == 1
    assert (output / "wandb-run.json").read_bytes() == before
