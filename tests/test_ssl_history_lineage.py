"""Checkpoint-lineage merge correctness without file, GPU, or W&B access."""

import copy
import math

import pytest

from scripts.ssl_history_lineage import build_dense_history, merge_history


def row(step, **values):
    return {"train/step": step, **values}


def test_boundary_replaces_parent_tail_and_archives_it_in_order():
    parent = [row(30, loss="abandoned30"), row(0), row(20, loss="abandoned20"), row(10)]
    resumed = [row(40, loss="new40"), row(20, loss="new20"), row(30, loss="new30")]
    canonical, abandoned = merge_history(parent, resumed, boundary=20)
    assert [r["train/step"] for r in canonical] == [0, 10, 20, 30, 40]
    assert canonical[2]["loss"] == "new20"
    assert [r["loss"] for r in abandoned] == ["abandoned20", "abandoned30"]


def test_rows_are_shallow_copies_and_source_mappings_are_unchanged():
    parent = [row(0, nested={"value": 4}), row(10, loss=5)]
    resumed = [row(10, nested={"value": 7})]
    before = copy.deepcopy((parent, resumed))
    canonical, abandoned = merge_history(parent, resumed, boundary=10)
    assert (parent, resumed) == before
    assert canonical[0] is not parent[0]
    assert canonical[1] is not resumed[0]
    assert abandoned[0] is not parent[1]
    assert canonical[0]["nested"] is parent[0]["nested"]


def test_system_rows_are_ignored_and_sparse_prefix_is_not_interpolated():
    parent = [{"_step": 0, "system/gpu": 99}, row(0), row(7), {}]
    resumed = [row(20), {"_step": 3}, row(10)]
    canonical, abandoned = merge_history(parent, resumed, boundary=10)
    assert [r["train/step"] for r in canonical] == [0, 7, 10, 20]
    assert abandoned == []


def test_integer_float_steps_are_accepted_without_rewriting_source_values():
    parent = [row(0.0)]
    resumed = [row(10.0)]
    canonical, _ = merge_history(parent, resumed, boundary=10)
    assert isinstance(canonical[1]["train/step"], float)


@pytest.mark.parametrize("source", ["parent", "resumed"])
def test_duplicate_steps_within_either_source_are_rejected(source):
    parent, resumed = [row(0)], [row(10)]
    (parent if source == "parent" else resumed).append(row(0.0 if source == "parent" else 10.0))
    with pytest.raises(ValueError, match="duplicate training step"):
        merge_history(parent, resumed, boundary=10)


@pytest.mark.parametrize("value", [True, False, -1, 1.5, float("nan"), float("inf"), -float("inf"), "10", None])
@pytest.mark.parametrize("source", ["parent", "resumed"])
def test_invalid_training_steps_are_rejected(value, source):
    parent, resumed = [row(0)], [row(10)]
    (parent if source == "parent" else resumed).append(row(value))
    with pytest.raises(ValueError, match="finite nonnegative integer"):
        merge_history(parent, resumed, boundary=10)


@pytest.mark.parametrize("boundary", [0, -1, True, 2.5, float("inf")])
def test_invalid_checkpoint_boundaries_are_rejected(boundary):
    with pytest.raises(ValueError, match="boundary"):
        merge_history([row(0)], [row(10)], boundary=boundary)


def test_resumed_history_cannot_contain_rows_before_the_boundary():
    with pytest.raises(ValueError, match="before boundary"):
        merge_history([row(0)], [row(9), row(10)], boundary=10)


def test_resumed_history_must_start_exactly_at_the_boundary():
    with pytest.raises(ValueError, match="first resumed training step"):
        merge_history([row(0)], [row(11)], boundary=10)


@pytest.mark.parametrize("parent", [[], [row(10)], [{"_step": 0}]])
def test_missing_original_prefix_is_rejected(parent):
    with pytest.raises(ValueError, match="no training rows before boundary"):
        merge_history(parent, [row(10)], boundary=10)


def test_missing_resumed_training_rows_are_rejected():
    with pytest.raises(ValueError, match="resumed history has no training rows"):
        merge_history([row(0)], [{"system/gpu": 99}], boundary=10)


def test_custom_step_key_and_generator_inputs():
    canonical, abandoned = merge_history(
        (r for r in [{"iteration": 0}, {"iteration": 10}]),
        (r for r in [{"iteration": 10}, {"iteration": 12}]),
        boundary=10, step_key="iteration",
    )
    assert [r["iteration"] for r in canonical] == [0, 10, 12]
    assert abandoned == [{"iteration": 10}]


def test_native_history_strips_wandb_prefix_and_labels_both_sources():
    parent = [
        {"_step": 0, "system/gpu": 99},
        {"train/step": 0.0, "train/loss": 4.5, "_timestamp": 111, "other": 5},
        {"train/step": 10, "train/loss": 3.2},
    ]
    resumed = [{"step": 10, "loss": 2.5}, {"step": 11, "loss": 2.4}]
    before = copy.deepcopy((parent, resumed))
    result = build_dense_history(parent, resumed, boundary=10)
    assert result == [
        {"step": 0, "loss": 4.5, "_lineage": {"source_run_id": "tc8wv3w4", "source_kind": "wandb_history"}},
        {"step": 10, "loss": 2.5, "_lineage": {"source_run_id": "gdve4mk6", "source_kind": "local_metrics_jsonl"}},
        {"step": 11, "loss": 2.4, "_lineage": {"source_run_id": "gdve4mk6", "source_kind": "local_metrics_jsonl"}},
    ]
    assert (parent, resumed) == before


def test_native_history_preserves_amp_infinity_and_boolean_update_flags():
    result = build_dense_history(
        [row(0, **{"train/grad_norm": float("inf"), "train/optimizer_step": False})],
        [{"step": 10, "grad_norm": float("inf"), "optimizer_step": False},
         {"step": 11, "grad_norm": 3.0, "optimizer_step": True}],
        boundary=10, original_run_id="parent", resumed_run_id="continuation",
    )
    assert math.isinf(result[0]["grad_norm"])
    assert math.isinf(result[1]["grad_norm"])
    assert result[0]["optimizer_step"] is False
    assert result[1]["optimizer_step"] is False
    assert result[2]["optimizer_step"] is True
    assert result[0]["_lineage"]["source_run_id"] == "parent"
    assert result[1]["_lineage"]["source_run_id"] == "continuation"


def test_native_history_requires_dense_resumed_rows():
    with pytest.raises(ValueError, match="expected step 11, found 12"):
        build_dense_history([row(0)], [{"step": 10}, {"step": 12}], boundary=10)


def test_native_history_does_not_invent_missing_original_batches():
    result = build_dense_history([row(0), row(5)], [{"step": 10}, {"step": 11}], boundary=10)
    assert [r["step"] for r in result] == [0, 5, 10, 11]


def test_native_history_requires_a_step_on_every_local_row():
    with pytest.raises(ValueError, match="missing 'step'"):
        build_dense_history([row(0)], [{"step": 10}, {"loss": 3}], boundary=10)


def test_native_history_rejects_duplicate_local_steps():
    with pytest.raises(ValueError, match="duplicate training step 10"):
        build_dense_history([row(0)], [{"step": 10}, {"step": 10}], boundary=10)
