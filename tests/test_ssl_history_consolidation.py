"""Protect metric fidelity and historical clocks during W&B history import."""

import math

import pytest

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
