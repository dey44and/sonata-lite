"""Compare paired crop policies using pooled counts and fixed ego bands."""

from copy import deepcopy
import json
from pathlib import Path

import pytest

from experiments.nuscenes_av2_mixture.global_crop_fraction_sweep.compare import (
    compare_reports,
    rebin_statistics,
    validate_reports,
)


def test_optional_temporal_metadata_does_not_become_a_spatial_record(baseline):
    reports = {}
    for label in LABELS:
        report = deepcopy(baseline)
        low = float(label.split("-")[0])
        for source in report["training_dataset_config"]["sources"]:
            source["dataset"]["augmentation"]["global_view_scale"] = [low, 1.]
        for plan in report["plans"].values():
            plan["global_view_scale"] = [low, 1.]
        reports[label] = report
    original = compare_reports(reports)
    for report in reports.values():
        for source in report["sources"].values():
            source["temporal"] = {"observed_frames": 2100, "actual_sweeps_histogram": {"1": 2100}}
    assert compare_reports(reports) == original


FINE_EDGES = [0, 5, 10, 20, 40, 60, 80, 120, 200, None]
LABELS = ("0.4-1.0", "0.6-1.0", "0.8-1.0")


def statistics(counts, *, weight=4):
    total = sum(counts)
    return {
        "observed_views": 2,
        "sampling_weight_sum": weight,
        "estimated_population_points": total,
        "mean_points_per_view": total / weight,
        "distance_bins": [
            {
                "lower_m": low,
                "upper_m": high,
                "estimated_population_points": count,
                # Deliberately unreliable cached ratios: pooled counts govern
                # coarse bands, rather than averaging fine-band percentages.
                "point_share": .99,
                "mean_points_per_view": count / weight,
            }
            for low, high, count in zip(FINE_EDGES[:-1], FINE_EDGES[1:], counts)
        ],
    }


def test_rebin_joins_exact_20_40_60_edges_and_keeps_an_open_tail():
    original = statistics([1, 9, 90, 20, 30, 4, 5, 6, 7])
    untouched = deepcopy(original)
    result = rebin_statistics(original)
    bands = result["distance_bins"]
    assert [(b["lower_m"], b["upper_m"]) for b in bands] == [
        (0, 20), (20, 40), (40, 60), (60, None),
    ]
    assert [b["estimated_population_points"] for b in bands] == [100, 20, 30, 22]
    assert [b["point_share"] for b in bands] == pytest.approx(
        [100 / 172, 20 / 172, 30 / 172, 22 / 172]
    )
    assert sum(b["point_share"] for b in bands) == pytest.approx(1)
    assert original == untouched


def test_mean_counts_divide_by_weighted_view_population():
    result = rebin_statistics(statistics([1, 9, 90, 20, 30, 4, 5, 6, 7], weight=8))
    assert result["mean_points_per_view"] == pytest.approx(172 / 8)
    assert [b["mean_points_per_view"] for b in result["distance_bins"]] == pytest.approx(
        [100 / 8, 20 / 8, 30 / 8, 22 / 8]
    )


def test_union_retention_pools_available_counts_instead_of_fine_ratios():
    shared = statistics([1, 9, 90, 20, 30, 4, 5, 6, 7], weight=7)
    selected = statistics([1, 0, 9, 4, 3, 0, 1, 0, 2], weight=7)
    result = rebin_statistics(selected, shared)
    assert result["shared_point_retention_fraction"] == pytest.approx(20 / 172)
    assert [b["shared_points_retained_fraction"] for b in result["distance_bins"]] == pytest.approx(
        [10 / 100, 4 / 20, 3 / 30, 3 / 22]
    )
    # Equal averaging of 100%, 0% and 10% would incorrectly give 36.67%.
    assert result["distance_bins"][0]["shared_points_retained_fraction"] == pytest.approx(.1)


def test_empty_available_bands_have_no_retention_estimate():
    shared = statistics([0, 0, 0, 10, 0, 0, 0, 0, 0])
    selected = statistics([0, 0, 0, 5, 0, 0, 0, 0, 0])
    result = rebin_statistics(selected, shared)
    assert [b["shared_points_retained_fraction"] for b in result["distance_bins"]] == [
        None, .5, None, None,
    ]
    assert result["distance_bins"][0]["point_share"] == 0


def test_retention_rejects_view_multiplicity_as_a_unique_frame_union():
    shared = statistics([1] * 9, weight=7)
    pooled_two_views = statistics([1] * 9, weight=14)
    with pytest.raises(ValueError):
        rebin_statistics(pooled_two_views, shared)


def test_retention_rejects_more_selected_than_available_in_a_band():
    shared = statistics([1] * 9)
    selected = statistics([0, 0, 4, 0, 0, 0, 0, 0, 0])
    with pytest.raises(ValueError):
        rebin_statistics(selected, shared)


@pytest.mark.parametrize("weight", [0, -1, float("nan"), float("inf")])
def test_rebin_rejects_invalid_weighted_denominators(weight):
    with pytest.raises(ValueError):
        rebin_statistics(statistics([1] * 9, weight=1) | {"sampling_weight_sum": weight})


def test_rebin_rejects_a_fine_band_that_straddles_a_requested_boundary():
    value = statistics([1] * 9)
    value["distance_bins"][2]["upper_m"] = 25
    value["distance_bins"][3]["lower_m"] = 25
    with pytest.raises(ValueError):
        rebin_statistics(value)


def test_rebin_rejects_gaps_and_unaccounted_counts():
    value = statistics([1] * 9)
    value["distance_bins"][1]["lower_m"] = 6
    with pytest.raises(ValueError):
        rebin_statistics(value)
    value = statistics([1] * 9)
    value["estimated_population_points"] += 1
    with pytest.raises(ValueError):
        rebin_statistics(value)


@pytest.fixture(scope="module")
def baseline():
    path = Path(__file__).resolve().parents[1] / "reports/sampling_coverage/nuscenes-av2-view-spatial-coverage.json"
    return json.loads(path.read_text())


@pytest.fixture
def reports(baseline):
    variants = {}
    for label, lower in zip(LABELS, (.4, .6, .8)):
        report = deepcopy(baseline)
        for plan in report["plans"].values():
            plan["global_view_scale"] = [lower, 1.]
        for source in report["training_dataset_config"]["sources"]:
            if lower != .4:
                source["dataset"]["augmentation"]["global_view_scale"] = [lower, 1.]
        variants[label] = report
    return variants


def test_validation_accepts_default_baseline_scale_and_sorts_variants(reports):
    original = deepcopy(reports)
    result = validate_reports(dict(reversed(list(reports.items()))))
    assert list(result) == list(LABELS)
    assert reports == original


def test_validation_requires_all_three_settings(reports):
    reports.pop("0.8-1.0")
    with pytest.raises(ValueError):
        validate_reports(reports)


@pytest.mark.parametrize("field,value", [
    ("complete", False), ("status", "failed"), ("failed_frames", 1),
    ("successful_frames", 4199), ("requested_frames", 0),
])
def test_partial_or_failed_results_cannot_enter_the_comparison(reports, field, value):
    reports["0.6-1.0"][field] = value
    with pytest.raises(ValueError):
        validate_reports(reports)


@pytest.mark.parametrize("field", ["training_step", "training_total_steps", "cohort_seed", "frames_per_scene"])
def test_validation_preserves_the_training_draw_and_sampling_policy(reports, field):
    reports["0.8-1.0"][field] += 1
    with pytest.raises(ValueError):
        validate_reports(reports)


def test_validation_rejects_different_selected_frame_identities(reports):
    reports["0.6-1.0"]["plans"]["nuscenes"]["cohort"][0]["tokens"][0] = "another-frame"
    with pytest.raises(ValueError):
        validate_reports(reports)


def test_validation_rejects_different_scene_weights(reports):
    reports["0.6-1.0"]["plans"]["av2"]["cohort"][0]["sampling_weight"] += .1
    with pytest.raises(ValueError):
        validate_reports(reports)


@pytest.mark.parametrize("key,value", [
    ("local_view_scale", [.2, .4]), ("grid_size", .2), ("max_size", 32768),
    ("rgb_drop_probability", 0.), ("yaw_probability", .1),
])
def test_validation_allows_no_other_augmentation_changes(reports, key, value):
    reports["0.6-1.0"]["training_dataset_config"]["sources"][0]["dataset"]["augmentation"][key] = value
    with pytest.raises(ValueError):
        validate_reports(reports)


def test_validation_rejects_a_different_reader_projection_config(reports):
    reports["0.6-1.0"]["training_dataset_config"]["sources"][0]["dataset"]["reader"]["rgb"]["max_time_delta_us"] = 25000
    with pytest.raises(ValueError):
        validate_reports(reports)


def test_validation_rejects_reordered_sources_because_seed_namespace_changes(reports):
    reports["0.6-1.0"]["training_dataset_config"]["sources"].reverse()
    with pytest.raises(ValueError):
        validate_reports(reports)


def test_variant_label_must_match_effective_scale_in_every_source(reports):
    reports["0.6-1.0"]["plans"]["av2"]["global_view_scale"] = [.8, 1.]
    with pytest.raises(ValueError):
        validate_reports(reports)
    reports["0.6-1.0"]["plans"]["av2"]["global_view_scale"] = [.6, 1.]
    reports["0.6-1.0"]["training_dataset_config"]["sources"][1]["dataset"]["augmentation"]["global_view_scale"] = [.8, 1.]
    with pytest.raises(ValueError):
        validate_reports(reports)


def test_validation_rejects_changed_pre_crop_geometry(reports):
    changed = reports["0.8-1.0"]["sources"]["nuscenes"]["baselines"]["shared"]
    changed["estimated_population_points"] *= 1.01
    with pytest.raises(ValueError):
        validate_reports(reports)


def test_validation_tolerates_parallel_reduction_roundoff(reports):
    changed = reports["0.8-1.0"]["sources"]["nuscenes"]["baselines"]["shared"]
    for key in ("estimated_population_points", "mean_points_per_view"):
        changed[key] *= 1 + 1e-12
    for band in changed["distance_bins"]:
        for key in ("estimated_population_points", "mean_points_per_view"):
            band[key] *= 1 + 1e-12
    validate_reports(reports)
