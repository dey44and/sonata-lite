"""Geometry-only diagnostics report finite spacing, coverage and crop budgets."""

import json

import numpy as np
import pytest

from scripts.inspect_outdoor_density import density_metrics, main


def points():
    # Three known voxels, with two distinct returns in the farthest voxel.
    return np.array([[14.05, .05, .05], [15.05, .05, .05],
                     [16.05, .05, .05], [16.09, .09, .09]], dtype=np.float64)


def test_counts_spacing_and_two_point_crop_radius_have_known_geometry():
    result = density_metrics(points(), grid_size=.1, point_cap=2, max_range=20)
    assert result["raw_points"] == result["raw_points_within_range"] == 4
    assert result["occupied_voxels"] == 3
    assert result["raw_to_occupied_ratio"] == pytest.approx(4/3)
    assert result["raw_nearest_neighbor_median_m"] == pytest.approx((1 + np.sqrt(3*.04**2))/2)
    assert result["raw_nearest_neighbor_p90_m"] == pytest.approx(1)
    crop = result["diagnostic_crop"]
    assert crop["points"] == 2
    close, farther = np.sqrt(3*.05**2), np.sqrt(.95**2 + 2*.05**2)
    assert crop["radius_max_m"] == pytest.approx(farther)
    assert crop["radius_p90_m"] == pytest.approx(.1*close + .9*farther)
    assert result["range_bins"][0]["raw_points"] == 0
    assert result["range_bins"][1]["raw_points"] == 4
    assert result["range_bins"][1]["occupied_voxels"] == 3
    assert result["range_bins"][1]["occupied_voxels_per_xy_m2"] == pytest.approx(3/(300*np.pi))


def test_common_xy_range_filters_points_and_cap_does_not_invent_voxels():
    xyz = np.array([[0, 0, 0], [1, 0, 0], [100, 0, 0]], dtype=float)
    result = density_metrics(xyz, max_range=10, point_cap=100)
    assert result["raw_points"] == 3
    assert result["raw_points_within_range"] == result["occupied_voxels"] == 2
    assert result["diagnostic_crop"]["points"] == 2
    assert result["raw_nearest_neighbor_median_m"] == pytest.approx(1)
    assert sum(row["raw_points"] for row in result["range_bins"]) == 2


@pytest.mark.parametrize("xyz,occupied,spacing", [
    ([[0, 0, 0], [0, 0, 0]], 1, 0),
    ([[-.05, 0, 0], [.05, 0, 0]], 2, .1),
])
def test_two_returns_produce_finite_serializable_metrics(xyz, occupied, spacing):
    result = density_metrics(xyz, point_cap=1)
    assert result["occupied_voxels"] == occupied
    assert result["raw_nearest_neighbor_median_m"] == pytest.approx(spacing)
    assert result["diagnostic_crop"]["points"] == 1
    json.dumps(result, allow_nan=False)


def test_sampling_is_repeatable_preserves_input_and_does_not_consume_global_rng():
    xyz = points()
    before = xyz.copy()
    rng_state = np.random.get_state()
    first = density_metrics(xyz, query_points=2)
    second = density_metrics(xyz, query_points=2)
    assert first == second
    np.testing.assert_array_equal(xyz, before)
    after_state = np.random.get_state()
    assert after_state[0] == rng_state[0] and after_state[2:] == rng_state[2:]
    np.testing.assert_array_equal(after_state[1], rng_state[1])
    json.dumps(first, allow_nan=False)


def test_sub_ten_meter_range_has_one_finite_annulus():
    result = density_metrics([[0, 0, 0], [.1, 0, 0]], max_range=.5)
    assert len(result["range_bins"]) == 1
    assert result["range_bins"][0]["range_m"] == [0, .5]
    assert result["range_bins"][0]["occupied_voxels_per_xy_m2"] > 0
    json.dumps(result, allow_nan=False)


def test_outer_boundary_and_voxel_centers_outside_circle_remain_in_final_bin():
    result = density_metrics([[0, 0, 0], [.99, .01, 0], [1, 0, 0]], max_range=1)
    assert result["raw_points_within_range"] == result["occupied_voxels"] == 3
    assert sum(row["raw_points"] for row in result["range_bins"]) == 3
    assert sum(row["occupied_voxels"] for row in result["range_bins"]) == 3
    assert result["range_bins"][-1]["raw_points"] == 3
    # The outer point's voxel center is(1.05,.05,.05), outside theXYcircle.
    assert result["range_bins"][-1]["occupied_voxels"] == 3


@pytest.mark.parametrize("xyz", [
    [], [1, 2, 3], [[1, 2]], [[float("nan"), 0, 0], [1, 0, 0]],
    [[0, 0, float("inf")], [1, 0, 0]], [[0, 0, 0]],
    [[100, 0, 0], [101, 0, 0]], [[0, 0, 0], [100, 0, 0]],
])
def test_invalid_or_insufficient_in_range_points_fail_clearly(xyz):
    with pytest.raises(ValueError):
        density_metrics(xyz, max_range=10)


@pytest.mark.parametrize("options", [
    {"grid_size": 0}, {"grid_size": -1}, {"grid_size": float("nan")},
    {"grid_size": float("inf")}, {"grid_size": True},
    {"max_range": 0}, {"max_range": float("nan")}, {"max_range": float("inf")},
    {"point_cap": 0}, {"point_cap": -1}, {"point_cap": 1.5}, {"point_cap": True},
    {"query_points": 0}, {"query_points": -1}, {"query_points": 1.5}, {"query_points": True},
])
def test_invalid_density_parameters_are_rejected(options):
    with pytest.raises(ValueError):
        density_metrics(points(), **options)


def test_unsafe_voxel_index_range_is_rejected_without_overflow():
    with pytest.raises(ValueError, match="signed int64"):
        density_metrics([[0, 0, 0], [1, 0, 0]], grid_size=1e-300)


@pytest.mark.parametrize("arguments", [
    ["--grid-size", "nan"], ["--max-range", "inf"],
    ["--samples", "0"], ["--point-cap", "0"],
    ["--seed", "-1"], ["--nuscenes-sweeps", "0"], ["--av2-sweeps", "0"],
])
def test_cli_rejects_bad_options_before_opening_datasets(tmp_path, arguments):
    with pytest.raises(SystemExit) as result:
        main(["--report", str(tmp_path / "unused.json"), *arguments])
    assert result.value.code == 2
    assert not (tmp_path / "unused.json").exists()
