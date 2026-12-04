"""Spatial coverage uses original ego geometry and the real training draws."""

from copy import deepcopy
import random

import numpy as np
import pytest

from augmentation import MaskSchedule, NuScenesSSLViews, build_input_features
from trainer.mixed_data import MixedSSLDataset, OutdoorSSLDataset

from scripts.inspect_view_spatial_coverage import (
    SpatialAccumulator,
    generate_training_views,
    spatial_statistics,
    unique_union_statistics,
)


def assert_nested_equal(left, right):
    if isinstance(right, dict):
        assert left.keys() == right.keys()
        for key in right:
            assert_nested_equal(left[key], right[key])
    elif isinstance(right, (list, tuple)):
        assert len(left) == len(right)
        for actual, expected in zip(left, right):
            assert_nested_equal(actual, expected)
    elif isinstance(right, np.ndarray):
        np.testing.assert_array_equal(left, right)
    else:
        assert left == right


class EgoReader:
    split = "train"
    coordinate_frame = "ego"
    sweeps = 1
    feature_dim = 7
    sample_tokens = ("frame0", "frame1")

    def read(self, token):
        rows = np.arange(512)
        coord = np.column_stack(((rows - 256) * .15,
                                 (rows % 17 - 8) * .2,
                                 (rows % 7) * .17)).astype(np.float32)
        point = {
            "coord": coord,
            "origin_coord": coord.copy(),
            "strength": np.full((len(coord), 1), .3, dtype=np.float32),
            "color": np.tile([60., 120., 180.], (len(coord), 1)).astype(np.float32),
            "color_valid": np.ones(len(coord), dtype=bool),
            "point_id": rows.astype(np.int64),
            "frame_id": np.zeros(len(coord), dtype=np.int64),
        }
        point["feat"] = build_input_features(coord, point["strength"], point["color"])
        return {"point": point, "meta": {"sample_token": token,
                "coordinate_frame": "ego", "sweeps_used": 1}}


def outdoor(seed=42):
    return OutdoorSSLDataset(
        EgoReader(), seed=seed, split="train",
        augmentation=NuScenesSSLViews(
            grid_size=.1, max_size=32, mask_schedule=MaskSchedule(1000),
            mask_jitter=.05, mask_jitter_clip=.1,
            jitter_sigma=.025, jitter_clip=.1,
            yaw_probability=.8, roll_probability=.8, pitch_probability=.8,
            rgb_drop_probability=.2, rgb_point_drop_probability=.5,
            rgb_point_drop_ratio=.1, local_frame_policy="reference",
        ),
    )


def measured_point(ids, xyz):
    xyz = np.asarray(xyz, dtype=np.float32)
    return {"point_id": np.asarray(ids, dtype=np.int64),
            "origin_coord": xyz, "coord": xyz.copy()}


def test_ego_range_bands_use_xy_and_assign_exact_edges_to_upper_band():
    distance = np.array([0, 5, 10, 20, 40, 60, 80, 120, 200], dtype=float)
    xyz = np.column_stack((distance, np.zeros(9), np.full(9, 100000.)))
    stats = spatial_statistics(xyz)
    assert stats["points_by_range"] == [1] * 9
    assert stats["point_count"] == 9
    assert stats["ego_range_sum_m"] == pytest.approx(distance.sum())
    assert stats["ego_range_p50_m"] == 40


def test_true_center_crop_radius_is_separate_from_distance_to_ego():
    xyz = np.array([[7, 0, 100], [10, 4, -100], [13, 0, 500], [10, -4, -1.]])
    stats = spatial_statistics(xyz, center=np.array([10., 0, 23]))
    assert stats["center_coord"] == [10, 0, 23]
    assert stats["center_ego_range_m"] == 10
    assert stats["crop_radius_xy_p90_m"] == 4
    assert stats["crop_radius_xy_max_m"] == 4
    assert stats["bbox_xy_span_m"] == [6, 8]
    assert stats["bbox_xy_diagonal_m"] == 10


@pytest.mark.parametrize("xyz", [
    np.empty((0, 3)), np.zeros((2, 2)),
    np.array([[0, np.nan, 0]]), np.array([[np.inf, 0, 0]]),
])
def test_spatial_statistics_rejects_empty_or_invalid_geometry(xyz):
    with pytest.raises(ValueError):
        spatial_statistics(xyz)


@pytest.mark.parametrize("center", [[0, 0], [np.nan, 0, 0]])
def test_crop_center_must_be_finite_three_dimensional(center):
    with pytest.raises(ValueError):
        spatial_statistics(np.ones((2, 3)), center=center)


def test_union_deduplicates_views_with_noncontiguous_unsorted_source_ids():
    shared = measured_point([50, 3, 99], [[1, 0, 0], [10, 0, 0], [25, 0, 0]])
    views = [measured_point([3, 50], [[10, 0, 0], [1, 0, 0]]),
             measured_point([99, 3], [[25, 0, 0], [10, 0, 0]])]
    union = unique_union_statistics(shared, views)
    assert union["spatial"]["point_count"] == 3
    assert union["shared_point_count"] == 3
    assert union["retention_fraction"] == 1
    assert union["spatial"]["points_by_range"] == union["shared_points_by_range"]


def test_union_measures_original_coordinates_despite_augmentation_coordinates():
    shared = measured_point([50, 3, 99], [[1, 0, 0], [10, 0, 0], [25, 0, 0]])
    view = measured_point([3], [[10, 0, 0]])
    expected = unique_union_statistics(shared, [view])
    view["coord"] *= -100
    view["coord"] += 10000
    actual = unique_union_statistics(shared, [view])
    assert_nested_equal(actual, expected)
    assert actual["retention_fraction"] == pytest.approx(1/3)
    assert actual["spatial"]["ego_range_p50_m"] == 10


def test_union_rejects_an_id_outside_the_actual_shared_input():
    shared = measured_point([50, 3], [[1, 0, 0], [10, 0, 0]])
    with pytest.raises((ValueError, AssertionError)):
        unique_union_statistics(shared, [measured_point([99], [[25, 0, 0]])])


def test_union_rejects_origin_coordinates_that_disagree_for_an_existing_id():
    shared = measured_point([50, 3], [[1, 0, 0], [10, 0, 0]])
    with pytest.raises((ValueError, AssertionError)):
        unique_union_statistics(shared, [measured_point([3], [[11, 0, 0]])])


def test_scene_weights_and_point_weights_have_distinct_denominators():
    acc = SpatialAccumulator()
    acc.add(spatial_statistics(np.array([[1., 0, 0]]), center=[1, 0, 0]), weight=9)
    acc.add(spatial_statistics(np.tile([20., 0, 0], (10, 1)), center=[20, 0, 0]), weight=1)
    result = acc.result()
    assert result["mean_points_per_view"] == pytest.approx(19/10)
    assert result["point_weighted_mean_ego_distance_m"] == pytest.approx(209/19)
    assert result["point_fraction_within_5m"] == pytest.approx(9/19)
    assert result["point_fraction_within_10m"] == pytest.approx(9/19)
    assert result["point_fraction_within_20m"] == pytest.approx(9/19)
    assert result["mean_crop_center_ego_range_m"] == pytest.approx(2.9)
    assert result["mean_view_ego_range_quantiles_m"]["50"] == pytest.approx(2.9)
    assert result["distance_bins"][1]["point_share"] == 0
    assert sum(row["point_share"] for row in result["distance_bins"]) == pytest.approx(1)


@pytest.mark.parametrize("weight", [0, -1, np.inf, np.nan])
def test_nonpositive_or_nonfinite_scene_weights_are_rejected(weight):
    with pytest.raises(ValueError):
        SpatialAccumulator().add(spatial_statistics(np.zeros((1, 3))), weight)


def test_instrumented_views_match_outdoor_training_seed_and_restore_rng():
    source = outdoor()
    expected = source.get_sample(1, 200, seed_index=31)
    numpy_state, python_state = np.random.get_state(), random.getstate()
    assert "get_view" not in source.augmentation.generator.__dict__
    item, actual, centers = generate_training_views(source, 1, step=200, seed_index=31)
    for kind in ("global_views", "masked_global_views", "local_views"):
        assert_nested_equal(actual[kind], expected[kind])
    assert item["meta"]["sample_token"] == "frame1"
    assert len(centers) == 6
    assert all(len(center["center_coord"]) == 3 for center in centers)
    assert all(center["requested_points"] > 0 for center in centers)
    assert "get_view" not in source.augmentation.generator.__dict__
    assert_nested_equal(np.random.get_state(), numpy_state)
    assert random.getstate() == python_state


def test_instrumentation_keeps_mixed_source_global_seed_namespace():
    mixture = MixedSSLDataset([
        {"name": "nuscenes", "dataset": outdoor()},
        {"name": "av2", "dataset": outdoor()},
    ])
    index, step = 3, 200
    expected = mixture[(index, step)]
    _, actual, _ = generate_training_views(mixture.datasets[1], 1, step=step, seed_index=index)
    for kind in ("global_views", "masked_global_views", "local_views"):
        assert_nested_equal(actual[kind], expected[kind])


def test_rng_and_crop_method_are_restored_even_when_augmentation_fails(monkeypatch):
    source = outdoor()
    numpy_state, python_state = np.random.get_state(), random.getstate()
    def fail(_view):
        np.random.random()
        random.random()
        raise RuntimeError("failed geometry")
    monkeypatch.setattr(source.augmentation.generator, "global_transform", fail)
    with pytest.raises(RuntimeError, match="failed geometry"):
        generate_training_views(source, 1, step=200, seed_index=31)
    assert "get_view" not in source.augmentation.generator.__dict__
    assert_nested_equal(np.random.get_state(), numpy_state)
    assert random.getstate() == python_state
