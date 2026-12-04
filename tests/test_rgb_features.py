"""RGB normalization and point alignment through the SSL view pipeline."""

import copy
import random

import numpy as np
import pytest

from augmentation import GridSample, NuScenesSSLViews, build_input_features


def test_feature_builder_preserves_metric_xyz_and_already_normalized_intensity():
    coord = np.array([[120.5, -30.25, -2], [-1, 0, 3]], dtype=np.float32)
    strength = np.array([[1], [0.5]], dtype=np.float32)
    expected = np.concatenate((coord, strength), axis=1)
    actual = build_input_features(coord, strength)
    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == np.float32 and actual.flags.c_contiguous
    assert not np.shares_memory(actual, coord)
    assert not np.shares_memory(actual, strength)


def test_rgb_normalization_accepts_bilinear_values_and_preserves_black():
    coord = np.zeros((3, 3), dtype=np.float64)
    strength = np.array([[0], [0.5], [1]], dtype=np.float32)
    color = np.array([[0, 0, 0], [255, 127.5, 63.75], [1.5, 254.25, 128.5]])
    previous = color.copy()
    features = build_input_features(coord, strength, color)
    assert features.shape == (3, 7)
    assert features.dtype == np.float32 and features.flags.c_contiguous
    np.testing.assert_array_equal(features[:, 3:4], strength)
    np.testing.assert_array_equal(features[0, 4:], [0, 0, 0])
    np.testing.assert_array_equal(features[1, 4:], [1, 0.5, 0.25])
    np.testing.assert_array_equal(features[2, 4:], color[2].astype(np.float32) / 255)
    np.testing.assert_array_equal(color, previous)


@pytest.mark.parametrize("bad", [-0.01, 255.01, np.nan, np.inf])
def test_feature_builder_rejects_invalid_rgb(bad):
    color = np.zeros((2, 3), dtype=np.float32)
    color[0, 0] = bad
    with pytest.raises(ValueError, match="color"):
        build_input_features(np.zeros((2, 3)), np.zeros((2, 1)), color)


@pytest.mark.parametrize("bad", [-0.01, 1.01, np.nan, np.inf])
def test_feature_builder_rejects_unnormalized_or_nonfinite_intensity(bad):
    with pytest.raises(ValueError, match="strength"):
        build_input_features(np.zeros((1, 3)), np.array([[bad]]))


@pytest.mark.parametrize(
    "coord,strength,color",
    [
        (np.zeros((2, 2)), np.zeros((2, 1)), None),
        (np.zeros((2, 3)), np.zeros(2), None),
        (np.zeros((2, 3)), np.zeros((1, 1)), None),
        (np.zeros((2, 3)), np.zeros((2, 1)), np.zeros((1, 3))),
        (np.zeros((2, 3)), np.zeros((2, 1)), np.zeros((2, 4))),
        (np.full((2, 3), 1j), np.zeros((2, 1)), None),
        (np.full((2, 3), "x"), np.zeros((2, 1)), None),
        (np.full((2, 3), 1e100), np.zeros((2, 1)), None),
    ],
)
def test_feature_builder_rejects_misaligned_or_unrepresentable_inputs(coord, strength, color):
    with pytest.raises(ValueError):
        build_input_features(coord, strength, color)


def rgb_item(count=96):
    rng = np.random.default_rng(451)
    coord = (rng.normal(size=(count, 3)) * [3, 2, 0.5]).astype(np.float32)
    ids = np.arange(count, dtype=np.int64)
    color = np.column_stack((ids + 0.25, ids * 0.5 + 4, ids * 2 + 1)).astype(np.float32)
    valid = ids % 5 != 0
    color[~valid] = 0
    strength = (ids / count).astype(np.float32).reshape(-1, 1)
    return {
        "point": {
            "coord": coord,
            "origin_coord": coord.copy(),
            "strength": strength,
            "color": color,
            "color_valid": valid,
            "point_timestamps_us": 1_532_402_927_647_951 + ids.astype(np.float64) / 8,
            "point_id": ids,
            "feat": np.full((count, 7), -999, dtype=np.float32),
            "offset": np.array([count], dtype=np.int64),
        },
        "meta": {"sample_token": "rgb"},
    }


def assert_point_alignment(view, original):
    ids = view["point_id"]
    for field in ("origin_coord", "strength", "color", "color_valid", "point_timestamps_us"):
        np.testing.assert_array_equal(view[field], original[field][ids])
    assert view["color_valid"].dtype == np.bool_
    assert view["point_timestamps_us"].dtype == np.float64


def test_rgb_validity_and_acquisition_times_survive_crop_geometry_and_mask_resampling():
    item = rgb_item()
    untouched = copy.deepcopy(item)
    random.seed(701)
    np.random.seed(701)
    views = NuScenesSSLViews(
        grid_size=0.25, global_view_scale=(0.8, 1), local_view_scale=(0.2, 0.5),
        yaw_probability=1, roll_probability=1, pitch_probability=1,
        mask_ratio=0.7, mask_jitter=0.25, mask_jitter_clip=0.5,
    )(item, return_shared=True)
    assert_point_alignment(views["shared_input"], untouched["point"])
    for group in ("global_views", "local_views", "masked_global_views"):
        for view in views[group]:
            assert_point_alignment(view, untouched["point"])
            ids = view["point_id"]
            assert view["feat"].shape == (len(ids), 7)
            np.testing.assert_array_equal(view["feat"][:, 3:4], untouched["point"]["strength"][ids])
            np.testing.assert_array_equal(view["feat"][:, 4:], untouched["point"]["color"][ids] / 255)
            if group != "masked_global_views":
                np.testing.assert_array_equal(view["feat"][:, :3], view["coord"])
    for global_view, masked in zip(views["global_views"], views["masked_global_views"]):
        np.testing.assert_array_equal(masked["feat"], global_view["feat"][masked["jitter_source_index"]])
    for name, value in item["point"].items():
        np.testing.assert_array_equal(value, untouched["point"][name])


def test_grid_sampling_preserves_rgb_diagnostics_without_custom_index_keys():
    item = rgb_item()["point"]
    original = copy.deepcopy(item)
    sampled = GridSample(grid_size=1.0)(item)
    assert_point_alignment(sampled, original)


@pytest.mark.parametrize("name", ["color", "color_valid", "point_timestamps_us"])
def test_pipeline_rejects_misaligned_rgb_metadata_before_sampling(name):
    item = rgb_item()
    item["point"][name] = item["point"][name][:-1]
    with pytest.raises(ValueError):
        NuScenesSSLViews()(item)


def test_pipeline_rejects_invalid_optional_metadata():
    item = rgb_item()
    item["point"]["color_valid"] = item["point"]["color_valid"].astype(np.uint8)
    with pytest.raises(ValueError, match="color_valid"):
        NuScenesSSLViews()(item)
    item = rgb_item()
    item["point"]["point_timestamps_us"][0] = np.nan
    with pytest.raises(ValueError, match="point_timestamps_us"):
        NuScenesSSLViews()(item)
