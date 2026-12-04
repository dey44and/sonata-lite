"""Temporal identifiers survive cropping, voxel collisions and input masking."""

import copy
import random

import numpy as np
import pytest

from augmentation import MultiViewGenerator, NuScenesSSLViews


def item():
    n = 96
    index = np.arange(n)
    coord = np.column_stack((index * .13, (index % 7) * .17,
                             (index % 3) * .19)).astype(np.float32)
    return {"point": {"coord": coord, "origin_coord": coord.copy(),
                      "strength": np.full((n, 1), .5, dtype=np.float32),
                      "point_id": index, "frame_id": index % 3,
                      "color": np.column_stack((index, index + 10, index + 20)).astype(np.float32),
                      "color_valid": np.ones(n, dtype=bool)},
            "meta": {"sample_token": "temporal-test"}}


def pipeline(**changes):
    options = dict(grid_size=.1, max_size=16, global_view_scale=(1, 1),
                   local_view_scale=(.4, .4), global_transform=(), local_transform=())
    options.update(changes)
    return NuScenesSSLViews(**options)


@pytest.mark.parametrize("value", [0, -1, 3.5, True, "16"])
def test_point_cap_rejects_nonpositive_or_noninteger_values(value):
    with pytest.raises(ValueError, match="max_size"):
        pipeline(max_size=value)


def test_reference_locals_and_all_globals_retain_row_alignment_and_point_cap():
    raw = item()
    views = pipeline(local_frame_policy="reference", mask_jitter=.05,
                     mask_jitter_clip=.1, mask_ratio=.7)(raw)
    for group in ("global_views", "masked_global_views", "local_views"):
        for view in views[group]:
            ids = view["point_id"]
            assert len(ids) <= 16
            np.testing.assert_array_equal(view["frame_id"], raw["point"]["frame_id"][ids])
            np.testing.assert_array_equal(view["origin_coord"], raw["point"]["origin_coord"][ids])
            np.testing.assert_allclose(view["feat"][:, 4:], raw["point"]["color"][ids] / 255)
            assert len(np.unique(view["grid_coord"], axis=0)) == len(ids)
    assert any(len(np.unique(view["frame_id"])) > 1 for view in views["global_views"])
    assert all(np.all(view["frame_id"] == 0) for view in views["local_views"])
    assert all(len(view["coord"]) <= 6 for view in views["local_views"])


def test_random_frame_policy_selects_exactly_one_available_frame_per_local():
    views = pipeline(local_frame_policy="random")(item())
    assert all(len(np.unique(view["frame_id"])) == 1 for view in views["local_views"])


def test_default_all_frame_policy_keeps_existing_rng_and_outputs():
    source = item()
    random.seed(7); np.random.seed(11)
    expected = pipeline()(copy.deepcopy(source))
    expected_rng = np.random.get_state()
    random.seed(7); np.random.seed(11)
    actual = pipeline(local_frame_policy="all")(copy.deepcopy(source))
    actual_rng = np.random.get_state()
    for group in ("global_views", "masked_global_views", "local_views"):
        for left, right in zip(expected[group], actual[group]):
            assert left.keys() == right.keys()
            for key in left:
                np.testing.assert_array_equal(left[key], right[key])
    np.testing.assert_array_equal(expected_rng[1], actual_rng[1])
    assert expected_rng[2:] == actual_rng[2:]


def test_single_frame_selection_requires_frame_ids_and_nonempty_reference():
    source = item()["point"]
    generator = MultiViewGenerator(local_frame_policy="reference")
    source.pop("frame_id")
    with pytest.raises(ValueError, match="frame_id"):
        generator.get_view(source, source["coord"][0], (.1, .4), frame_policy="reference")
    source["frame_id"] = np.ones(len(source["coord"]), dtype=np.int64)
    with pytest.raises(ValueError, match="reference frame"):
        generator.get_view(source, source["coord"][0], (.1, .4), frame_policy="reference")


def test_reference_presampling_preserves_current_rows_in_colliding_temporal_voxels():
    source = item()
    point = source["point"]
    # Every current point shares its voxel with two historical returns.
    point["coord"] = np.repeat(point["coord"][::3], 3, axis=0)
    point["origin_coord"] = point["coord"].copy()
    for seed in range(5):
        np.random.seed(seed)
        views = pipeline(local_frame_policy="reference")(source, return_shared=True)
        assert np.all(views["shared_input"]["frame_id"] == 0)
        assert all(np.all(view["frame_id"] == 0) for view in views["local_views"])
