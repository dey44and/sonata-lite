"""RGB dropout probabilities, immutable inputs and aligned SSL view features."""

import copy
import json
from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np
import pytest

from augmentation import NuScenesSSLViews
from builder import build_transform


def rgb_item(count=100, *, duplicated_voxels=False):
    ids = np.arange(count, dtype=np.int64)
    rng = np.random.default_rng(823)
    coord = (rng.normal(size=(count, 3)) * [12, 6, 1]).astype(np.float32)
    if duplicated_voxels:
        coord[:, 0] = (ids // 2) * 2
        coord[:, 1:] = 0
    color = np.column_stack((ids % 200 + 1, ids % 190 + 20, ids % 180 + 30)).astype(np.float32)
    valid = ids % 5 != 0
    color[~valid] = 0
    strength = (ids / max(count, 1)).astype(np.float32).reshape(-1, 1)
    return {
        "point": {
            "coord": coord,
            "origin_coord": coord.copy(),
            "strength": strength,
            "color": color,
            "color_valid": valid,
            "point_timestamps_us": 1_532_402_927_647_951 + ids,
            "point_id": ids,
            "feat": np.concatenate((coord, strength, color / 255), axis=1),
            "offset": np.array([count], dtype=np.int64),
        },
        "meta": {"sample_token": "rgb-dropout-fixture"},
    }


def augment(**options):
    settings = {
        "presample": False,
        "global_transform": (),
        "local_transform": (),
        "global_view_scale": (1., 1.),
        "local_view_scale": (1., 1.),
        "max_size": 1000,
    }
    settings.update(options)
    return NuScenesSSLViews(**settings)


def assert_tree_equal(actual, expected):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            assert_tree_equal(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for value, reference in zip(actual, expected):
            assert_tree_equal(value, reference)
    else:
        np.testing.assert_equal(actual, expected)


def assert_untouched_fields(point, original):
    ids = point["point_id"]
    for name in ("origin_coord", "strength", "color_valid", "point_timestamps_us"):
        np.testing.assert_array_equal(point[name], original[name][ids])
    assert point["color_dropped"].dtype == np.bool_
    assert point["point_timestamps_us"].dtype == np.int64


def test_whole_cloud_dropout_blacks_every_rgb_without_modifying_the_reader_input():
    item = rgb_item()
    before = copy.deepcopy(item)
    views = augment(rgb_drop_probability=1., rgb_point_drop_probability=0.)(item, return_shared=True)
    shared = views["shared_input"]
    assert len(shared["coord"]) == 100
    np.testing.assert_array_equal(shared["color"], np.zeros((100, 3)))
    assert shared["color_dropped"].all()
    assert_untouched_fields(shared, before["point"])
    np.testing.assert_array_equal(shared["coord"], before["point"]["coord"])
    assert_tree_equal(item, before)
    diagnostic = views["meta"]["rgb_dropout"]
    assert diagnostic["whole_cloud_applied"] is True
    assert diagnostic["point_dropout_applied"] is False
    assert diagnostic["input_points"] == diagnostic["selected_points"] == 100
    assert diagnostic["selected_camera_valid_points"] == 80


def test_partial_dropout_selects_exact_fraction_without_changing_camera_validity():
    item = rgb_item(103)
    original = copy.deepcopy(item["point"])
    views = augment(rgb_drop_probability=0., rgb_point_drop_probability=1., rgb_point_drop_ratio=.1)(
        item, return_shared=True
    )
    shared = views["shared_input"]
    selected = shared["color_dropped"]
    assert int(selected.sum()) == 10  # floor(103 * 0.1), without replacement.
    np.testing.assert_array_equal(shared["color"][selected], np.zeros((10, 3)))
    np.testing.assert_array_equal(shared["color"][~selected], original["color"][~selected])
    assert_untouched_fields(shared, original)
    diagnostic = views["meta"]["rgb_dropout"]
    assert diagnostic["whole_cloud_applied"] is False
    assert diagnostic["point_dropout_applied"] is True
    assert diagnostic["point_drop_ratio"] == .1
    assert diagnostic["selected_points"] == 10
    assert diagnostic["selected_camera_valid_points"] == int((selected & original["color_valid"]).sum())


@pytest.mark.parametrize(
    "draws,whole,partial,selected_count",
    [((.1, .1), True, True, 100), ((.1, .9), True, False, 100),
     ((.9, .1), False, True, 10), ((.9, .9), False, False, 0)],
)
def test_whole_and_partial_decisions_are_independent(monkeypatch, draws, whole, partial, selected_count):
    decisions = iter(draws)
    random_calls = []

    def decision(*args, **kwargs):
        assert not args and not kwargs
        value = next(decisions)
        random_calls.append(value)
        return value

    original_choice = np.random.choice
    selection_calls = []

    def choice(*args, **kwargs):
        selection_calls.append((args, kwargs))
        return original_choice(*args, **kwargs)

    monkeypatch.setattr(np.random, "random", decision)
    monkeypatch.setattr(np.random, "choice", choice)
    views = augment(rgb_drop_probability=.2, rgb_point_drop_probability=.5, rgb_point_drop_ratio=.1)(
        rgb_item(), return_shared=True
    )
    diagnostic = views["meta"]["rgb_dropout"]
    assert diagnostic["whole_cloud_applied"] is whole
    assert diagnostic["point_dropout_applied"] is partial
    assert int(views["shared_input"]["color_dropped"].sum()) == selected_count
    assert random_calls == list(draws)
    if partial:
        args, kwargs = selection_calls[0]
        assert args[0] == 100
        assert (args[1] if len(args) > 1 else kwargs["size"]) == 10
        assert kwargs.get("replace", True) is False


def test_dropout_runs_after_shared_voxel_sampling_and_before_crops():
    views = augment(presample=True, grid_size=.5, rgb_point_drop_probability=1., rgb_point_drop_ratio=.1)(
        rgb_item(200, duplicated_voxels=True), return_shared=True
    )
    before = views["shared_input_before_rgb_dropout"]
    after = views["shared_input"]
    assert len(before["coord"]) == len(after["coord"]) == 100
    np.testing.assert_array_equal(before["point_id"], after["point_id"])
    np.testing.assert_array_equal(before["coord"], after["coord"])
    assert int(after["color_dropped"].sum()) == 10
    assert not before["color_dropped"].any()
    assert views["meta"]["rgb_dropout"]["input_points"] == 100


def test_before_and_after_snapshots_are_independent_and_match_the_same_point_rows():
    item = rgb_item()
    raw = item["point"]["color"].copy()
    views = augment(rgb_drop_probability=1.)(item, return_shared=True)
    before = views["shared_input_before_rgb_dropout"]
    after = views["shared_input"]
    np.testing.assert_array_equal(before["color"], raw)
    assert not np.shares_memory(before["color"], after["color"])
    assert not np.shares_memory(before["color_dropped"], after["color_dropped"])
    before["color"][:] = 99
    assert np.all(after["color"] == 0)
    np.testing.assert_array_equal(item["point"]["color"], raw)


def test_dropout_diagnostics_follow_all_teacher_student_rows_and_sparse_resampling():
    item = rgb_item(120)
    original = copy.deepcopy(item["point"])
    random.seed(513)
    np.random.seed(513)
    views = NuScenesSSLViews(
        grid_size=.2, global_view_scale=(.6, 1), local_view_scale=(.3, .6),
        max_size=120, rgb_point_drop_probability=1., rgb_point_drop_ratio=.1,
        yaw_probability=1., roll_probability=1., pitch_probability=1.,
        mask_jitter=.3, mask_jitter_clip=.5, mask_ratio=.7,
    )(item, return_shared=True)
    shared = views["shared_input"]
    selected_by_id = dict(zip(shared["point_id"], shared["color_dropped"]))
    for group in ("global_views", "masked_global_views", "local_views"):
        for point in views[group]:
            assert_untouched_fields(point, original)
            expected_selection = np.array([selected_by_id[i] for i in point["point_id"]])
            np.testing.assert_array_equal(point["color_dropped"], expected_selection)
            expected_color = original["color"][point["point_id"]].copy()
            expected_color[expected_selection] = 0
            np.testing.assert_array_equal(point["color"], expected_color)
            np.testing.assert_array_equal(point["feat"][:, 4:], expected_color / np.float32(255))
            assert len(np.unique(point["grid_coord"], axis=0)) == len(point["coord"])


def test_disabled_dropouts_preserve_legacy_outputs_and_both_rng_streams():
    item = rgb_item()
    random.seed(197)
    np.random.seed(197)
    expected = augment()(item, return_shared=True)
    expected_python = random.getstate()
    expected_numpy = np.random.get_state()
    random.seed(197)
    np.random.seed(197)
    actual = augment(rgb_drop_probability=0., rgb_point_drop_probability=0., rgb_point_drop_ratio=.1)(
        item, return_shared=True
    )
    assert_tree_equal(actual, expected)
    assert random.getstate() == expected_python
    assert_tree_equal(np.random.get_state(), expected_numpy)
    assert "shared_input_before_rgb_dropout" not in actual
    assert "rgb_dropout" not in actual["meta"]
    assert "color_dropped" not in actual["shared_input"]


@pytest.mark.parametrize("name", ["rgb_drop_probability", "rgb_point_drop_probability", "rgb_point_drop_ratio"])
@pytest.mark.parametrize("value", [-.01, 1.01, np.nan, np.inf, True, "0.2"])
def test_invalid_dropout_configuration_is_rejected(name, value):
    with pytest.raises((ValueError, TypeError), match=name + "|probability|ratio"):
        augment(**{name: value})


def test_enabled_dropout_requires_rgb_instead_of_silently_ignoring_it():
    item = rgb_item()
    item["point"].pop("color")
    item["point"].pop("color_valid")
    with pytest.raises(ValueError, match="color|RGB|rgb"):
        augment(rgb_drop_probability=.2)(item)


def test_dataset_replays_dropout_for_same_planned_step_without_perturbing_rng(tmp_path, monkeypatch):
    from trainer import data

    item = rgb_item()

    class Reader:
        feature_dim = 7

        def __init__(self, *args, **kwargs):
            self.dataroot = tmp_path
            self._keyframes = {"sample": SimpleNamespace(scene_token="scene")}

        def read(self, token):
            assert token == "sample"
            return item

    monkeypatch.setattr(data, "NuScenesKeyframeReader", Reader)
    dataset = data.NuScenesSSLDataset(
        tmp_path, seed=653, augmentation=augment(rgb_drop_probability=.2, rgb_point_drop_probability=.5)
    )
    python_state, numpy_state = random.getstate(), np.random.get_state()
    expected = dataset[(0, 17)]
    dataset[(0, 4)]
    actual = dataset[(0, 17)]
    assert_tree_equal(actual, expected)
    assert random.getstate() == python_state
    assert_tree_equal(np.random.get_state(), numpy_state)


def test_training_configuration_enables_the_two_requested_operations():
    path = Path(__file__).resolve().parents[1] / "configs/nuscenes_ssl_litept_s_rgb_mig71.json"
    config = json.loads(path.read_text())
    options = config["dataset"]["augmentation"]
    assert options["rgb_drop_probability"] == .2
    assert options["rgb_point_drop_probability"] == .5
    assert options["rgb_point_drop_ratio"] == .1
    assert isinstance(build_transform(options), NuScenesSSLViews)
