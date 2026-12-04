"""Vehicle-frame rotation settings, reference coordinates and legacy replay."""

import copy
import json
import random

import numpy as np
import pytest

from augmentation import (
    Compose,
    NuScenesSSLViews,
    RandomFlip,
    RandomJitter,
    RandomRotate,
    RandomScale,
)
from augmentation.views import _nuscenes_geometry


def _item(size=80):
    coord = np.random.default_rng(83).normal(size=(size, 3)).astype(np.float32)
    coord = coord * [7, 5, 2] + [12, -2, 1]
    coord = coord.astype(np.float32)
    return {
        "point": {
            "coord": coord,
            "origin_coord": coord.copy(),
            "strength": np.arange(size, dtype=np.float32).reshape(-1, 1) / size,
            "point_id": np.arange(size, dtype=np.int64),
            "offset": np.array([size], dtype=np.int64),
        },
        "meta": {"sample_token": "rotation-test"},
    }


def _legacy_geometry():
    # The pre-configuration pipeline, retained here as a reproducibility contract.
    return (
        RandomRotate(angle=[-1, 1], axis="z", center=[0, 0, 0], p=0.5),
        RandomScale(scale=[0.9, 1.1]),
        RandomFlip(p=0.5),
        RandomJitter(sigma=0.005, clip=0.02),
    )


def test_defaults_preserve_legacy_views_and_random_streams():
    current = NuScenesSSLViews(mask_jitter=0.01)
    legacy = NuScenesSSLViews(
        global_transform=_legacy_geometry(),
        local_transform=_legacy_geometry(),
        mask_jitter=0.01,
    )
    item = _item()
    random.seed(97)
    np.random.seed(97)
    result = current(item)
    current_python_state, current_numpy_state = random.getstate(), np.random.get_state()
    random.seed(97)
    np.random.seed(97)
    reference = legacy(item)
    assert random.getstate() == current_python_state
    reference_numpy_state = np.random.get_state()
    assert reference_numpy_state[0] == current_numpy_state[0]
    np.testing.assert_array_equal(reference_numpy_state[1], current_numpy_state[1])
    assert reference_numpy_state[2:] == current_numpy_state[2:]
    for group in ("global_views", "local_views", "masked_global_views"):
        for actual, expected in zip(result[group], reference[group]):
            assert actual.keys() == expected.keys()
            for key in actual:
                np.testing.assert_equal(actual[key], expected[key])


def test_json_settings_enable_all_three_axes_for_both_view_types():
    options = json.loads(
        '{"yaw_probability":0.8,"yaw_max_degrees":180,'
        '"roll_probability":0.8,"roll_max_degrees":2.8125,'
        '"pitch_probability":0.8,"pitch_max_degrees":2.8125}'
    )
    pipeline = NuScenesSSLViews(**options)
    for geometry in (pipeline.generator.global_transform, pipeline.generator.local_transform):
        rotations = [t for t in geometry.transforms if isinstance(t, RandomRotate)]
        assert [t.axis for t in rotations] == ["z", "x", "y"]
        assert all(t.p == 0.8 for t in rotations)
        assert all(t.center == [0, 0, 0] for t in rotations)
        np.testing.assert_allclose([t.angle[1] for t in rotations], [1, 1 / 64, 1 / 64])


@pytest.mark.parametrize(
    "axis, expected",
    [
        ("yaw", lambda p: p[:, [1, 0, 2]] * [-1, 1, 1]),
        ("roll", lambda p: p[:, [0, 2, 1]] * [1, -1, 1]),
        ("pitch", lambda p: p[:, [2, 1, 0]] * [1, 1, -1]),
    ],
)
def test_each_axis_reaches_ssl_views_without_changing_reference_rows(monkeypatch, axis, expected):
    # Pick each angle's positive end, make scale exactly one, and disable XY flips.
    def uniform(low, high, size=None):
        value = high if low == -high else 1.0
        return np.full(size, value) if size is not None else value

    monkeypatch.setattr(np.random, "uniform", uniform)
    monkeypatch.setattr(np.random, "rand", lambda: 1.0)
    monkeypatch.setattr(random, "random", lambda: 0.0)
    options = {f"{name}_probability": 0.0 for name in ("yaw", "roll", "pitch")}
    options.update({f"{axis}_probability": 1.0, f"{axis}_max_degrees": 90.0})
    pipeline = NuScenesSSLViews(
        **options, grid_size=0.001, presample=False, jitter_sigma=0,
        global_view_scale=(1, 1), local_view_scale=(1, 1), mask_ratio=0,
    )
    item = _item(8)
    original = copy.deepcopy(item)
    result = pipeline(item)
    for group in ("global_views", "local_views", "masked_global_views"):
        for view in result[group]:
            index = view["point_id"]
            np.testing.assert_allclose(
                view["coord"], expected(original["point"]["coord"])[index], atol=2e-6,
            )
            np.testing.assert_array_equal(view["origin_coord"], original["point"]["coord"][index])
            np.testing.assert_array_equal(view["strength"], original["point"]["strength"][index])
            np.testing.assert_array_equal(view["feat"][:, :3], view["coord"])
            assert len(np.unique(view["grid_coord"], axis=0)) == len(view["coord"])
    np.testing.assert_array_equal(item["point"]["coord"], original["point"]["coord"])


def test_axis_probabilities_are_independent_and_rotations_keep_their_order(monkeypatch):
    trials = iter([0.1, 0.9, 0.2])
    monkeypatch.setattr(random, "random", lambda: next(trials))
    monkeypatch.setattr(np.random, "uniform", lambda low, high: high)
    geometry = _nuscenes_geometry(
        yaw_probability=0.8, yaw_max_degrees=90,
        roll_probability=0.8, roll_max_degrees=90,
        pitch_probability=0.8, pitch_max_degrees=90,
    )
    point = {"coord": np.array([[1, 2, 3]], dtype=np.float32)}
    actual = Compose(geometry[:3])(point)["coord"]
    # Yaw is applied, roll is skipped, then pitch: (1,2,3) -> (-2,1,3) -> (3,1,2).
    np.testing.assert_allclose(actual, [[3, 1, 2]], atol=1e-6)


def test_disabled_axes_do_not_draw_random_numbers(monkeypatch):
    def unexpected():
        raise AssertionError("disabled rotations must not draw from the RNG")

    monkeypatch.setattr(random, "random", unexpected)
    geometry = _nuscenes_geometry(
        yaw_probability=0, roll_probability=0, pitch_probability=0,
    )
    assert not any(isinstance(t, RandomRotate) for t in geometry)


@pytest.mark.parametrize(
    "option,value",
    [
        ("yaw_probability", -0.1),
        ("yaw_probability", True),
        ("roll_probability", 1.1),
        ("roll_probability", "0.8"),
        ("pitch_probability", np.nan),
        ("pitch_probability", np.inf),
        ("yaw_max_degrees", -1),
        ("yaw_max_degrees", False),
        ("roll_max_degrees", 181),
        ("roll_max_degrees", "2.8125"),
        ("pitch_max_degrees", np.nan),
        ("pitch_max_degrees", np.inf),
    ],
)
def test_invalid_rotation_settings_fail_before_data_loading(option, value):
    with pytest.raises(ValueError, match=option):
        NuScenesSSLViews(**{option: value})
