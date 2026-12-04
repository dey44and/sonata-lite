"""Masked-coordinate noise preserves correspondence and valid sparse inputs."""

import copy
import random

import numpy as np
import pytest

from augmentation import MaskedViewsGenerator, MaskSchedule, NuScenesSSLViews, RandomJitter


def make_view():
    coord = np.zeros((4, 3), dtype=np.float32)
    coord[:, 0] = [.1, 1.1, 2.1, 3.1]
    strength = np.arange(4, dtype=np.float32).reshape(-1, 1) / 4
    return {
        "coord": coord, "origin_coord": coord + 100,
        "feat": np.concatenate((coord, strength), axis=1), "strength": strength,
        "point_id": np.arange(4, dtype=np.int64), "grid_size": 1.0,
        "grid_coord": np.column_stack((np.arange(4), np.zeros((4, 2)))).astype(np.int64),
        "offset": np.array([4], dtype=np.int64),
    }


def assert_unchanged(actual, expected):
    assert actual.keys() == expected.keys()
    for key in actual:
        np.testing.assert_array_equal(actual[key], expected[key])


def assert_sparse_view(view):
    coord = view["coord"]
    assert coord.dtype == np.float32
    assert view["grid_coord"].dtype == np.int64
    cells = np.floor(coord.astype(np.float64) / view["grid_size"]).astype(np.int64)
    cells -= cells.min(axis=0)
    np.testing.assert_array_equal(view["grid_coord"], cells)
    assert len(np.unique(cells, axis=0)) == len(coord)
    np.testing.assert_array_equal(view["offset"], [len(coord)])


def fixed_mask(monkeypatch, generator, mask):
    mask = np.array(mask, dtype=bool)
    patches = np.array([11, 23, 37, 59], dtype=np.int64)
    monkeypatch.setattr(generator, "generate_mask", lambda *args, **kwargs: (mask.copy(), patches.copy()))
    return mask, patches


def test_mask_jitter_is_upper_clipped_and_preserves_teacher_features_and_reference_rows(monkeypatch):
    teacher = make_view()
    teacher["grid_size"] = .1
    teacher["grid_coord"] = np.floor(teacher["coord"].astype(np.float64) / .1).astype(np.int64)
    teacher["grid_coord"] -= teacher["grid_coord"].min(axis=0)
    original = copy.deepcopy(teacher)
    generator = MaskedViewsGenerator(mask_jitter=.05, mask_jitter_clip=.10)
    mask, patches = fixed_mask(monkeypatch, generator, [True, False, True, False])
    calls = []

    def noise(*shape):
        calls.append(shape)
        return np.array([[3, -4, 1], [-4, 3, -2]], dtype=np.float64)

    monkeypatch.setattr(np.random, "randn", noise)
    student = generator([teacher])[0]
    source = student["jitter_source_index"]
    expected_noise = np.zeros((4, 3), dtype=np.float32)
    expected_noise[mask] = [[.10, -.20, .05], [-.20, .10, -.10]]
    np.testing.assert_allclose(student["coord"], teacher["coord"][source] + expected_noise[source], atol=2e-7)
    assert calls == [(2, 3)]
    assert expected_noise.min() < -generator.mask_jitter_clip  # No lower clipping.
    for key in ("origin_coord", "feat", "strength", "point_id"):
        np.testing.assert_array_equal(student[key], teacher[key][source])
    np.testing.assert_array_equal(student["coord"][~student["mask"]], teacher["coord"][source][~student["mask"]])
    np.testing.assert_array_equal(student["mask"], mask[source])
    np.testing.assert_array_equal(student["patch_id"], patches[source])
    assert_unchanged(teacher, original)
    assert_sparse_view(student)
    assert student["mask_jitter"] == .05 and student["mask_jitter_clip"] == .10
    assert {key: student[key] for key in ("jitter_input_points", "jitter_masked_points",
                                        "jitter_output_points", "jitter_dropped_points")} == {
        "jitter_input_points": 4, "jitter_masked_points": 2,
        "jitter_output_points": 4, "jitter_dropped_points": 0,
    }


def test_jitter_voxel_collision_keeps_one_uniform_representative_with_all_fields_aligned(monkeypatch):
    teacher = make_view()
    teacher["extra_rows"] = np.arange(8).reshape(4, 2)
    original = copy.deepcopy(teacher)
    generator = MaskedViewsGenerator(mask_jitter=.05, mask_jitter_clip=.10)
    mask, patches = fixed_mask(monkeypatch, generator, [False, True, False, True])
    monkeypatch.setattr(np.random, "randn", lambda *shape: np.array([[-20, 0, 0], [1, 0, 0]]))
    selected = set()
    for choose_last in (False, True):
        monkeypatch.setattr(np.random, "randint", lambda bounds: np.asarray(bounds) - 1
                            if choose_last else np.zeros_like(bounds))
        student = generator([teacher])[0]
        source = student["jitter_source_index"]
        assert len(source) == 3
        assert len(set(source) & {0, 1}) == 1
        assert {2, 3}.issubset(source)
        selected.update(set(source) & {0, 1})
        for key in ("origin_coord", "feat", "strength", "point_id", "extra_rows"):
            np.testing.assert_array_equal(student[key], teacher[key][source])
        np.testing.assert_array_equal(student["mask"], mask[source])
        np.testing.assert_array_equal(student["patch_id"], patches[source])
        expected = teacher["coord"].copy()
        expected[1, 0] -= 1
        expected[3, 0] += .05
        np.testing.assert_allclose(student["coord"], expected[source], atol=2e-7)
        np.testing.assert_array_equal(student["coord"][~student["mask"]], teacher["coord"][source][~student["mask"]])
        assert_sparse_view(student)
        assert student["jitter_input_points"] == 4
        assert student["jitter_masked_points"] == 2
        assert student["jitter_output_points"] == 3
        assert student["jitter_dropped_points"] == 1
        assert "index" not in student and "index_valid_keys" not in student
    assert selected == {0, 1}  # Masked rows receive no preference over visible rows.
    assert_unchanged(teacher, original)


def test_mask_jitter_detaches_coordinates_from_aliased_reference_and_feature_storage(monkeypatch):
    backing = np.arange(16, dtype=np.float32)
    teacher = make_view()
    teacher["coord"] = backing[:12].reshape(4, 3)
    teacher["origin_coord"] = teacher["coord"]
    teacher["feat"] = backing.reshape(4, 4)
    assert teacher["coord"].flags.c_contiguous
    assert teacher["origin_coord"] is teacher["coord"]
    assert np.shares_memory(teacher["feat"][:, :3], teacher["coord"])
    original = copy.deepcopy(teacher)
    generator = MaskedViewsGenerator(mask_jitter=.05, mask_jitter_clip=.10)
    fixed_mask(monkeypatch, generator, [True, False, True, False])
    monkeypatch.setattr(np.random, "randn", lambda *shape: np.ones(shape))
    student = generator([teacher])[0]
    source = student["jitter_source_index"]
    assert_unchanged(teacher, original)
    assert teacher["origin_coord"] is teacher["coord"]
    np.testing.assert_array_equal(student["origin_coord"], original["origin_coord"][source])
    np.testing.assert_array_equal(student["feat"], original["feat"][source])
    assert np.any(student["coord"][student["mask"]] != original["coord"][source][student["mask"]])
    np.testing.assert_array_equal(student["coord"][~student["mask"]], original["coord"][source][~student["mask"]])
    assert_sparse_view(student)


def test_disabled_mask_jitter_preserves_legacy_keys_geometry_and_rng(monkeypatch):
    teacher = make_view()
    generator = MaskedViewsGenerator(mask_size=.4, mask_ratio=.5, mask_jitter=0)
    np.random.seed(371)
    expected_mask, expected_patches = generator.generate_mask(
        teacher["coord"], teacher["offset"], mask_size=.4, mask_ratio=.5)
    expected_rng = np.random.get_state()
    monkeypatch.setattr(np.random, "randn", lambda *args: pytest.fail("disabled jitter drew noise"))
    np.random.seed(371)
    student = generator([teacher])[0]
    actual_rng = np.random.get_state()
    assert actual_rng[0] == expected_rng[0] and actual_rng[2:] == expected_rng[2:]
    np.testing.assert_array_equal(actual_rng[1], expected_rng[1])
    assert set(student) == set(teacher) | {"mask", "patch_id", "mask_size", "mask_ratio"}
    for key in teacher:
        np.testing.assert_array_equal(student[key], teacher[key])
    np.testing.assert_array_equal(student["mask"], expected_mask)
    np.testing.assert_array_equal(student["patch_id"], expected_patches)
    np.random.seed(371)
    implicit_default = MaskedViewsGenerator(mask_size=.4, mask_ratio=.5)([teacher])[0]
    assert_unchanged(student, implicit_default)


def test_no_selected_masked_rows_do_not_draw_noise_or_resample(monkeypatch):
    teacher = make_view()
    generator = MaskedViewsGenerator(mask_jitter=.05, mask_jitter_clip=.10)
    fixed_mask(monkeypatch, generator, [False] * 4)
    monkeypatch.setattr(np.random, "randn", lambda *args: pytest.fail("no masked rows should draw noise"))
    monkeypatch.setattr(np.random, "randint", lambda *args: pytest.fail("no masked rows should resample"))
    student = generator([teacher])[0]
    np.testing.assert_array_equal(student["jitter_source_index"], np.arange(4))
    for key in teacher:
        np.testing.assert_array_equal(student[key], teacher[key])
    assert student["jitter_masked_points"] == student["jitter_dropped_points"] == 0


@pytest.mark.parametrize("value", [-.1, np.nan, np.inf, -np.inf, True, "0.05", None])
def test_mask_jitter_rejects_invalid_sigma(value):
    with pytest.raises((TypeError, ValueError)):
        MaskedViewsGenerator(mask_jitter=value)


@pytest.mark.parametrize("value", [0, -.1, np.nan, np.inf, True, "0.1", None])
def test_mask_jitter_rejects_invalid_upper_clip(value):
    with pytest.raises((TypeError, ValueError)):
        MaskedViewsGenerator(mask_jitter_clip=value)


@pytest.mark.parametrize("kwargs", [
    {"jitter_sigma": -.1}, {"jitter_sigma": np.nan}, {"jitter_sigma": True},
    {"jitter_clip": 0}, {"jitter_clip": np.inf}, {"jitter_clip": True},
])
def test_view_pipeline_rejects_invalid_ordinary_jitter_parameters(kwargs):
    with pytest.raises((TypeError, ValueError)):
        NuScenesSSLViews(**kwargs)


def test_scaled_ordinary_jitter_uses_symmetric_clip_and_rebuilds_input_features(monkeypatch):
    pipeline = NuScenesSSLViews(
        presample=False, global_view_num=1, local_view_num=0,
        global_view_scale=(1, 1), jitter_sigma=.025, jitter_clip=.10,
    )
    for transform in (pipeline.generator.global_transform, pipeline.generator.local_transform):
        jitter = [item for item in transform.transforms if isinstance(item, RandomJitter)]
        assert len(jitter) == 1 and jitter[0].sigma == .025 and jitter[0].clip == .10
    pipeline.generator.global_transform.transforms = [RandomJitter(sigma=.025, clip=.10)]
    monkeypatch.setattr(np.random, "randn", lambda count, width: np.tile([10., -10., 0.], (count, 1)))
    teacher = make_view()
    item = {"point": {**teacher, "origin_coord": teacher["coord"].copy()}, "meta": {"sample_token": "ordinary"}}
    result = pipeline(item)
    view = result["global_views"][0]
    np.testing.assert_allclose(view["coord"] - view["origin_coord"], np.tile([.10, -.10, 0.], (4, 1)), atol=2e-7)
    np.testing.assert_array_equal(view["feat"][:, :3], view["coord"])
    np.testing.assert_array_equal(view["feat"][:, 3:], view["strength"])


def test_jittered_pipeline_collates_variable_length_teacher_student_views_for_training():
    torch = pytest.importorskip("torch")
    from trainer.data import collate_ssl_views

    pipeline = NuScenesSSLViews(
        global_view_num=2, local_view_num=4, grid_size=.1, max_size=64,
        global_view_scale=(.8, 1), local_view_scale=(.2, .4),
        global_transform=(), local_transform=(), jitter_sigma=.025, jitter_clip=.10,
        mask_jitter=.05, mask_jitter_clip=.10, mask_schedule=MaskSchedule(100),
    )
    random.seed(17)
    np.random.seed(17)
    coord = np.column_stack((np.arange(96) * .12, np.arange(96) % 7 * .21,
                             np.arange(96) % 3 * .18)).astype(np.float32)
    samples = []
    for scene in range(2):
        point = {"coord": coord + scene * 10, "origin_coord": coord + scene * 10,
                 "strength": np.arange(96, dtype=np.float32).reshape(-1, 1) / 96}
        sample = pipeline({"point": point, "meta": {"sample_token": f"scene-{scene}"}}, step=10)
        sample["training_step"] = 10
        samples.append(sample)
        for teacher, student in zip(sample["global_views"], sample["masked_global_views"]):
            source = student["jitter_source_index"]
            np.testing.assert_array_equal(student["origin_coord"], teacher["origin_coord"][source])
            np.testing.assert_array_equal(student["feat"], teacher["feat"][source])
            assert_sparse_view(student)
    batch = collate_ssl_views(samples)
    assert batch["step"] == 10 and batch["batch_size"] == 2
    assert batch["view_counts"] == {"global": 2, "masked_global": 2, "local": 4}
    for name, count in (("global", 4), ("masked_global", 4), ("local", 8)):
        packed = batch[name]
        assert len(packed["offset"]) == count
        assert packed["offset"][-1] == len(packed["coord"]) == len(packed["feat"]) == len(packed["origin_coord"])
        start = 0
        for stop in packed["offset"].tolist():
            assert len(torch.unique(packed["grid_coord"][start:stop], dim=0)) == stop - start
            start = stop
    expected_mask = np.concatenate([view["mask"] for sample in samples for view in sample["masked_global_views"]])
    np.testing.assert_array_equal(batch["masked_global"]["mask"].numpy(), expected_mask)
    assert batch["masked_global"]["mask"].dtype == torch.bool
