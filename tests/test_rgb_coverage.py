"""Range/weight correctness and native CPU worker behavior for RGB coverage."""

from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from augmentation.transforms import GridSample
from scripts import inspect_rgb_coverage as coverage


class FakeCoverageReader:
    sweeps = 1
    rgb_config = {"enabled": True}

    def read(self, token):
        if token.endswith("bad"):
            raise ValueError("bad source scan")
        coord = np.array([[.01, 0, 0], [.02, 0, 0], [6, 0, 0]], dtype=np.float32)
        return {"point": {"coord": coord, "origin_coord": coord.copy(),
                          "color_valid": np.array([True, False, True]),
                          "color": np.zeros((3, 3), dtype=np.float32),
                          "frame_id": np.zeros(3, dtype=np.int64)},
                "meta": {"coordinate_frame": "ego", "sweeps_used": 1,
                         "rgb_projection": {"cache_hit": True}}}


class FakeSource:
    def __init__(self):
        self.reader = FakeCoverageReader()
        self.sample_tokens = ("log0/0", "log0/1", "log1/0", "log1/1")
        self.split = "train"
        self.coordinate_frame = "ego"
        self.feature_dim = 7
        self.augmentation = SimpleNamespace(presampler=GridSample(.1))

    def __len__(self):
        return len(self.sample_tokens)


class FakeMixed:
    def __init__(self):
        self.names = ["av2"]
        self.datasets = [FakeSource()]


def test_distance_is_xy_with_exact_half_open_boundaries_and_open_tail():
    coord = np.array([[0, 0, 999], [3, 4, 0], [10, 0, 0], [20, 0, 0], [200, 0, 0]], dtype=float)
    stats = coverage.range_statistics(coord, np.array([True, False, True, False, True]))
    assert stats["points_by_range"] == [1, 1, 1, 1, 0, 0, 0, 0, 1]
    assert stats["colored_by_range"] == [1, 0, 1, 0, 0, 0, 0, 0, 1]
    assert stats["rgb_coverage"] == .6


@pytest.mark.parametrize("coord,valid", [
    (np.zeros((0, 3)), np.array([], dtype=bool)),
    (np.zeros((2, 2)), np.ones(2, dtype=bool)),
    (np.array([[np.inf, 0, 0]]), np.ones(1, dtype=bool)),
    (np.zeros((1, 3)), np.ones(2, dtype=bool)),
    (np.zeros((1, 3)), np.ones(1, dtype=int)),
])
def test_range_statistics_rejects_bad_rows(coord, valid):
    with pytest.raises(ValueError):
        coverage.range_statistics(coord, valid)


def test_weighted_training_frame_macro_differs_from_point_weighted_rgb():
    one = coverage.range_statistics(np.array([[1., 0, 0]]), np.array([True]))
    nine = coverage.range_statistics(np.tile([[11., 0, 0]], (9, 1)), np.zeros(9, dtype=bool))
    acc = coverage.CoverageAccumulator()
    acc.add(one, weight=1)
    acc.add(nine, weight=3)
    result = acc.result()
    assert result["observed_points"] == 10
    assert result["observed_frame_mean_rgb_coverage"] == .5
    assert result["frame_mean_rgb_coverage"] == .25
    assert result["point_weighted_rgb_coverage"] == pytest.approx(1/28)
    assert result["mean_points_per_training_frame"] == 7
    assert result["distance_bins"][0]["mean_points_per_training_frame"] == .25
    assert result["distance_bins"][2]["mean_points_per_training_frame"] == 6.75
    assert result["distance_bins"][0]["frame_mean_rgb_coverage"] == 1
    assert result["distance_bins"][2]["frame_mean_rgb_coverage"] == 0
    assert result["distance_bins"][1]["rgb_coverage"] is None
    assert result["distance_bins"][1]["frame_mean_rgb_coverage"] is None
    assert result["distance_bins"][1]["point_share"] == 0
    assert sum(row["point_share"] for row in result["distance_bins"]) == pytest.approx(1)
    assert result["distance_bins"][-1]["upper_m"] is None


@pytest.mark.parametrize("weight", [0, -1, np.inf, np.nan])
def test_invalid_sampling_weights_rejected(weight):
    acc = coverage.CoverageAccumulator()
    stats = coverage.range_statistics(np.zeros((1, 3)), np.ones(1, dtype=bool))
    with pytest.raises(ValueError):
        acc.add(stats, weight)


def test_cohort_deterministic_without_replacement_and_scene_weights():
    groups = {"b": [str(i) for i in range(12)], "a": [str(i) for i in range(9)]}
    result = coverage.select_scene_tokens(groups, 3, seed=42, source_name="av2")
    reordered = {k: list(reversed(groups[k])) for k in reversed(groups)}
    assert result == coverage.select_scene_tokens(reordered, 3, seed=42, source_name="av2")
    assert [r["sampling_weight"] for r in result] == [3, 4]
    assert all(len(set(r["tokens"])) == 3 for r in result)
    assert sum(len(r["tokens"])*r["sampling_weight"] for r in result) == 21


def test_scene_subsample_and_short_scene_inclusion_weights():
    groups = {str(i): [f"{i}/0"] for i in range(10)}
    result = coverage.select_scene_tokens(groups, 3, seed=17, max_scenes=2)
    assert len(result) == 2
    assert all(len(r["tokens"]) == 1 and r["sampling_weight"] == 5 for r in result)


def test_nuscenes_cohort_uses_wrapper_training_tokens_not_full_reader(monkeypatch):
    import trainer.mixed_data
    monkeypatch.setattr(trainer.mixed_data, "MixedSSLDataset", FakeMixed)
    dataset = FakeMixed()
    source = dataset.datasets[0]
    source.reader._keyframes = {token: SimpleNamespace(scene_token=token.split('/')[0])
                               for token in (*source.sample_tokens, "validation/0")}
    source.reader.sample_tokens = (*source.sample_tokens, "validation/0")
    _, tasks, plans = coverage.source_plan(dataset, 3, 42, None)
    selected = {token for _, group in tasks for token in group["tokens"]}
    assert selected == set(source.sample_tokens)
    assert "validation/0" not in selected
    assert plans["av2"]["available_training_frames"] == 4


@pytest.mark.parametrize("field,value", [("split", "val"), ("coordinate_frame", "lidar"),
                                          ("feature_dim", 4)])
def test_source_contract_rejects_incompatible_inputs(monkeypatch, field, value):
    import trainer.mixed_data
    monkeypatch.setattr(trainer.mixed_data, "MixedSSLDataset", FakeMixed)
    dataset = FakeMixed()
    setattr(dataset.datasets[0], field, value)
    with pytest.raises(ValueError):
        coverage.source_plan(dataset, 3, 42, None)


def test_worker_uses_validity_not_blackness_and_is_rng_deterministic(monkeypatch):
    source = {"name": "av2", "reader": FakeCoverageReader(), "sampler": GridSample(.1)}
    stop = Event()
    monkeypatch.setattr(coverage, "_SOURCES", [source])
    monkeypatch.setattr(coverage, "_STOP", stop)
    task = (0, {"scene": "log0", "tokens": ["log0/0"], "sampling_weight": 3,
                "available_scene_frames": 3, "seed": 42})
    np.random.seed(123)
    state = np.random.get_state()
    first = coverage._process_scene(task)
    second = coverage._process_scene(task)
    assert first == second
    assert first[0]["raw"]["colored_points"] == 2  # Both are genuinely black RGB.
    assert first[0]["shared"]["point_count"] == 2
    assert first[0]["sampling_weight"] == 3
    for left, right in zip(state, np.random.get_state()):
        np.testing.assert_equal(left, right)


def test_spawned_native_worker_agrees_with_sequential_scalar_records(monkeypatch):
    source = {"name": "av2", "reader": FakeCoverageReader(), "sampler": GridSample(.1)}
    task = (0, {"scene": "log0", "tokens": ["log0/0"], "sampling_weight": 3,
                "available_scene_frames": 3, "seed": 42})
    monkeypatch.setattr(coverage, "_SOURCES", [source])
    monkeypatch.setattr(coverage, "_STOP", Event())
    expected = coverage._process_scene(task)
    ctx = mp.get_context("spawn")
    stop = ctx.Event()
    with ProcessPoolExecutor(max_workers=1, mp_context=ctx, initializer=coverage._worker_init,
                             initargs=([source], stop)) as pool:
        assert pool.submit(coverage._process_scene, task).result(timeout=20) == expected


def test_worker_failure_stops_further_scans_and_reports_source(monkeypatch):
    monkeypatch.setattr(coverage, "_SOURCES", [{"name": "av2", "reader": FakeCoverageReader(), "sampler": GridSample(.1)}])
    stop = Event()
    monkeypatch.setattr(coverage, "_STOP", stop)
    task = (0, {"scene": "log0", "tokens": ["log0/bad", "log0/0"], "sampling_weight": 3,
                "available_scene_frames": 3, "seed": 42})
    records = coverage._process_scene(task)
    assert stop.is_set() and len(records) == 1
    assert records[0]["source"] == "av2" and records[0]["error"] == "ValueError"
