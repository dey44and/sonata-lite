"""Temporal studies retain the old eligible frames and preserve source indices."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from datasets.nuscenes_temporal import NuScenesTemporalReader
from experiments.nuscenes_av2_mixture.two_sweep_density.prepare_cohort import (
    prepare_cohort,
    previous_eligibility,
)


def pair(age=50_000, *, scene="scene-a", previous_scene=None):
    anchor = {"token": "a", "channel": "LIDAR_TOP", "timestamp_us": 100_000,
              "scene_token": scene, "previous_token": "p"}
    previous = {"token": "p", "channel": "LIDAR_TOP", "timestamp_us": 100_000-age,
                "scene_token": previous_scene or scene, "previous_token": ""}
    return anchor, previous


@pytest.mark.parametrize("age", [1, 49_999, 50_000, 60_000])
def test_positive_ages_through_exact_sixty_ms_are_eligible(age):
    assert previous_eligibility(*pair(age)) == ("eligible", age)


@pytest.mark.parametrize("age,reason", [
    (60_001, "previous_sweep_too_old"), (100_000, "previous_sweep_too_old"),
    (0, "nonpositive_previous_age"), (-1, "nonpositive_previous_age"),
])
def test_gaps_and_nonpast_frames_are_explicit_exclusions(age, reason):
    assert previous_eligibility(*pair(age)) == (reason, age)


def test_scene_boundary_is_not_an_eligible_support():
    assert previous_eligibility(*pair(previous_scene="another-scene"))[0] == "previous_sweep_other_scene"


def test_empty_previous_link_is_distinct_from_missing_required_metadata():
    anchor, _ = pair()
    anchor["previous_token"] = ""
    assert previous_eligibility(anchor, None) == ("no_previous_sweep", None)
    anchor["previous_token"] = "p"
    with pytest.raises(ValueError, match="missing metadata"):
        previous_eligibility(anchor, None)


@pytest.mark.parametrize("change", ["channel", "token"])
def test_wrong_camera_or_unlinked_metadata_is_an_error(change):
    anchor, previous = pair()
    previous[change] = "CAM_FRONT" if change == "channel" else "unrelated"
    with pytest.raises(ValueError):
        previous_eligibility(anchor, previous)


@pytest.mark.parametrize("limit", [True, 0, -1, 60_000.1])
def test_invalid_age_policy_is_rejected(limit):
    with pytest.raises(ValueError):
        previous_eligibility(*pair(), max_age_us=limit)


class Metadata:
    def __init__(self, root):
        self.root = root
        self.opens = 0

    def _db(self):
        self.opens += 1
        return object()

    def _path(self, filename):
        return self.root / filename


class Temporal:
    sweeps = 2
    coordinate_frame = "ego"
    _max_age_us = 60_000
    _frames = NuScenesTemporalReader._frames

    def __init__(self, root, rows, keyframes):
        self._metadata = Metadata(root)
        self.rows, self._keyframes = rows, keyframes
        self.read_rows = []
        self.closed = False

    def _row(self, _db, token):
        self.read_rows.append(token)
        if token not in self.rows:
            raise ValueError(f"missing metadata {token}")
        return self.rows[token]

    def close(self):
        self.closed = True


@pytest.fixture
def example(tmp_path):
    rows, keyframes = {}, {}
    for token, scene, age, prior_scene in [
        ("a0", "A", None, None), ("a1", "A", 50_000, None),
        ("a2", "A", 60_001, None), ("a3", "A", 60_000, None),
        ("b0", "B", None, None), ("b1", "B", 40_000, None),
        ("b2", "B", 50_000, "A"), ("b3", "B", 0, None),
        ("b4", "B", 50_000, None),
    ]:
        row = {"token": "sd-"+token, "sample_token": token, "channel": "LIDAR_TOP",
               "scene_token": scene, "timestamp_us": 1_000_000,
               "previous_token": "" if age is None else "p-"+token,
               "filename": token+".bin"}
        rows[row["token"]] = row
        keyframes[token] = SimpleNamespace(sample_data_token=row["token"],
                                          scene_token=scene, timestamp_us=row["timestamp_us"])
        if age is not None:
            rows["p-"+token] = {"token": "p-"+token, "sample_token": "past-"+token,
                                "channel": "LIDAR_TOP", "scene_token": prior_scene or scene,
                                "timestamp_us": 1_000_000-age, "previous_token": "",
                                "filename": "p-"+token+".bin"}
    for row in rows.values():
        (tmp_path/row["filename"]).touch()
    sources = {
        "nuscenes": SimpleNamespace(split="train", coordinate_frame="ego", sample_tokens=tuple(keyframes),
                                    reader=SimpleNamespace(sweeps=1, _keyframes=keyframes)),
        "av2": SimpleNamespace(split="train", coordinate_frame="ego",
                               sample_tokens=("logA/1", "logA/2", "logB/1", "logB/2", "logB/3"),
                               reader=SimpleNamespace(sweeps=1)),
    }
    cohort = {
        "nuscenes": [{"scene": "A", "tokens": ["a0", "a1", "a3"],
                       "available_scene_frames": 4, "sampling_weight": 4/3},
                      {"scene": "B", "tokens": ["b0", "b1", "b2"],
                       "available_scene_frames": 5, "sampling_weight": 5/3}],
        "av2": [{"scene": "logA", "tokens": ["logA/1"],
                 "available_scene_frames": 2, "sampling_weight": 2.},
                {"scene": "logB", "tokens": ["logB/2"],
                 "available_scene_frames": 3, "sampling_weight": 3.}],
    }
    baseline = {"status": "complete", "complete": True, "failed_frames": 0,
                "cohort_seed": 42, "training_step": 7888, "plans": {}}
    for name in sources:
        baseline["plans"][name] = {"available_training_frames": len(sources[name].sample_tokens),
                                   "available_scenes": 2, "selected_scenes": 2,
                                   "selected_frames": sum(len(v["tokens"]) for v in cohort[name]),
                                   "cohort": cohort[name]}
    return sources, baseline, Temporal(tmp_path, rows, keyframes)


def test_keep_old_eligible_frames_and_weight_against_full_eligible_scene_population(example):
    sources, baseline, temporal = example
    old_tokens = {name: source.sample_tokens for name, source in sources.items()}
    old_baseline = deepcopy(baseline)
    result = prepare_cohort(sources, baseline, temporal)
    nu = result["sources"]["nuscenes"]
    assert nu["available_training_frames"] == 9
    assert nu["eligible_training_frames"] == 4
    assert nu["selected_frames"] == 3
    assert nu["selected_scenes"] == 2
    assert nu["cohort"] == [
        {"scene": "A", "tokens": ["a1", "a3"], "available_scene_frames": 2, "sampling_weight": 1.},
        {"scene": "B", "tokens": ["b1"], "available_scene_frames": 2, "sampling_weight": 2.},
    ]
    assert result["sources"]["av2"]["cohort"] == baseline["plans"]["av2"]["cohort"]
    assert result["sources"]["av2"]["eligible_training_frames"] == 5
    assert result["excluded_selected_counts"] == {"nuscenes": 3, "av2": 0}
    assert result["selected_previous_age_us"] == {
        "count": 3, "min": 40_000, "mean": 50_000., "median": 50_000, "max": 60_000,
    }
    assert sum(result["population_eligibility_counts"].values()) == 9
    assert set(temporal.read_rows) >= {"sd-"+token for token in sources["nuscenes"].sample_tokens}
    assert result["native_payloads_read"] is False
    assert temporal.closed
    assert baseline == old_baseline
    assert all(source.sample_tokens is old_tokens[name] for name, source in sources.items())


def test_scene_with_no_retained_old_frame_fails_instead_of_sampling_replacements(example):
    sources, baseline, temporal = example
    baseline["plans"]["nuscenes"]["cohort"][1]["tokens"] = ["b0", "b2", "b3"]
    with pytest.raises(ValueError, match="no old-cohort frame"):
        prepare_cohort(sources, baseline, temporal)
    assert temporal.closed


@pytest.mark.parametrize("name", ["nuscenes", "av2"])
def test_only_official_training_sources_are_allowed(example, name):
    sources, baseline, temporal = example
    sources[name].split = "val"
    with pytest.raises(ValueError, match="official train"):
        prepare_cohort(sources, baseline, temporal)


def test_missing_selected_native_file_is_a_hard_error(example):
    sources, baseline, temporal = example
    (temporal._metadata.root/"p-a1.bin").unlink()
    with pytest.raises(FileNotFoundError, match="requires native LiDAR"):
        prepare_cohort(sources, baseline, temporal)
    assert temporal.closed


def test_population_counts_use_metadata_without_stating_unselected_files(example):
    sources, baseline, temporal = example
    (temporal._metadata.root/"p-b4.bin").unlink()
    result = prepare_cohort(sources, baseline, temporal)
    assert result["sources"]["nuscenes"]["eligible_training_frames"] == 4
    assert result["sources"]["nuscenes"]["selected_frames"] == 3


def test_missing_required_metadata_fails_and_closes_the_database(example):
    sources, baseline, temporal = example
    del temporal.rows["p-a1"]
    with pytest.raises(ValueError, match="missing metadata"):
        prepare_cohort(sources, baseline, temporal)
    assert temporal.closed


def test_native_temporal_reader_must_agree_with_the_eligibility_decision(example):
    sources, baseline, temporal = example
    temporal._frames = lambda _db, anchor: [anchor]
    with pytest.raises(ValueError, match="disagrees with two-sweep eligibility"):
        prepare_cohort(sources, baseline, temporal)
    assert temporal.closed


def test_incomplete_or_reweighted_baseline_is_rejected(example):
    sources, baseline, temporal = example
    baseline["complete"] = False
    with pytest.raises(ValueError, match="completed successfully"):
        prepare_cohort(sources, baseline, temporal)
    baseline["complete"] = True
    baseline["plans"]["nuscenes"]["cohort"][0]["sampling_weight"] = 999
    with pytest.raises(ValueError, match="sampling weights"):
        prepare_cohort(sources, baseline, temporal)
