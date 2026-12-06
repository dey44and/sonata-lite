"""Temporal data-analysis cohorts preserve full training identities and locals."""

from copy import deepcopy
from threading import Event

import numpy as np
import pytest

from augmentation import MaskSchedule, NuScenesSSLViews, build_input_features
from trainer.mixed_data import MixedSSLDataset, OutdoorSSLDataset
from scripts.inspect_rgb_coverage import source_plan
from scripts import inspect_view_spatial_coverage as spatial


class TemporalReader:
    split = "train"
    coordinate_frame = "ego"
    feature_dim = 7
    rgb_config = {"enabled": True}
    sample_tokens = ("a/0", "a/1", "a/2", "b/0", "b/1", "b/2")
    max_sweep_age_s = .06

    def __init__(self, sweeps):
        self.sweeps = sweeps

    def read(self, token):
        rows = np.arange(128)
        coord = np.column_stack((1+rows*.2, (rows % 7)*.4, (rows % 3)*.1)).astype(np.float32)
        if self.sweeps == 2:
            coord = np.concatenate((coord, coord+np.array([100, 0, 0], np.float32)))
        frames = np.repeat(np.arange(self.sweeps), 128).astype(np.int32)
        point = {"coord": coord, "origin_coord": coord.copy(),
                 "strength": np.full((len(coord), 1), .3, np.float32),
                 "color": np.tile(np.array([60., 120., 180.], np.float32), (len(coord), 1)),
                 "color_valid": np.ones(len(coord), bool),
                 "point_id": np.arange(len(coord), dtype=np.int64), "frame_id": frames}
        point["feat"] = build_input_features(coord, point["strength"], point["color"])
        return {"point": point, "meta": {"sample_token": token, "coordinate_frame": "ego",
                "sweeps_requested": self.sweeps, "sweeps_used": self.sweeps,
                "temporal": {"frame_ages_s": [0., .05][:self.sweeps]},
                "rgb_projection": {"cache_hit": True}}}


def mixture():
    def source(sweeps):
        return OutdoorSSLDataset(TemporalReader(sweeps), split="train", seed=42,
            augmentation=NuScenesSSLViews(grid_size=.1, max_size=64,
                mask_schedule=MaskSchedule(1000), mask_jitter=.05,
                jitter_sigma=.025, jitter_clip=.1, rgb_drop_probability=.2,
                rgb_point_drop_probability=.5, local_frame_policy="reference"))
    return MixedSSLDataset([{"name": "nuscenes", "dataset": source(2)},
                            {"name": "av2", "dataset": source(1)}])


def cohort():
    return {"sources": {
        "nuscenes": {"available_training_frames": 6, "eligible_training_frames": 5,
                     "available_scenes": 2, "selected_scenes": 2, "selected_frames": 3,
                     "cohort": [{"scene": "a", "tokens": ["a/1"], "available_scene_frames": 2,
                                 "sampling_weight": 2.},
                                {"scene": "b", "tokens": ["b/0", "b/1"], "available_scene_frames": 3,
                                 "sampling_weight": 1.5}]},
        "av2": {"available_training_frames": 6, "eligible_training_frames": 6,
                "available_scenes": 2, "selected_scenes": 2, "selected_frames": 2,
                "cohort": [{"scene": "a", "tokens": ["a/1"], "available_scene_frames": 3,
                            "sampling_weight": 3.},
                           {"scene": "b", "tokens": ["b/1"], "available_scene_frames": 3,
                            "sampling_weight": 3.}]}}}


def test_rgb_helper_stays_strict_by_default_and_temporal_permission_is_explicit():
    data = mixture()
    with pytest.raises(ValueError, match="one sweep"):
        source_plan(data, 3, 42, None)
    sources, tasks, plans = source_plan(data, 3, 42, None, require_single_sweep=False)
    assert len(sources) == 2 and len(tasks) == 4
    assert plans["nuscenes"]["selected_frames"] == 6


def test_fixed_eligible_cohort_preserves_full_dataset_offsets_and_weight_population():
    data, fixed = mixture(), cohort()
    identities, offsets = data.sample_tokens, data.offsets
    sources, tasks, plans = spatial._prepare_sources(data, 3, 42, None,
                                                   allow_temporal=True, cohort=fixed)
    assert data.sample_tokens == identities and data.offsets == offsets == (0, 6, 12)
    assert sources[1]["source_offset"] == 6
    assert sources[1]["token_indices"]["a/1"] == 1
    assert plans["nuscenes"]["eligible_training_frames"] == 5
    assert plans["nuscenes"]["reader_sweeps"] == 2
    assert plans["av2"]["reader_sweeps"] == 1
    assert plans["nuscenes"]["local_frame_policy"] == "reference"
    assert plans["nuscenes"]["grid_size_m"] == .1
    assert sum(len(task[1]["tokens"]) for task in tasks) == 5
    for name in data.names:
        groups = plans[name]["cohort"]
        assert sum(len(g["tokens"])*g["sampling_weight"] for g in groups) == plans[name]["eligible_training_frames"]


@pytest.mark.parametrize("mutation, message", [
    (lambda c: c["sources"]["nuscenes"].update(available_training_frames=5), "full training-source"),
    (lambda c: c["sources"]["nuscenes"].update(eligible_training_frames=4), "eligible population"),
    (lambda c: c["sources"]["nuscenes"].update(available_scenes=3), "available scene"),
    (lambda c: c["sources"]["nuscenes"].update(selected_frames=4), "selected frame"),
    (lambda c: c["sources"]["nuscenes"]["cohort"][0].update(sampling_weight=1.), "weight"),
    (lambda c: c["sources"]["nuscenes"]["cohort"][0].update(tokens=["b/1"]), "mismatched-scene"),
    (lambda c: c["sources"]["nuscenes"]["cohort"][0].update(tokens=["a/1", "a/1"]), "duplicate"),
    (lambda c: c["sources"]["nuscenes"]["cohort"][0].update(available_scene_frames=4), "eligible scene"),
    (lambda c: c["sources"].update(extra=deepcopy(c["sources"]["av2"])), "source names"),
])
def test_fixed_cohort_rejects_identity_scene_or_weight_changes(mutation, message):
    fixed = cohort()
    mutation(fixed)
    with pytest.raises(ValueError, match=message):
        spatial._cohort_override(mixture(), fixed)


def test_bounded_fixed_cohort_check_is_deterministic_and_does_not_mutate_plan():
    data, fixed = mixture(), cohort()
    original = deepcopy(fixed)
    tasks, plans = spatial._cohort_override(data, fixed, max_scenes=1, seed=7)
    assert fixed == original
    assert (tasks, plans) == spatial._cohort_override(data, fixed, max_scenes=1, seed=7)
    for name in data.names:
        assert plans[name]["selected_scenes"] == 1
        group = plans[name]["cohort"][0]
        assert group["sampling_weight"] == group["available_scene_frames"]/len(group["tokens"])*2


def test_temporal_read_diagnostics_keep_locals_current_only_and_globals_native():
    data = mixture()
    source = data.datasets[0]
    item, views, _ = spatial.generate_training_views(source, 1, step=100, seed_index=1)
    d = spatial.temporal_diagnostics(item, views, expected_sweeps=2, local_frame_policy="reference")
    assert d["sweep_ages_s"] == [0., .05]
    assert d["raw"]["frame_counts"] == {"0": 128, "1": 128}
    assert d["shared"]["frame_counts"] == {"0": 128, "1": 128}
    for name, statistics in d["views"].items():
        assert sum(statistics["frame_fractions"].values()) == pytest.approx(1)
        if name.startswith("local_"):
            assert statistics["history_point_count"] == 0
            assert statistics["current_fraction"] == 1


def test_reference_local_history_leak_is_rejected():
    source = mixture().datasets[0]
    item, views, _ = spatial.generate_training_views(source, 1, step=100, seed_index=1)
    views["local_views"][0]["frame_id"][0] = 1
    with pytest.raises(ValueError, match="reference-only"):
        spatial.temporal_diagnostics(item, views, expected_sweeps=2, local_frame_policy="reference")


def test_temporal_read_with_missing_previous_sweep_cannot_silently_enter_study():
    source = mixture().datasets[1]
    item, views, _ = spatial.generate_training_views(source, 1, step=100, seed_index=7)
    with pytest.raises(ValueError, match="configured number"):
        spatial.temporal_diagnostics(item, views, expected_sweeps=2, local_frame_policy="reference")


@pytest.mark.parametrize("ages", [[0., -.05], [0., 0.], [0., np.inf], [.01, .05]])
def test_temporal_age_diagnostics_reject_bad_metadata(ages):
    source = mixture().datasets[0]
    item, views, _ = spatial.generate_training_views(source, 1, step=100, seed_index=1)
    item["meta"]["temporal"]["frame_ages_s"] = ages
    with pytest.raises(ValueError, match="ordered nonnegative"):
        spatial.temporal_diagnostics(item, views, expected_sweeps=2, local_frame_policy="reference")


def test_temporal_aggregate_uses_frame_weights_for_history_age_and_voxel_means():
    source = mixture().datasets[0]
    item, views, _ = spatial.generate_training_views(source, 1, step=100, seed_index=1)
    first = spatial.temporal_diagnostics(item, views, expected_sweeps=2, local_frame_policy="reference")
    second = deepcopy(first)
    second["sweep_ages_s"] = [0., .04]
    accumulator = spatial.TemporalAccumulator()
    accumulator.add(first, 1.)
    accumulator.add(second, 3.)
    result = accumulator.result()
    assert result["actual_sweeps_histogram"] == {"2": 2}
    assert result["weighted_actual_sweeps_histogram"] == {"2": 4.}
    assert result["history_age_min_s"] == .04
    assert result["history_age_max_s"] == .05
    assert result["history_age_mean_s"] == pytest.approx(.0425)
    assert result["mean_shared_current_points_per_frame"] == 128
    assert result["mean_shared_history_points_per_frame"] == 128
    assert result["shared_history_point_fraction"] == .5


def test_processing_fixed_cohort_emits_temporal_diagnostics_without_shifting_av2_indices(monkeypatch):
    data = mixture()
    sources, tasks, _ = spatial._prepare_sources(data, 3, 42, None,
                                                allow_temporal=True, cohort=cohort())
    stop = Event()
    monkeypatch.setattr(spatial, "_SOURCES", sources)
    monkeypatch.setattr(spatial, "_STOP", stop)
    monkeypatch.setattr(spatial, "_STEP", 100)
    records = [row for task in tasks for row in spatial._process_scene(task)]
    assert not stop.is_set()
    assert len(records) == 5 and not any("error" in row for row in records)
    for row in records:
        if row["source"] == "av2":
            index = data.datasets[1].sample_tokens.index(row["sample_token"])
            assert row["global_sample_index"] == 6+index
            assert row["temporal"]["sweeps_used"] == 1
        else:
            assert row["temporal"]["sweeps_used"] == 2
