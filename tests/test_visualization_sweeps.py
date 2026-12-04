"""Sweep comparison geometry, source identity and opt-in feature preservation."""

import json
from pathlib import Path
from threading import Thread, get_ident

import numpy as np
import pytest

from datasets.nuscenes import NuScenesKeyframeReader
from datasets.nuscenes_rgb import NuScenesRGBProjector
from visualization.sweeps import SweepReader


@pytest.fixture
def sweep_dataset(tmp_path):
    root = tmp_path / "data"
    metadata = root / "v1.0-mini"
    metadata.mkdir(parents=True)
    (root / "samples/LIDAR_TOP").mkdir(parents=True)
    (root / "sweeps/LIDAR_TOP").mkdir(parents=True)
    identity = [1, 0, 0, 0]
    quarter = [np.sqrt(.5), 0, 0, np.sqrt(.5)]
    raw = {}
    data = []
    poses = []
    for index in range(4):
        token = f"lidar-{index}"
        path = f"{'samples' if index == 0 else 'sweeps'}/LIDAR_TOP/{index}.bin"
        points = np.array([[1, 2, 3, 64 + index, 0], [0, 0, 0, 255, 1]], dtype=np.float32)
        points.tofile(root / path)
        raw[token] = points
        data.append({
            "token": token, "sample_token": "sample", "calibrated_sensor_token": "lc0" if index == 0 else "lc1",
            "ego_pose_token": f"pose-{index}", "timestamp": 1_000_000 - index * 50_000,
            "filename": path, "is_key_frame": index == 0,
            "prev": f"lidar-{index + 1}" if index < 3 else "", "next": f"lidar-{index - 1}" if index else "",
        })
        poses.append({
            "token": f"pose-{index}", "timestamp": 1_000_000 - index * 50_000,
            "translation": [10 - index, index, 0], "rotation": quarter if index == 0 else identity,
        })
    tables = {
        "sensor": [{"token": "lidar", "channel": "LIDAR_TOP", "modality": "lidar"},
                   {"token": "camera", "channel": "CAM_FRONT", "modality": "camera"}],
        "calibrated_sensor": [
            {"token": "lc0", "sensor_token": "lidar", "translation": [1, 0, 0], "rotation": identity},
            {"token": "lc1", "sensor_token": "lidar", "translation": [.5, .25, 0], "rotation": quarter},
            {"token": "cc", "sensor_token": "camera", "translation": [0, 0, 0], "rotation": identity},
        ],
        "sample": [{"token": "sample", "scene_token": "scene"}],
        "sample_data": data,
        "ego_pose": poses,
    }
    for name, records in tables.items():
        (metadata / f"{name}.json").write_text(json.dumps(records))
    return root, tables, raw


def write_table(root, name, records):
    (root / "v1.0-mini" / f"{name}.json").write_text(json.dumps(records))


def test_single_sweep_is_exact_delegation_and_needs_no_metadata():
    item = {"point": {"feat": object()}, "meta": {"old": "unchanged"}}
    class Reader:
        def read(self, token):
            assert token == "sample"
            return item
    assert SweepReader(Reader()).read("sample", sweeps=1) is item
    assert item == {"point": {"feat": item["point"]["feat"]}, "meta": {"old": "unchanged"}}


@pytest.mark.parametrize("invalid", [0, 2, 3, 5, -1, True, False, 4., "4", None])
def test_sweep_count_is_only_one_or_four(invalid):
    with pytest.raises(ValueError, match="1 or 4"):
        SweepReader(object()).read("sample", sweeps=invalid)


def test_rigid_alignment_uses_each_sweep_end_pose_once_and_keeps_current_exact(sweep_dataset):
    root, _, raw = sweep_dataset
    reader = NuScenesKeyframeReader(root)
    original = reader.read("sample")
    item = SweepReader(reader).read("sample", sweeps=4)
    point, meta = item["point"], item["meta"]
    np.testing.assert_array_equal(point["coord"][:2], original["point"]["coord"])
    # Current world-from-lidar: rotation +90deg, translation [10,1,0].
    # Previous: rotation +90deg, translation [10-i+.5, i+.25,0].
    # The relative rotations cancel; current-from-previous translation below
    # includes BOTH calibration lever arms and the changing recorded ego pose.
    expected = [raw["lidar-0"][:, :3]]
    for index in range(1, 4):
        expected.append(raw[f"lidar-{index}"][:, :3] + [index - .75, index - .5, 0])
    np.testing.assert_allclose(point["coord"], np.concatenate(expected), atol=1e-6)
    np.testing.assert_array_equal(point["origin_coord"], point["coord"])
    assert not np.shares_memory(point["origin_coord"], point["coord"])
    np.testing.assert_array_equal(point["point_id"], np.arange(8))
    np.testing.assert_array_equal(point["source_point_id"], [0, 1] * 4)
    np.testing.assert_array_equal(point["sweep_index"], np.repeat(np.arange(4), 2))
    np.testing.assert_allclose(point["time_lag_s"], np.repeat([0, .05, .1, .15], 2))
    np.testing.assert_array_equal(point["feat"][:, :3], point["coord"])
    np.testing.assert_array_equal(point["feat"][:, 3:4], point["strength"])
    assert point["feat"].shape == (8, 4)
    assert point["offset"].tolist() == [8]
    assert all(value.flags.c_contiguous for value in point.values())
    assert meta["sweeps_requested"] == meta["sweeps_used"] == 4
    assert [r["sample_data_token"] for r in meta["source_sweeps"]] == [f"lidar-{i}" for i in range(4)]
    assert [r["time_lag_s"] for r in meta["source_sweeps"]] == [0, .05, .1, .15]
    assert "sweep_warning" not in meta


def test_scene_start_reports_actual_count_without_repeating_a_sweep(sweep_dataset):
    root, tables, _ = sweep_dataset
    tables["sample_data"][1]["prev"] = ""
    write_table(root, "sample_data", tables["sample_data"])
    item = SweepReader(NuScenesKeyframeReader(root)).read("sample", sweeps=4)
    assert item["meta"]["sweeps_requested"] == 4
    assert item["meta"]["sweeps_used"] == 2
    assert "start of this scene" in item["meta"]["sweep_warning"]
    assert len(item["point"]["coord"]) == 4


def test_cross_scene_link_stops_before_foreign_points(sweep_dataset):
    root, tables, _ = sweep_dataset
    tables["sample"].append({"token": "other", "scene_token": "other-scene"})
    tables["sample_data"][2]["sample_token"] = "other"
    for table in ("sample", "sample_data"):
        write_table(root, table, tables[table])
    item = SweepReader(NuScenesKeyframeReader(root)).read("sample", sweeps=4)
    assert item["meta"]["sweeps_used"] == 2
    assert "scene boundary" in item["meta"]["sweep_warning"]


@pytest.mark.parametrize("invalid", ["cycle", "missing-record", "not-lidar", "time-order", "missing-pose", "missing-calibration"])
def test_invalid_sweep_metadata_is_explicit(sweep_dataset, invalid):
    root, tables, _ = sweep_dataset
    if invalid == "cycle":
        tables["sample_data"][1]["prev"] = "lidar-0"
        match = "Cycle"
    elif invalid == "missing-record":
        tables["sample_data"][1]["prev"] = "missing"
        match = "Missing metadata"
    elif invalid == "not-lidar":
        tables["sample_data"][1]["calibrated_sensor_token"] = "cc"
        match = "not a LIDAR_TOP"
    elif invalid == "time-order":
        tables["sample_data"][1]["timestamp"] = 1_000_000
        match = "decrease strictly"
    elif invalid == "missing-pose":
        tables["ego_pose"] = tables["ego_pose"][:-1]
        match = "Missing ego poses"
    else:
        tables["sample_data"][1]["calibrated_sensor_token"] = "unknown"
        match = "Missing calibration"
    for name in ("sample_data", "ego_pose"):
        write_table(root, name, tables[name])
    with pytest.raises(ValueError, match=match):
        SweepReader(NuScenesKeyframeReader(root)).read("sample", sweeps=4)


def test_missing_previous_file_does_not_silently_change_the_requested_comparison(sweep_dataset):
    root, _, _ = sweep_dataset
    (root / "sweeps/LIDAR_TOP/2.bin").unlink()
    with pytest.raises(FileNotFoundError, match="lidar-2.*current sweep only"):
        SweepReader(NuScenesKeyframeReader(root)).read("sample", sweeps=4)


def test_geometry_only_can_reuse_existing_index_without_rgb_or_json_rescan(sweep_dataset, tmp_path, monkeypatch):
    from visualization import sweeps as module
    root, _, _ = sweep_dataset
    index = tmp_path / "index"
    projector = NuScenesRGBProjector(root, "v1.0-mini", metadata_cache_dir=index)
    projector._db()
    projector.close()
    reader = NuScenesKeyframeReader(root)
    monkeypatch.setattr(module, "iter_json_records", lambda *args: pytest.fail("existing metadata index was not reused"))
    item = SweepReader(reader, metadata_cache_dir=index).read("sample", sweeps=4)
    assert len(item["point"]["coord"]) == 8
    assert item["point"]["feat"].shape[1] == 4
    assert "color" not in item["point"]


def test_rgb_is_projected_per_original_source_before_alignment_and_keeps_rows(sweep_dataset):
    root, _, raw = sweep_dataset
    reader = NuScenesKeyframeReader(root, rgb=True)
    called = []
    class Projector:
        def _db(self):
            return None
        def colorize(self, points, meta):
            token = meta["sample_data_token"]
            np.testing.assert_array_equal(points, raw[token])
            assert Path(meta["lidar_path"]).is_file()
            called.append(token)
            index = int(token[-1])
            return {"color": np.array([[255, index, 0], [0, 0, 0]], dtype=np.float32),
                    "color_valid": np.array([True, False]),
                    "point_timestamps_us": np.array([meta["timestamp_us"] - 10, meta["timestamp_us"]]),
                    "provenance": {"source": token}}
    wrapper = SweepReader(reader)
    wrapper._local.projector = Projector()
    item = wrapper.read("sample", sweeps=4)
    assert called == [f"lidar-{i}" for i in range(4)]
    point = item["point"]
    assert point["feat"].shape == (8, 7)
    np.testing.assert_array_equal(point["feat"][:, 4:], point["color"] / 255)
    np.testing.assert_array_equal(point["color_valid"], [True, False] * 4)
    np.testing.assert_array_equal(point["point_timestamps_us"], [999990, 1000000, 949990, 950000, 899990, 900000, 849990, 850000])
    assert [s["rgb_projection"]["source"] for s in item["meta"]["source_sweeps"]] == called


def test_four_sweep_projector_is_thread_local(sweep_dataset, monkeypatch):
    from visualization import sweeps as module
    root, _, _ = sweep_dataset
    created = []
    class Projector:
        def __init__(self, *args, **kwargs):
            self.thread = get_ident()
            created.append(self)
        def _db(self):
            assert self.thread == get_ident()
            return None
        def colorize(self, raw, meta):
            assert self.thread == get_ident()
            return {"color": np.zeros((len(raw), 3), dtype=np.float32),
                    "color_valid": np.zeros(len(raw), dtype=bool),
                    "point_timestamps_us": np.full(len(raw), meta["timestamp_us"], dtype=np.int64),
                    "provenance": {}}
    monkeypatch.setattr(module, "NuScenesRGBProjector", Projector)
    wrapper = SweepReader(NuScenesKeyframeReader(root, rgb=True))
    result = []
    thread = Thread(target=lambda: result.append(wrapper.read("sample", sweeps=4)))
    thread.start(); thread.join(timeout=5)
    assert not thread.is_alive() and len(result) == 1
    assert wrapper.read("sample", sweeps=4)["meta"]["sweeps_used"] == 4
    assert len(created) == 2
    assert created[0].thread != created[1].thread
