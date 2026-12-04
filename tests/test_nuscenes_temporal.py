"""Reference-frame and temporal nuScenes input without touching legacy readers."""

import json
import pickle

import numpy as np
from PIL import Image
import pytest

from augmentation import GridSample
from datasets.nuscenes import NuScenesKeyframeReader
from datasets.nuscenes_temporal import NuScenesTemporalReader


def write_dataset(root, *, cross_scene=False, cyclic=False):
    metadata = root / "v1.0-mini"
    metadata.mkdir(parents=True)
    (root / "samples/LIDAR_TOP").mkdir(parents=True)
    (root / "sweeps/LIDAR_TOP").mkdir(parents=True)
    (root / "samples/CAM_FRONT").mkdir(parents=True)
    identity = {"translation": [0, 0, 0], "rotation": [1, 0, 0, 0]}
    tables = {
        "sensor": [{"token": "lidar", "channel": "LIDAR_TOP", "modality": "lidar"},
                   {"token": "camera", "channel": "CAM_FRONT", "modality": "camera"}],
        "calibrated_sensor": [
            {"token": "lc", "sensor_token": "lidar", "translation": [1, 0, 2], "rotation": [1, 0, 0, 0]},
            {"token": "cc", "sensor_token": "camera", "camera_intrinsic": [[1, 0, 3], [0, 1, 3], [0, 0, 1]], **identity},
        ],
        "sample": [{"token": "anchor", "scene_token": "scene"},
                   {"token": "other", "scene_token": "held-out-scene"}],
        "ego_pose": [], "sample_data": [],
    }
    count = 64
    # Distinct fixed world points: each native sweep sees the same geometry
    # from a different reference pose. Intensity identifies the native frame.
    world = np.column_stack((np.linspace(-.4, .4, count),
                             np.full(count, .2), np.full(count, 5))).astype(np.float32)
    expected_current = world - np.array([.3, 0, 0])
    paths = []
    for index in range(4):
        timestamp = 850_000 + index * 50_000
        translation = [.1 * index, 0, 0]
        pose = f"pose-{index}"
        tables["ego_pose"].append({"token": pose, "timestamp": timestamp,
                                    "translation": translation, "rotation": [1, 0, 0, 0]})
        native = world - np.array(translation) - np.array([1, 0, 2])
        raw = np.column_stack((native, np.full(count, 20 + index * 30), np.tile(np.arange(32), 2))).astype(np.float32)
        filename = f"{'samples' if index == 3 else 'sweeps'}/LIDAR_TOP/{index}.bin"
        raw.tofile(root / filename)
        paths.append(filename)
        previous = f"lidar-{index-1}" if index else ""
        if cyclic and index == 2:
            previous = "lidar-3"
        tables["sample_data"].append({
            "token": f"lidar-{index}", "sample_token": "other" if cross_scene and index == 1 else "anchor",
            "calibrated_sensor_token": "lc", "ego_pose_token": pose, "timestamp": timestamp,
            "filename": filename, "is_key_frame": index == 3, "prev": previous,
            "next": f"lidar-{index+1}" if index < 3 else "",
        })
    # Exposure at every sweep-start, plus a reference pose before the first
    # partial synthetic scan for the nominal acquisition-time estimator.
    for index in range(5):
        timestamp = 800_000 + index * 50_000
        token = f"camera-pose-{index}"
        tables["ego_pose"].append({"token": token, "timestamp": timestamp, **identity})
        image = np.zeros((7, 7, 3), dtype=np.uint8)
        image[..., 0] = 30 + index * 20
        image[..., 1] = np.arange(7)[None, :] * 20
        image[..., 2] = 100
        filename = f"samples/CAM_FRONT/{index}.png"
        Image.fromarray(image).save(root / filename)
        tables["sample_data"].append({"token": f"camera-{index}", "sample_token": "anchor",
            "calibrated_sensor_token": "cc", "ego_pose_token": token, "timestamp": timestamp,
            "filename": filename, "is_key_frame": False, "width": 7, "height": 7})
    for name, rows in tables.items():
        (metadata / f"{name}.json").write_text(json.dumps(rows))
    return expected_current, paths


@pytest.fixture
def temporal_root(tmp_path):
    root = tmp_path / "dataset"
    expected, paths = write_dataset(root)
    return root, expected, paths, tmp_path / "metadata-cache"


def reader(fixture, **options):
    root, _, _, cache = fixture
    return NuScenesTemporalReader(root, version="v1.0-mini", metadata_cache_dir=cache, **options)


def test_reference_ego_single_scan_applies_sensor_calibration_and_preserves_features(temporal_root):
    root, expected, _, _ = temporal_root
    temporal = reader(temporal_root)
    assert temporal.sample_tokens == ("anchor",)
    assert temporal._keyframes["anchor"].scene_token == "scene"
    assert temporal.feature_dim == 4 and len(temporal) == 1
    result = temporal.read("anchor")
    point = result["point"]
    np.testing.assert_allclose(point["coord"], expected, atol=1e-6)
    np.testing.assert_array_equal(point["origin_coord"], point["coord"])
    assert not np.shares_memory(point["coord"], point["origin_coord"])
    np.testing.assert_array_equal(point["feat"][:, :3], point["coord"])
    np.testing.assert_array_equal(point["feat"][:, 3:], point["strength"])
    np.testing.assert_array_equal(point["frame_id"], np.zeros(64))
    assert result["meta"]["coordinate_frame"] == "ego"
    assert result["meta"]["sweeps_used"] == 1


def test_current_and_three_previous_sweeps_share_reference_ego_and_unique_point_ids(temporal_root):
    _, expected, _, _ = temporal_root
    result = reader(temporal_root, sweeps=4).read("anchor")
    point, meta = result["point"], result["meta"]
    assert point["coord"].shape == (256, 3)
    for source in range(4):
        rows = point["frame_id"] == source
        np.testing.assert_allclose(point["coord"][rows], expected, atol=1e-6)
        np.testing.assert_allclose(point["strength"][rows], (110 - source * 30) / 255)
    np.testing.assert_array_equal(point["point_id"], np.arange(256))
    np.testing.assert_array_equal(point["offset"], [256])
    assert meta["sweeps_requested"] == meta["sweeps_used"] == 4
    assert meta["sweeps_actual"] == meta["temporal"]["frame_count"] == 4
    assert meta["temporal"]["frame_tokens"] == ["lidar-3", "lidar-2", "lidar-1", "lidar-0"]
    assert [frame["sample_data_token"] for frame in meta["sweep_frames"]] == ["lidar-3", "lidar-2", "lidar-1", "lidar-0"]
    assert [frame["age_s"] for frame in meta["sweep_frames"]] == [0, .05, .1, .15]


@pytest.mark.parametrize("age,expected_count", [(0, 1), (.049999, 1), (.05, 2), (.1, 3), (.15, 4), (1, 4)])
def test_age_limit_is_inclusive_and_never_repeats_boundary_frames(temporal_root, age, expected_count):
    result = reader(temporal_root, sweeps=8, max_sweep_age_s=age).read("anchor")
    assert result["meta"]["sweeps_used"] == expected_count
    assert len(result["point"]["coord"]) == expected_count * 64


def test_previous_chain_never_crosses_scene_boundaries_or_reads_held_out_files(tmp_path):
    root = tmp_path / "data"
    _, paths = write_dataset(root, cross_scene=True)
    # The first out-of-scene support sweep is not even read.
    (root / paths[1]).unlink()
    temporal = NuScenesTemporalReader(root, version="v1.0-mini", sweeps=4,
                                      metadata_cache_dir=tmp_path / "cache")
    assert temporal.read("anchor")["meta"]["sweeps_used"] == 2


def test_cyclic_previous_chain_fails_clearly(tmp_path):
    root = tmp_path / "data"
    write_dataset(root, cyclic=True)
    temporal = NuScenesTemporalReader(root, version="v1.0-mini", sweeps=4,
                                      metadata_cache_dir=tmp_path / "cache")
    with pytest.raises(ValueError, match="Cyclic"):
        temporal.read("anchor")


def test_single_lidar_mode_has_bitwise_native_reader_parity(temporal_root):
    root, _, _, _ = temporal_root
    actual = reader(temporal_root, coordinate_frame="lidar").read("anchor")
    legacy = NuScenesKeyframeReader(root, version="v1.0-mini").read("anchor")
    for key in legacy["point"]:
        np.testing.assert_array_equal(actual["point"][key], legacy["point"][key])
    assert actual["meta"]["coordinate_frame"] == "LIDAR_TOP"


def test_rgb_single_lidar_mode_retains_original_rows_colors_and_acquisition_times(temporal_root, tmp_path):
    root, _, _, cache = temporal_root
    rgb = {"enabled": True, "metadata_cache_dir": str(cache), "cache_dir": str(tmp_path / "rgb")}
    actual = reader(temporal_root, coordinate_frame="lidar", rgb=rgb).read("anchor")
    legacy = NuScenesKeyframeReader(root, version="v1.0-mini", rgb=rgb).read("anchor")
    for key in legacy["point"]:
        np.testing.assert_array_equal(actual["point"][key], legacy["point"][key])
    assert actual["point"]["feat"].shape[1] == 7
    assert actual["point"]["color_valid"].any()


def test_rgb_each_sweep_is_colored_before_alignment_and_pickle_reopens_index(temporal_root, tmp_path):
    _, expected, _, cache = temporal_root
    rgb = {"enabled": True, "metadata_cache_dir": str(cache), "cache_dir": str(tmp_path / "rgb")}
    temporal = reader(temporal_root, sweeps=4, rgb=rgb)
    result = temporal.read("anchor")
    assert len(result["meta"]["rgb_projection_sweeps"]) == 4
    assert result["point"]["point_timestamps_us"].dtype == np.int64
    for frame_id, frame in enumerate(result["meta"]["sweep_frames"]):
        rows = result["point"]["frame_id"] == frame_id
        native_meta = {key: frame[key] for key in ("sample_token", "sample_data_token", "scene_token", "timestamp_us", "lidar_path")}
        raw = np.fromfile(frame["lidar_path"], dtype=np.float32).reshape(-1, 5)
        native = temporal._metadata.colorize(raw, native_meta)
        np.testing.assert_array_equal(result["point"]["color"][rows], native["color"])
        np.testing.assert_array_equal(result["point"]["point_timestamps_us"][rows], native["point_timestamps_us"])
        np.testing.assert_allclose(result["point"]["coord"][rows], expected, atol=1e-6)
    restored = pickle.loads(pickle.dumps(temporal))
    assert restored._metadata._connection is None
    reread = restored.read("anchor")
    for key in result["point"]:
        np.testing.assert_array_equal(reread["point"][key], result["point"][key])
    np.testing.assert_array_equal(result["point"]["feat"][:, 4:], result["point"]["color"] / 255)


def test_grid_sampling_keeps_frame_and_point_identity_aligned(temporal_root):
    point = reader(temporal_root, sweeps=4).read("anchor")["point"]
    original = {key: value.copy() for key, value in point.items()}
    point["index_valid_keys"] = ["frame_id"]
    result = GridSample(.1)(point)
    selected = result["point_id"]
    for key in ("coord", "origin_coord", "strength", "feat", "frame_id"):
        np.testing.assert_array_equal(result[key], original[key][selected])
    assert len(result["coord"]) < len(original["coord"])


@pytest.mark.parametrize("options", [
    {"sweeps": 0}, {"sweeps": True}, {"sweeps": 1.5},
    {"max_sweep_age_s": -.1}, {"max_sweep_age_s": np.nan},
    {"max_sweep_age_s": True}, {"coordinate_frame": "world"},
])
def test_invalid_temporal_options_fail_before_io(tmp_path, options):
    with pytest.raises(ValueError):
        NuScenesTemporalReader(tmp_path / "absent", **options)


def test_unknown_anchor_is_not_treated_as_an_arbitrary_support_sweep(temporal_root):
    with pytest.raises(KeyError, match="keyframe"):
        reader(temporal_root).read("lidar-1")
