"""Native AV2 timing, camera geometry, split safety and aligned sweep inputs."""

from copy import deepcopy
import os
import pickle
from pathlib import Path
import shutil

import numpy as np
import pytest
from PIL import Image

pa = pytest.importorskip("pyarrow")
from pyarrow.feather import read_table, write_feather

from datasets.av2 import AV2Reader, AV2_RING_CAMERAS, read_av2_feather


def pose_row(timestamp, tx=0.0):
    return {"timestamp_ns": int(timestamp), "qw": 1., "qx": 0., "qy": 0., "qz": 0.,
            "tx_m": float(tx), "ty_m": 0., "tz_m": 0.}


def write_scan(path, coord, offsets=None, intensity=None):
    coord = np.asarray(coord, dtype=np.float16)
    count = len(coord)
    table = pa.table({"x": pa.array(coord[:, 0]), "y": pa.array(coord[:, 1]),
                      "z": pa.array(coord[:, 2]),
                      "intensity": pa.array(np.arange(count, dtype=np.uint8) if intensity is None else intensity),
                      "laser_number": pa.array(np.arange(count, dtype=np.uint8) % 64),
                      "offset_ns": pa.array(np.zeros(count, dtype=np.int32) if offsets is None else offsets)})
    write_feather(table, path)


def write_log(root, split, name, *, frames=3, tx_rate=0.0, camera_tx=0.0,
              point_factory=None, gradient=False, camera_names=AV2_RING_CAMERAS):
    directory = root / split / name
    lidar_dir = directory / "sensors/lidar"
    camera_dirs = [directory / "sensors/cameras" / name for name in camera_names]
    calibration = directory / "calibration"
    for path in (lidar_dir, *camera_dirs, calibration):
        path.mkdir(parents=True, exist_ok=True)
    start = 1_000_000_000
    poses = []
    for index in range(frames * 2):
        timestamp = start + index * 50_000_000
        poses.append(pose_row(timestamp, tx_rate * index * .05))
        image = np.zeros((8, 8, 3), dtype=np.uint8)
        image[:, :, 0] = np.arange(8)[None, :] * 20 if gradient else 10 + index * 20
        image[:, :, 1] = 20 + index * 20
        image[:, :, 2] = 30
        for camera_dir in camera_dirs:
            Image.fromarray(image).save(camera_dir / f"{timestamp}.png")
    write_feather(pa.Table.from_pylist(poses), directory / "city_SE3_egovehicle.feather")
    camera_pose = pose_row(0, camera_tx)
    camera_pose.pop("timestamp_ns")
    write_feather(pa.Table.from_pylist([dict(sensor_name=name, **camera_pose) for name in camera_names]),
                  calibration / "egovehicle_SE3_sensor.feather")
    write_feather(pa.Table.from_pylist([{
        "sensor_name": name, "fx_px": 2., "fy_px": 2., "cx_px": 4., "cy_px": 4.,
        "width_px": 8, "height_px": 8,
    } for name in camera_names]), calibration / "intrinsics.feather")
    for index in range(frames):
        timestamp = start + index * 100_000_000
        xyz = [[0, 0, 2], [0, 0, 2], [0, 0, -2]] if point_factory is None else point_factory(index)
        offsets = np.array([0, 50_000_000, 0], dtype=np.int32) if len(xyz) == 3 else None
        write_scan(lidar_dir / f"{timestamp}.feather", xyz, offsets)
    return directory


@pytest.fixture
def native(tmp_path):
    write_log(tmp_path, "train", "log-a")
    write_log(tmp_path, "train", "log-b")
    write_log(tmp_path, "val", "held-out")
    return tmp_path


def test_native_schema_and_seven_channel_normalization(native):
    reader = AV2Reader(native, rgb=True)
    assert len(reader) == 6 and reader.feature_dim == 7
    assert reader.sample_tokens == tuple(f"{log}/{stamp}" for log in ("log-a", "log-b")
                                         for stamp in (1000000000, 1100000000, 1200000000))
    sample = reader.read(reader.sample_tokens[0])
    point = sample["point"]
    assert point["coord"].dtype == point["origin_coord"].dtype == np.float32
    assert not np.shares_memory(point["coord"], point["origin_coord"])
    np.testing.assert_array_equal(point["feat"][:, :3], point["coord"])
    np.testing.assert_array_equal(point["feat"][:, 3:4], point["strength"])
    np.testing.assert_array_equal(point["feat"][:, 4:], point["color"] / 255)
    np.testing.assert_array_equal(point["point_timestamps_ns"], [1000000000, 1050000000, 1000000000])
    np.testing.assert_array_equal(point["color"], [[10, 20, 30], [30, 40, 30], [0, 0, 0]])
    np.testing.assert_array_equal(point["color_valid"], [True, True, False])
    np.testing.assert_array_equal(point["frame_id"], [0, 0, 0])
    assert sample["meta"]["source"] == "av2"
    assert sample["meta"]["split"] == "train"
    assert sample["meta"]["coordinate_frame"] == "ego"
    assert sample["meta"]["rgb_projection"]["point_times"] == "recorded_offset_ns"
    assert sample["meta"]["rgb_projection"]["cameras"] == list(AV2_RING_CAMERAS)


def test_recorded_times_choose_exposure_without_double_deskew(tmp_path):
    write_log(tmp_path, "train", "moving", tx_rate=10., gradient=True)
    reader = AV2Reader(tmp_path, rgb=True)
    point = reader.read("moving/1100000000")["point"]
    # Native reference-ego x=0 -> city x=1; later camera is at city x=1.5.
    # Correct u=3.5 gives bilinear red=70. Applying acquisition pose to the
    # already-compensated point would incorrectly give u=4/red=80.
    np.testing.assert_allclose(point["color"][1], [70, 80, 30], atol=1e-5)
    np.testing.assert_allclose(point["color"][0], [80, 60, 30], atol=1e-5)
    np.testing.assert_array_equal(point["coord"], [[0, 0, 2], [0, 0, 2], [0, 0, -2]])


def test_signed_native_offsets_preserve_points_and_choose_earlier_exposure(tmp_path):
    directory = write_log(tmp_path, "train", "signed", tx_rate=10., gradient=True)
    path = directory / "sensors/lidar/1100000000.feather"
    offsets = np.array([-50_000_000, 0, 50_000_000], dtype=np.int32)
    coord = np.array([[0, 0, 2]] * 3, dtype=np.float32)
    write_scan(path, coord, offsets)
    raw = read_av2_feather(path)
    np.testing.assert_array_equal(raw["offset_ns"], offsets.astype(np.int64))
    assert raw["offset_ns"].dtype == np.int64
    point = AV2Reader(tmp_path, rgb=True).read("signed/1100000000")["point"]
    np.testing.assert_array_equal(point["point_timestamps_ns"], [1050000000, 1100000000, 1150000000])
    np.testing.assert_array_equal(point["coord"], coord)
    # Native reference-ego points are already deskewed at t=1.1s. The camera
    # moves between exposures; preserve that one reference world position.
    np.testing.assert_allclose(point["color"], [[90, 40, 30], [80, 60, 30], [70, 80, 30]], atol=1e-5)
    assert point["color_valid"].all()


@pytest.mark.parametrize("offset, error", [
    (-1_000_000_001, "must be nonnegative"),
    (np.iinfo(np.int64).min, "must be nonnegative"),
    (np.iinfo(np.int64).max, "overflows int64"),
])
def test_signed_offsets_reject_invalid_derived_acquisition_timestamps(tmp_path, offset, error):
    directory = tmp_path / "train/bounds/sensors/lidar"
    directory.mkdir(parents=True)
    write_scan(directory / "1000000000.feather", [[1, 2, 3]], np.array([offset], dtype=np.int64))
    with pytest.raises(ValueError, match=error):
        AV2Reader(tmp_path).read("bounds/1000000000")


@pytest.mark.parametrize("timestamp", [0, np.iinfo(np.int64).max])
def test_signed_offsets_allow_exact_acquisition_timestamp_bounds(tmp_path, timestamp):
    directory = tmp_path / "train/bounds/sensors/lidar"
    directory.mkdir(parents=True)
    offset = int(timestamp) - 1_000_000_000
    write_scan(directory / "1000000000.feather", [[1, 2, 3]], np.array([offset], dtype=np.int64))
    point = AV2Reader(tmp_path).read("bounds/1000000000")["point"]
    np.testing.assert_array_equal(point["point_timestamps_ns"], np.array([timestamp], dtype=np.int64))


def test_native_uint64_offsets_cannot_wrap_when_converted_to_int64(tmp_path):
    path = tmp_path / "1000000000.feather"
    write_scan(path, [[1, 2, 3]], np.array([2**63], dtype=np.uint64))
    with pytest.raises(ValueError, match="representable as int64"):
        read_av2_feather(path)


def test_camera_extrinsics_are_applied_before_bilinear_sampling(tmp_path):
    write_log(tmp_path, "train", "mounted", camera_tx=1., gradient=True)
    point = AV2Reader(tmp_path, rgb=True).read("mounted/1000000000")["point"]
    # Camera one meter right of reference: x_cam=-1,z=2 -> u=3.
    np.testing.assert_allclose(point["color"][0], [60, 20, 30], atol=1e-5)


def test_time_rejection_and_missing_colors_are_black(native):
    reader = AV2Reader(native, rgb={"max_time_delta_us": 0})
    scan = native / "train/log-a/sensors/lidar/1000000000.feather"
    write_scan(scan, [[0, 0, 2], [0, 0, 2]], np.array([1_000, 10_000_000], dtype=np.int32))
    point = reader.read("log-a/1000000000")["point"]
    assert not point["color_valid"].any()
    assert np.count_nonzero(point["color"]) == np.count_nonzero(point["feat"][:, 4:]) == 0


def test_scan_without_rgb_does_not_require_camera_pose_or_annotations(tmp_path):
    directory = tmp_path / "train/raw-only/sensors/lidar"
    directory.mkdir(parents=True)
    write_scan(directory / "1000000000.feather", [[1, 2, 3]], intensity=np.array([255], dtype=np.uint8))
    reader = AV2Reader(tmp_path)
    assert reader.feature_dim == 4
    point = reader.read(reader.sample_tokens[0])["point"]
    np.testing.assert_array_equal(point["feat"], [[1, 2, 3, 1]])
    assert "color" not in point


def test_sweep_alignment_retains_anchor_frame_and_native_row_attributes(tmp_path):
    def static_world_point(index):
        return [[2-index, 0, 2]] * (index + 1)
    write_log(tmp_path, "train", "sequence", tx_rate=10., point_factory=static_world_point)
    write_log(tmp_path, "train", "other", tx_rate=0.)
    reader = AV2Reader(tmp_path, sweeps=4, max_sweep_age_s=.3, rgb=True)
    sample = reader.read("sequence/1200000000")
    point = sample["point"]
    np.testing.assert_array_equal(point["coord"], np.tile([0., 0., 2.], (6, 1)))
    np.testing.assert_array_equal(point["origin_coord"], point["coord"])
    np.testing.assert_array_equal(point["frame_id"], [0, 0, 0, 1, 1, 2])
    np.testing.assert_array_equal(point["point_id"], np.arange(6))
    np.testing.assert_array_equal(point["offset"], [6])
    assert sample["meta"]["sweeps_used"] == 3
    assert sample["meta"]["sweep_tokens"] == ["sequence/1200000000", "sequence/1100000000", "sequence/1000000000"]
    assert sample["meta"]["sweep_point_counts"] == [3, 2, 1]
    assert all(value.startswith("sequence/") for value in sample["meta"]["sweep_tokens"])
    # Color before aggregation: each sweep retains its own recorded image.
    np.testing.assert_array_equal(point["color"][:, 0], [90, 110, 90, 50, 50, 10])
    assert AV2Reader(tmp_path, sweeps=4, max_sweep_age_s=.15).read("sequence/1200000000")["meta"]["sweeps_used"] == 2
    assert reader.read("sequence/1000000000")["meta"]["sweeps_used"] == 1


def test_split_roots_selection_and_anchor_limits_do_not_leak(native):
    assert len(AV2Reader(native / "train")) == 6
    assert len(AV2Reader(native, split="val")) == 3
    limited = AV2Reader(native, log_ids=["log-b"], max_samples=2)
    assert limited.sample_tokens == ("log-b/1000000000", "log-b/1100000000")
    with pytest.raises(KeyError):
        limited.read("log-b/1200000000")
    with pytest.raises(KeyError):
        AV2Reader(native).read("held-out/1000000000")
    with pytest.raises(ValueError, match="absent from split"):
        AV2Reader(native, log_ids=["held-out"])
    with pytest.raises(ValueError, match="requested official"):
        AV2Reader(native / "train", split="val")


def test_sweep_alignment_applies_reference_rotation(tmp_path):
    directory = write_log(tmp_path, "train", "turn", frames=2,
                          point_factory=lambda index: [[1, 0, 2]] if index == 0 else [[0, -1, 2]])
    poses_path = directory / "city_SE3_egovehicle.feather"
    poses = read_table(poses_path).to_pylist()
    for row in poses:
        if row["timestamp_ns"] >= 1100000000:
            row["qw"] = row["qz"] = float(np.sqrt(.5))
    write_feather(pa.Table.from_pylist(poses), poses_path)
    point = AV2Reader(tmp_path, sweeps=2).read("turn/1100000000")["point"]
    np.testing.assert_allclose(point["coord"], [[0, -1, 2], [0, -1, 2]], atol=1e-6)
    np.testing.assert_array_equal(point["frame_id"], [0, 1])


def test_atomic_rgb_cache_reuses_rows_and_rebuilds_corruption_or_changed_images(native, tmp_path, monkeypatch):
    import datasets.av2 as module
    cache = tmp_path / "rgb-cache"
    reader = AV2Reader(native, rgb={"cache_dir": str(cache)})
    first = reader.read("log-a/1000000000")
    assert not first["meta"]["rgb_projection"]["cache_hit"]
    real_project = module.project_camera_rgb
    monkeypatch.setattr(module, "project_camera_rgb", lambda *a, **k: pytest.fail("valid cache should skip projection"))
    second = reader.read("log-a/1000000000")
    assert second["meta"]["rgb_projection"]["cache_hit"]
    np.testing.assert_array_equal(second["point"]["color"], first["point"]["color"])
    monkeypatch.setattr(module, "project_camera_rgb", real_project)
    image = native / "train/log-a/sensors/cameras/ring_front_center/1000000000.png"
    before_mtime = image.stat().st_mtime_ns
    Image.fromarray(np.full((8, 8, 3), [150, 100, 50], dtype=np.uint8)).save(image)
    os.utime(image, ns=(before_mtime + 1000000, before_mtime + 1000000))
    changed = reader.read("log-a/1000000000")
    assert not changed["meta"]["rgb_projection"]["cache_hit"]
    np.testing.assert_array_equal(changed["point"]["color"][0], [150, 100, 50])
    files = list(cache.rglob("*.npz"))
    assert len(files) == 1
    files[0].write_bytes(b"corrupt incomplete cache")
    rebuilt = reader.read("log-a/1000000000")
    assert not rebuilt["meta"]["rgb_projection"]["cache_hit"]
    assert not list(cache.rglob("*.tmp"))
    np.testing.assert_array_equal(rebuilt["point"]["color"], changed["point"]["color"])


def test_reader_pickle_drops_runtime_caches_and_reopens_files(native):
    reader = AV2Reader(native, rgb=True)
    before = reader.read("log-a/1000000000")
    assert reader._metadata_cache and reader._image_cache
    restored = pickle.loads(pickle.dumps(reader))
    assert not restored._metadata_cache and not restored._image_cache
    after = restored.read("log-a/1000000000")
    for key in before["point"]:
        np.testing.assert_array_equal(before["point"][key], after["point"][key])


def test_rgb_cache_keys_projection_options_and_native_row_order(native, tmp_path):
    options = {"cache_dir": str(tmp_path / "rgb-cache")}
    first_reader = AV2Reader(native, rgb=options)
    first = first_reader.read("log-a/1000000000")
    assert first_reader.read("log-a/1000000000")["meta"]["rgb_projection"]["cache_hit"]
    changed_options = AV2Reader(native, rgb=dict(options, max_time_delta_us=0))
    assert not changed_options.read("log-a/1000000000")["meta"]["rgb_projection"]["cache_hit"]
    scan = native / "train/log-a/sensors/lidar/1000000000.feather"
    table = read_table(scan)
    write_feather(table.take(pa.array([1, 0, 2])), scan)
    reordered = changed_options.read("log-a/1000000000")
    assert not reordered["meta"]["rgb_projection"]["cache_hit"]
    np.testing.assert_array_equal(reordered["point"]["color"], first["point"]["color"][[1, 0, 2]])


def test_default_ring_projection_does_not_inspect_stereo_images_or_extrinsics(tmp_path):
    stereo = ("stereo_front_left", "stereo_front_right")
    directory = write_log(tmp_path, "train", "ring-only", camera_names=AV2_RING_CAMERAS + stereo)
    # Their calibration rows are present in an ordinary AV2 calibration file,
    # but neither broken stereo poses nor absent stereo images may affect the
    # ring-only projection.
    extrinsic = directory / "calibration/egovehicle_SE3_sensor.feather"
    rows = read_table(extrinsic).to_pylist()
    for row in rows:
        if row["sensor_name"] in stereo:
            row["qw"] = row["qx"] = row["qy"] = row["qz"] = 0.
            shutil.rmtree(directory / "sensors/cameras" / row["sensor_name"])
    write_feather(pa.Table.from_pylist(rows), extrinsic)
    reader = AV2Reader(tmp_path, rgb=True)
    sample = reader.read("ring-only/1000000000")
    np.testing.assert_array_equal(sample["point"]["color"], [[10, 20, 30], [30, 40, 30], [0, 0, 0]])
    assert tuple(reader._metadata("ring-only")[1]) == AV2_RING_CAMERAS
    assert all("/ring_" in str(path) for path in reader._image_cache)


def test_stereo_colors_require_explicit_selection(tmp_path):
    stereo = "stereo_front_left"
    directory = write_log(tmp_path, "train", "stereo-test", camera_names=AV2_RING_CAMERAS + (stereo,))
    extrinsic = directory / "calibration/egovehicle_SE3_sensor.feather"
    rows = read_table(extrinsic).to_pylist()
    for row in rows:
        if row["sensor_name"] in AV2_RING_CAMERAS:
            row["qw"], row["qy"] = 0., 1.  # Ring optical axes face away from +z points.
    write_feather(pa.Table.from_pylist(rows), extrinsic)
    image = directory / f"sensors/cameras/{stereo}/1000000000.png"
    Image.fromarray(np.full((8, 8, 3), [200, 100, 50], dtype=np.uint8)).save(image)
    default = AV2Reader(tmp_path, rgb=True).read("stereo-test/1000000000")["point"]
    np.testing.assert_array_equal(default["color_valid"][:2], [False, False])
    assert np.count_nonzero(default["color"][:2]) == 0
    explicit = AV2Reader(tmp_path, rgb={"cameras": [stereo]}).read("stereo-test/1000000000")
    np.testing.assert_array_equal(explicit["point"]["color"][0], [200, 100, 50])
    assert explicit["point"]["color_valid"][0]
    assert explicit["meta"]["rgb_projection"]["cameras"] == [stereo]


def test_cache_camera_selection_is_canonical_and_separate_from_old_nine_camera_cache(native, tmp_path):
    import datasets.av2 as module
    cache = tmp_path / "rgb-cache"
    old_namespace = module._digest([str(native.resolve()), "train"])[:16]
    old_file = cache / old_namespace / "log-a/1000000000.npz"
    old_file.parent.mkdir(parents=True)
    np.savez_compressed(old_file, color=np.full((3, 3), 255, dtype=np.float32),
                        color_valid=np.ones(3, dtype=bool), signature="legacy-v1-nine-camera")
    old_contents = old_file.read_bytes()
    options = {"cache_dir": str(cache)}
    default = AV2Reader(native, rgb=options)
    first = default.read("log-a/1000000000")
    assert not first["meta"]["rgb_projection"]["cache_hit"]
    np.testing.assert_array_equal(first["point"]["color"][0], [10, 20, 30])
    reordered = AV2Reader(native, rgb=dict(options, cameras=list(reversed(AV2_RING_CAMERAS))))
    assert reordered.read("log-a/1000000000")["meta"]["rgb_projection"]["cache_hit"]
    subset = AV2Reader(native, rgb=dict(options, cameras=["ring_front_center"]))
    assert not subset.read("log-a/1000000000")["meta"]["rgb_projection"]["cache_hit"]
    assert subset.read("log-a/1000000000")["meta"]["rgb_projection"]["cache_hit"]
    assert default.read("log-a/1000000000")["meta"]["rgb_projection"]["cache_hit"]
    assert old_file.read_bytes() == old_contents
    assert len(list(cache.rglob("*.npz"))) == 3


def test_selected_camera_missing_from_calibration_is_reported(tmp_path):
    write_log(tmp_path, "train", "partial", camera_names=("ring_front_center",))
    subset = AV2Reader(tmp_path, rgb={"cameras": ["ring_front_center"]})
    assert subset.read("partial/1000000000")["point"]["color_valid"].any()
    with pytest.raises(ValueError, match="Selected AV2 camera lacks intrinsics: ring_front_left"):
        AV2Reader(tmp_path, rgb=True).read("partial/1000000000")


@pytest.mark.parametrize("options", [
    {"split": "all"}, {"sweeps": 0}, {"sweeps": True}, {"max_sweep_age_s": -1},
    {"max_sweep_age_s": float("inf")}, {"max_samples": 0}, {"log_ids": []}, {"log_ids": "log-a"},
    {"rgb": {"unexpected": 1}}, {"rgb": {"enabled": 1}},
    {"rgb": {"max_time_delta_us": -1}}, {"rgb": {"occlusion_tolerance_m": float("nan")}},
    {"rgb": {"cameras": []}}, {"rgb": {"cameras": "ring_front_center"}},
    {"rgb": {"cameras": ["ring_front_center", "ring_front_center"]}},
    {"rgb": {"cameras": ["not_an_av2_camera"]}}, {"rgb": {"cameras": [42]}},
    {"rgb": {"cameras": None}}, {"rgb": {"cameras": True}},
])
def test_invalid_options_are_rejected(native, options):
    with pytest.raises(ValueError):
        AV2Reader(native, **options)


@pytest.mark.parametrize("kind", ["empty", "nan", "null", "intensity", "offset"])
def test_malformed_native_sensor_rows_are_rejected(native, kind):
    path = native / "train/log-a/sensors/lidar/1000000000.feather"
    if kind == "empty":
        table = read_table(path).slice(0, 0)
    else:
        rows = read_table(path).to_pylist()
        if kind == "nan": rows[0]["x"] = float("nan")
        elif kind == "null": rows[0]["x"] = None
        elif kind == "intensity": rows[0]["intensity"] = 256
        elif kind == "offset": rows[0]["offset_ns"] = 1.5
        table = pa.Table.from_pylist(rows)
    write_feather(table, path)
    with pytest.raises(ValueError):
        read_av2_feather(path)


def test_missing_support_pose_is_an_error_not_an_unaligned_aggregate(native):
    path = native / "train/log-a/city_SE3_egovehicle.feather"
    rows = [row for row in read_table(path).to_pylist() if row["timestamp_ns"] != 1100000000]
    write_feather(pa.Table.from_pylist(rows), path)
    with pytest.raises(ValueError, match="sweep/reference pose"):
        AV2Reader(native, sweeps=3).read("log-a/1200000000")
