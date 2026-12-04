"""End-to-end synthetic metadata tests for standalone nuScenes RGB projection."""
import json
import hashlib
import logging
import pickle
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from datasets.nuscenes_rgb import NuScenesRGBProjector


@pytest.fixture
def rgb_dataset(tmp_path):
    root = tmp_path / "data"
    metadata = root / "v1.0-mini"
    metadata.mkdir(parents=True)
    (root / "samples/LIDAR_TOP").mkdir(parents=True)
    (root / "sweeps/CAM_FRONT").mkdir(parents=True)
    (root / "samples/CAM_FRONT").mkdir(parents=True)
    raw = np.tile(np.array([-2.75, -.5, 2, 127, 0], dtype=np.float32), (64, 1))
    raw[:, 4] = np.tile(np.arange(32), 2)
    raw[32:, 2] = -2  # Behind the camera: retain rows, black + false validity.
    for name in ("previous", "current"):
        raw.tofile(root / f"samples/LIDAR_TOP/{name}.bin")
    gradient = np.zeros((5, 5, 3), dtype=np.uint8)
    gradient[:, :, 0] = np.arange(5)[None, :] * 50
    gradient[:, :, 1] = np.arange(5)[:, None] * 40
    gradient[:, :, 2] = 30
    Image.fromarray(gradient).save(root / "sweeps/CAM_FRONT/earlier.png")
    Image.fromarray(np.tile(np.array([0, 255, 0], dtype=np.uint8), (5, 5, 1))).save(root / "samples/CAM_FRONT/current.png")
    def data(token, sample, calibration, pose, timestamp, filename, **kwargs):
        return {"token": token, "sample_token": sample, "calibrated_sensor_token": calibration,
                "ego_pose_token": pose, "timestamp": timestamp, "filename": filename,
                "is_key_frame": not filename.startswith("sweeps/"), **kwargs}
    identity = {"translation": [0, 0, 0], "rotation": [1, 0, 0, 0]}
    tables = {
        "sensor": [{"token": "lidar", "channel": "LIDAR_TOP"}, {"token": "camera", "channel": "CAM_FRONT"}],
        "calibrated_sensor": [
            {"token": "lc", "sensor_token": "lidar", **identity},
            {"token": "cc", "sensor_token": "camera", "camera_intrinsic": [[2, 0, 2], [0, 2, 2], [0, 0, 1]], **identity}],
        "sample": [{"token": name, "scene_token": "scene"} for name in ("previous", "current")],
        "ego_pose": [
            {"token": "old", "timestamp": 949000, **identity},
            {"token": "prev", "timestamp": 950000, **identity},
            {"token": "now", "timestamp": 1000000, "translation": [2, 0, 0], "rotation": [1, 0, 0, 0]}],
        "sample_data": [
            data("lp", "previous", "lc", "prev", 950000, "samples/LIDAR_TOP/previous.bin", next="ln"),
            data("ln", "current", "lc", "now", 1000000, "samples/LIDAR_TOP/current.bin", prev="lp"),
            data("ce", "current", "cc", "old", 949000, "sweeps/CAM_FRONT/earlier.png", width=5, height=5),
            data("cn", "current", "cc", "now", 1000000, "samples/CAM_FRONT/current.png", width=5, height=5)]}
    for table, records in tables.items():
        (metadata / f"{table}.json").write_text(json.dumps(records))
    meta = {"sample_token": "current", "sample_data_token": "ln", "scene_token": "scene",
            "timestamp_us": 1000000, "lidar_path": str(root / "samples/LIDAR_TOP/current.bin")}
    return root, raw, meta, tmp_path / "metadata-cache", tmp_path / "rgb-cache"


def projector(fixture, **kwargs):
    root, _, _, index, cache = fixture
    return NuScenesRGBProjector(root, "v1.0-mini", cache_dir=cache,
                               metadata_cache_dir=index, **kwargs)


def test_lazy_streamed_index_nearby_nonkeyframe_exposure_and_raw_units(rgb_dataset):
    root, raw, meta, index, cache = rgb_dataset
    p = projector(rgb_dataset)
    assert not index.exists()  # Dataset construction must not build metadata.
    result = p.colorize(raw, meta)
    assert len(list(index.glob("*.sqlite3"))) == 1
    assert result["color"].dtype == np.float32
    assert result["color_valid"].dtype == np.bool_
    assert result["point_timestamps_us"].dtype == np.int64
    np.testing.assert_array_equal(result["color_valid"], [True] * 32 + [False] * 32)
    # Sweep-reference ego pose translates x by +2 exactly once. Actual earlier
    # camera pose is identity. uv=(1.25,1.5), yielding bilinear RGB below.
    np.testing.assert_allclose(result["color"][:32], np.tile([62.5, 60, 30], (32, 1)))
    assert np.all(result["color"][32:] == 0)
    np.testing.assert_array_equal(np.unique(result["point_timestamps_us"]), [950000, 950046])
    assert result["provenance"]["timing_quality"] == "estimated_nominal_hdl32e"
    assert len(result["provenance"]["camera_images"]) == 1
    assert "earlier.png" in next(iter(result["provenance"]["camera_images"]))
    assert not result["provenance"]["cache_hit"]
    assert p.colorize(raw, meta)["provenance"]["cache_hit"]
    assert not list(cache.glob("*.tmp"))


def test_raw_reordering_and_filtering_are_rejected(rgb_dataset):
    _, raw, meta, _, _ = rgb_dataset
    p = projector(rgb_dataset)
    p.colorize(raw, meta)
    modified = raw.copy()
    modified[0, 0] += 1
    for invalid in (raw[::-1], modified):
        with pytest.raises(ValueError, match="original unmodified"):
            p.colorize(invalid, meta)
    with pytest.raises(ValueError, match="before filtering"):
        p.colorize(raw[:32], meta)


def test_image_edit_invalidates_rgb_cache(rgb_dataset):
    root, raw, meta, _, _ = rgb_dataset
    p = projector(rgb_dataset)
    old = p.colorize(raw, meta)
    assert p.colorize(raw, meta)["provenance"]["cache_hit"]
    Image.fromarray(np.tile(np.array([255, 0, 0], dtype=np.uint8), (5, 5, 1))).save(root / "sweeps/CAM_FRONT/earlier.png")
    new = p.colorize(raw, meta)
    assert not new["provenance"]["cache_hit"]
    np.testing.assert_array_equal(new["color"][:32], np.tile([255, 0, 0], (32, 1)))
    assert new["provenance"]["camera_images"] != old["provenance"]["camera_images"]


def test_missing_image_is_actionable_even_after_cached_projection(rgb_dataset):
    root, raw, meta, _, _ = rgb_dataset
    p = projector(rgb_dataset)
    p.colorize(raw, meta)
    (root / "sweeps/CAM_FRONT/earlier.png").unlink()
    with pytest.raises(FileNotFoundError, match="Missing image.*CAM_FRONT"):
        p.colorize(raw, meta)


def test_camera_gap_and_metadata_anchor_fail_clearly(rgb_dataset):
    _, raw, meta, _, _ = rgb_dataset
    with pytest.raises(ValueError, match="No camera exposures"):
        projector(rgb_dataset, max_time_delta_us=0).colorize(raw, meta)
    p = projector(rgb_dataset)
    for key, value in (("timestamp_us", 999999), ("sample_token", "other"), ("scene_token", "other"), ("lidar_path", "other.bin")):
        with pytest.raises(ValueError, match="disagrees"):
            p.colorize(raw, {**meta, key: value})


def test_cache_configuration_identity_metadata_changes_and_pickle(rgb_dataset):
    root, raw, meta, index, cache = rgb_dataset
    p = projector(rgb_dataset)
    initial = p.colorize(raw, meta)
    restored = pickle.loads(pickle.dumps(p))
    assert restored._connection is None
    assert restored.colorize(raw, meta)["provenance"]["cache_hit"]
    different = projector(rgb_dataset, occlusion_tolerance_m=.3).colorize(raw, meta)
    assert initial["provenance"]["cache_key"] != different["provenance"]["cache_key"]
    metadata = root / "v1.0-mini/ego_pose.json"
    metadata.write_text(metadata.read_text() + "\n")
    # Metadata is fixed for a running projector. Reopening explicitly detects
    # a new dataset version instead of invalidating an active training worker.
    p.close()
    updated = p.colorize(raw, meta)
    assert initial["provenance"]["metadata_signature"] != updated["provenance"]["metadata_signature"]
    assert len(list(index.glob("*.sqlite3"))) == 2


def legacy_metadata_index(fixture, *, modify=None):
    """Represent an index built before metadata device IDs became portable."""
    from datasets.nuscenes_rgb import _SCHEMA, _TABLES, _digest, _identity, _json

    root, _, _, index, _ = fixture
    p = projector(fixture)
    p._db()
    p.close()
    path = next(index.glob("*.sqlite3"))
    snapshot = {name: {**_identity(root / "v1.0-mini" / f"{name}.json"), "device": 123456}
                for name in _TABLES}
    source = {"schema": _SCHEMA, "dataroot": str(root.resolve()), "version": "v1.0-mini", "tables": snapshot}
    if modify is not None:
        modify(source)
    signature = _digest(source)
    with closing(sqlite3.connect(path)) as db:
        db.execute("UPDATE info SET value=? WHERE key='signature'", (signature,))
        db.execute("UPDATE info SET value=? WHERE key='snapshot'", (_json(snapshot),))
        db.commit()
    legacy = path.with_name(f"v1.0-mini-{signature}.sqlite3")
    path.rename(legacy)
    return legacy, signature


def test_legacy_metadata_index_is_reused_across_host_devices_and_ctimes_without_writes(rgb_dataset, monkeypatch, caplog):
    from datasets import nuscenes_rgb as module

    legacy, old_signature = legacy_metadata_index(rgb_dataset)
    before = hashlib.sha256(legacy.read_bytes()).hexdigest()
    identity = module._identity
    monkeypatch.setattr(module, "_identity", lambda path: {
        **identity(path), "device": 987654, "ctime_ns": identity(path)["ctime_ns"] + 1,
    })
    p = projector(rgb_dataset)
    def unexpected_rebuild(*args):
        pytest.fail("device or status-time changes must not rebuild shared metadata")
    with monkeypatch.context() as blocked:
        blocked.setattr(p, "_build_index", unexpected_rebuild)
        with caplog.at_level(logging.INFO, logger=module.__name__):
            db = p._db()
    assert Path(db.execute("PRAGMA database_list").fetchone()[2]) == legacy
    assert db.execute("SELECT COUNT(*) FROM data").fetchone()[0] == 4
    assert p._signature != old_signature
    assert str(legacy) in caplog.text
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        db.execute("DELETE FROM data")
    # A second connection/pickle also uses the completed legacy index in place.
    restored = pickle.loads(pickle.dumps(p))
    monkeypatch.setattr(restored, "_build_index", unexpected_rebuild)
    assert Path(restored._db().execute("PRAGMA database_list").fetchone()[2]) == legacy
    restored.close()
    p.close()
    assert list(legacy.parent.glob("*.sqlite3")) == [legacy]
    assert hashlib.sha256(legacy.read_bytes()).hexdigest() == before


@pytest.mark.parametrize("field", ["size", "mtime_ns", "inode", "path"])
def test_legacy_metadata_index_rejects_real_source_identity_changes(rgb_dataset, field):
    def modify(source):
        record = source["tables"]["sample_data"]
        record[field] = record[field] + ("-other" if field == "path" else 1)
    legacy, _ = legacy_metadata_index(rgb_dataset, modify=modify)
    p = projector(rgb_dataset)
    assert p._compatible_index(p._snapshot()) is None
    p._db()
    p.close()
    assert legacy.exists()
    assert len(list(legacy.parent.glob("*.sqlite3"))) == 2


@pytest.mark.parametrize("invalid", ["schema", "dataroot", "version", "signature", "snapshot", "tables", "filename"])
def test_legacy_metadata_index_rejects_incompatible_or_corrupt_manifests(rgb_dataset, invalid):
    def modify(source):
        if invalid == "schema":
            source["schema"] += 1
        elif invalid == "dataroot":
            source["dataroot"] += "-other"
        elif invalid == "version":
            source["version"] = "v1.0-trainval"
    legacy, _ = legacy_metadata_index(rgb_dataset, modify=modify)
    if invalid == "filename":
        legacy.rename(legacy.with_name("v1.0-mini-wrong.sqlite3"))
    elif invalid in {"signature", "snapshot", "tables"}:
        with closing(sqlite3.connect(legacy)) as db:
            if invalid == "tables":
                db.execute("DROP TABLE data")
            else:
                value = "broken-signature" if invalid == "signature" else "not-json"
                db.execute("UPDATE info SET value=? WHERE key=?", (value, invalid))
            db.commit()
    p = projector(rgb_dataset)
    assert p._compatible_index(p._snapshot()) is None


def test_new_metadata_snapshot_is_portable_but_other_source_identities_are_unchanged(rgb_dataset, monkeypatch):
    from datasets import nuscenes_rgb as module

    root, _, _, index, _ = rgb_dataset
    p = projector(rgb_dataset)
    before = p._snapshot()
    assert all("device" not in value and "ctime_ns" not in value for value in before.values())
    assert {"device", "ctime_ns"} <= module._identity(root / "v1.0-mini/sample_data.json").keys()
    p._db()
    p.close()
    path = next(index.glob("*.sqlite3"))
    with closing(sqlite3.connect(path)) as db:
        stored = json.loads(db.execute("SELECT value FROM info WHERE key='snapshot'").fetchone()[0])
    assert stored == before
    identity = module._identity
    monkeypatch.setattr(module, "_identity", lambda path: {
        **identity(path), "device": 222222, "ctime_ns": identity(path)["ctime_ns"] + 1,
    })
    restored = projector(rgb_dataset)
    monkeypatch.setattr(restored, "_build_index", lambda *args: pytest.fail("portable index was not reused"))
    assert restored._snapshot() == before
    assert Path(restored._db().execute("PRAGMA database_list").fetchone()[2]) == path
    restored.close()


def test_existing_connection_skips_live_metadata_checks(rgb_dataset, monkeypatch):
    p = projector(rgb_dataset)
    db = p._db()
    signature = p._signature

    def unexpected_snapshot():
        pytest.fail("an active connection must not stat live metadata")

    monkeypatch.setattr(p, "_snapshot", unexpected_snapshot)
    assert p._db() is db
    assert p._signature == signature
    assert db.execute("SELECT COUNT(*) FROM data").fetchone()[0] == 4
    p.close()


def test_chmod_only_metadata_changes_reuse_the_index_after_reopening(rgb_dataset, monkeypatch):
    root, _, _, index, _ = rgb_dataset
    p = projector(rgb_dataset)
    db = p._db()
    path = Path(db.execute("PRAGMA database_list").fetchone()[2])
    p.close()
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    metadata = root / "v1.0-mini/ego_pose.json"
    previous = metadata.stat()
    metadata.chmod(previous.st_mode ^ 0o100)
    current = metadata.stat()
    assert current.st_mtime_ns == previous.st_mtime_ns
    assert current.st_size == previous.st_size
    assert current.st_ctime_ns != previous.st_ctime_ns

    reopened = projector(rgb_dataset)
    monkeypatch.setattr(reopened, "_build_index", lambda *args: pytest.fail("chmod must not rebuild metadata"))
    assert Path(reopened._db().execute("PRAGMA database_list").fetchone()[2]) == path
    reopened.close()
    assert list(index.glob("*.sqlite3")) == [path]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before


def test_metadata_identity_change_during_build_does_not_abort_publication(rgb_dataset, monkeypatch):
    from datasets import nuscenes_rgb as module

    root, _, _, index, _ = rgb_dataset
    p = projector(rgb_dataset)
    snapshot = p._snapshot()
    read_records = module.iter_json_records
    changed = False

    def read_with_later_metadata_change(path):
        nonlocal changed
        yield from read_records(path)
        if Path(path).name == "sample_data.json":
            # An earlier table changes identity after its records were already
            # read. Publication must not recheck mutable filesystem metadata.
            metadata = root / "v1.0-mini/ego_pose.json"
            metadata.write_text(metadata.read_text() + "\n")
            changed = True

    monkeypatch.setattr(module, "iter_json_records", read_with_later_metadata_change)
    db = p._db()
    assert changed and p._snapshot() != snapshot
    assert db.execute("SELECT COUNT(*) FROM pose").fetchone()[0] == 3
    assert db.execute("SELECT COUNT(*) FROM data").fetchone()[0] == 4
    path = Path(db.execute("PRAGMA database_list").fetchone()[2])
    assert path.is_file() and list(index.glob("*.sqlite3")) == [path]
    assert not list(index.glob("*.tmp"))
    p.close()


def test_metadata_build_reports_stages_and_completion(rgb_dataset, caplog):
    p = projector(rgb_dataset)
    with caplog.at_level(logging.INFO, logger="datasets.nuscenes_rgb"):
        p._db()
    p.close()
    for stage in ("Waiting for RGB metadata index lock", "Building RGB metadata index",
                  "reading ego_pose.json", "reading sample_data.json", "creating lookup indices",
                  "3 poses, 4 readings", "Using RGB metadata index"):
        assert stage in caplog.text


def test_corrupt_cache_is_recomputed_and_wrong_shapes_are_rejected(rgb_dataset):
    _, raw, meta, _, cache = rgb_dataset
    p = projector(rgb_dataset)
    initial = p.colorize(raw, meta)
    path = next(cache.glob("*.npz"))
    path.write_bytes(b"invalid")
    result = p.colorize(raw, meta)
    assert not result["provenance"]["cache_hit"]
    np.testing.assert_array_equal(result["color"], initial["color"])
    np.savez_compressed(path, color=np.zeros((1, 3), dtype=np.float32), color_valid=np.zeros(1, dtype=bool),
                        point_timestamps_us=np.zeros(1, dtype=np.int64), provenance=np.asarray(json.dumps(initial["provenance"])))
    assert not p.colorize(raw, meta)["provenance"]["cache_hit"]


@pytest.mark.parametrize(("before", "after", "duration", "source"), [
    ((-50_121,), (49_756,), 50_121, "previous_sweep"),
    ((), (50_121,), 50_121, "next_sweep_interval"),
    ((-100_089,), (49_756,), 49_756, "recovered_next_sweep_interval"),
    ((-99_529,), (49_756,), 49_756, "recovered_next_sweep_interval"),
    ((-149_881, -100_089), (), 49_792, "recovered_prior_sweep_interval"),
    ((), (100_091, 150_370), 50_279, "recovered_next_neighbor_interval"),
    ((), (100_091,), 50_000, "recovered_nominal_50000us"),
    ((), (), 50_000, "nominal_50000us_first_sweep"),
    ((0,), (), None, None),
    ((49_756,), (), None, None),
    ((-150_000,), (), None, None),
])
def test_sweep_interval_keeps_the_scan_end(tmp_path, before, after, duration, source):
    p = NuScenesRGBProjector(tmp_path, "v1.0-mini")
    end = 1_000_000
    anchor = {"token": "current", "scene_token": "scene", "timestamp_us": end,
              "previous_token": f"before-{len(before) - 1}" if before else ""}
    readings = [(f"before-{i}", end + offset, "scene", "LIDAR_TOP") for i, offset in enumerate(before)]
    readings.extend((f"after-{i}", end + offset, "scene", "LIDAR_TOP") for i, offset in enumerate(after))
    readings.extend([("current", end, "scene", "LIDAR_TOP"),
                     ("other-scene", end + 47_000, "other", "LIDAR_TOP"),
                     ("camera", end + 45_000, "scene", "CAM_FRONT")])
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE data(token TEXT, timestamp_us INTEGER, scene_token TEXT, channel TEXT)")
        db.executemany("INSERT INTO data VALUES(?,?,?,?)", readings)
        if duration is None:
            with pytest.raises(ValueError, match="Invalid nuScenes LiDAR interval for current"):
                p._interval(db, anchor)
        else:
            assert p._interval(db, anchor) == (end - duration, end, source)


def test_recovered_interval_bypasses_old_stretched_rgb_cache(rgb_dataset, monkeypatch):
    root, raw, meta, _, cache = rgb_dataset
    metadata = root / "v1.0-mini" / "sample_data.json"
    records = json.loads(metadata.read_text())
    previous = next(record for record in records if record["token"] == "lp")
    previous["timestamp"] = 900_471
    metadata.write_text(json.dumps(records))

    legacy = projector(rgb_dataset)
    monkeypatch.setattr(legacy, "_interval", lambda db, anchor: (900_471, 1_000_000, "previous_sweep"))
    stretched = legacy.colorize(raw, meta)
    legacy.close()
    assert stretched["provenance"]["sweep_interval_us"] == [900_471, 1_000_000]

    p = projector(rgb_dataset)
    corrected = p.colorize(raw, meta)
    provenance = corrected["provenance"]
    assert provenance["sweep_interval_us"] == [950_000, 1_000_000]
    assert provenance["sweep_interval_source"] == "recovered_nominal_50000us"
    assert provenance["cache_key"] != stretched["provenance"]["cache_key"]
    assert not provenance["cache_hit"]
    assert len(list(cache.glob("*.npz"))) == 2
    cached = p.colorize(raw, meta)
    assert cached["provenance"]["cache_hit"]
    np.testing.assert_array_equal(cached["point_timestamps_us"], corrected["point_timestamps_us"])
