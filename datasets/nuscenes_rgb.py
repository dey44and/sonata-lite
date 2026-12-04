"""Timestamp-aware nuScenes camera color with a streaming, process-safe metadata index.

Geometry/timing kernels are adapted from motion-and-detection/visual_utils.
NVIDIA NCore v19.8.0 conventions are independently implemented in point_timing.
Input rows MUST be the complete, unfiltered nuScenes five-float LiDAR file order.
nuScenes XYZ is already ego compensated to the sweep-end frame: applying an
acquisition-time pose directly to it would apply ego motion twice.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
from contextlib import closing, contextmanager
import hashlib
import json
import logging
import os
from pathlib import Path
import sqlite3
import tempfile
import time
import zipfile

import numpy as np

from ._json import iter_json_records
from .camera_projection import CameraObservation, project_camera_rgb
from .point_timing import (HDL32E_BEAMS, HDL32E_COLUMNS, PoseTrajectory,
                           compensated_points_to_world, estimate_nominal_phase,
                           nominal_point_timestamps)

__all__ = ["NuScenesRGBProjector"]
_ALGORITHM = "sonata-lite.nuscenes.camera_rgb.nominal_hdl32e.v1"
_SCHEMA = 2
_TABLES = ("sensor", "calibrated_sensor", "sample", "ego_pose", "sample_data")
_NCORE = "dde366e7e8e9e7dbb9b1278488936005a7dee4e2"
_NOMINAL_SWEEP_US = 50_000
_MIN_NEIGHBOR_PERIOD_US = 25_000
_MAX_SINGLE_PERIOD_US = 75_000
_MAX_DOUBLE_PERIOD_US = 125_000
_LOGGER = logging.getLogger(__name__)


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value):
    return hashlib.sha256(_json(value).encode()).hexdigest()


def _identity(path):
    path = Path(path).resolve()
    stat = path.stat()
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
            "ctime_ns": stat.st_ctime_ns, "device": stat.st_dev, "inode": stat.st_ino}


def _transform(translation, rotation):
    t, q = np.asarray(translation, dtype=np.float64), np.asarray(rotation, dtype=np.float64)
    if t.shape != (3,) or q.shape != (4,) or not np.isfinite(t).all() or not np.isfinite(q).all():
        raise ValueError("nuScenes calibration/ego pose requires finite translation[3], rotation[w,x,y,z]")
    norm = np.linalg.norm(q)
    if norm < 1e-12:
        raise ValueError("nuScenes rotation quaternion must have nonzero norm")
    w, x, y, z = q / norm
    result = np.eye(4)
    result[:3, :3] = [[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]]
    result[:3, 3] = t
    return result


def _batches(records, size=5000):
    batch = []
    for record in records:
        batch.append(record)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


@contextmanager
def _lock(path):
    import fcntl
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


class NuScenesRGBProjector:
    """Color raw LiDAR rows using nominal acquisition times and nearby camera exposures.

    Metadata is streamed once into a compact, indexed SQLite cache; construction
    itself is lazy. The connection is reopened after DataLoader forks. ``cache_dir``
    optionally enables atomic, per-scan NPZ RGB caches; ``metadata_cache_dir``
    defaults to XDG_CACHE_HOME/sonata-lite/nuscenes-rgb. Camera RGB is returned in
    raw [0,255] units for Sonata/Concerto's later ``color / 255`` normalization.
    Unmatched points have black RGB and a separate false validity flag.

    Metadata is treated as fixed for the lifetime of an open connection.
    Filesystem status changes do not trigger live revalidation or rebuilding.
    Close/recreate the projector and refresh its cache when replacing metadata.
    """
    def __init__(self, dataroot, version, cache_dir=None, max_time_delta_us=100000,
                 occlusion_tolerance_m=.2, metadata_cache_dir=None):
        self.dataroot = Path(dataroot).expanduser().resolve()
        if not isinstance(version, str) or not version or Path(version).name != version:
            raise ValueError("version must be a nuScenes metadata directory name")
        self.version = version
        if isinstance(max_time_delta_us, bool) or not isinstance(max_time_delta_us, (int, np.integer)) or max_time_delta_us < 0:
            raise ValueError("max_time_delta_us must be a nonnegative integer")
        self.max_time_delta_us = int(max_time_delta_us)
        self.occlusion_tolerance_m = float(occlusion_tolerance_m)
        if not np.isfinite(self.occlusion_tolerance_m) or self.occlusion_tolerance_m < 0:
            raise ValueError("occlusion_tolerance_m must be finite and nonnegative")
        self.cache_dir = None if cache_dir is None else Path(cache_dir).expanduser().resolve()
        default = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "sonata-lite" / "nuscenes-rgb"
        self.metadata_cache_dir = Path(metadata_cache_dir).expanduser().resolve() if metadata_cache_dir is not None else default
        self._connection = None
        self._pid = None
        self._signature = None
        self._scene_cache = OrderedDict()
        self._image_cache = OrderedDict()
        self._used_images = {}
        self._source_hashes = OrderedDict()

    def __getstate__(self):
        state = self.__dict__.copy()
        state.update(_connection=None, _pid=None, _scene_cache=OrderedDict(),
                     _image_cache=OrderedDict(), _used_images={}, _source_hashes=OrderedDict())
        return state

    def close(self):
        if self._connection is not None:
            self._connection.close()
        self._connection = None
        self._scene_cache.clear()
        self._image_cache.clear()
        self._source_hashes.clear()

    def _snapshot(self):
        # Startup cache identity only. Permission/ownership changes update ctime
        # without changing dataset contents, and NFS device IDs are host-local.
        return {
            name: {key: value for key, value in
                   _identity(self.dataroot / self.version / f"{name}.json").items()
                   if key not in {"device", "ctime_ns"}}
            for name in _TABLES
        }

    def _valid_index(self, path, signature):
        if not path.is_file():
            return False
        try:
            db = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
            try:
                return db.execute("SELECT value FROM info WHERE key='signature'").fetchone() == (signature,)
            finally:
                db.close()
        except sqlite3.Error:
            return False

    def _compatible_index(self, snapshot):
        """Read a legacy index only when its complete source identity matches.

        Older filenames/signatures include device IDs and status timestamps.
        Verify their original current-schema signature before ignoring those fields;
        the database is reused in place without changing it or copying it.
        """
        for path in sorted(self.metadata_cache_dir.glob(f"{self.version}-*.sqlite3")):
            try:
                with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as db:
                    info = dict(db.execute("SELECT key,value FROM info WHERE key IN ('signature','snapshot')"))
                    stored = json.loads(info["snapshot"])
                    if not isinstance(stored, dict) or set(stored) != set(_TABLES):
                        continue
                    if not all(isinstance(value, dict) for value in stored.values()):
                        continue
                    normalized = {name: {key: value for key, value in record.items()
                                         if key not in {"device", "ctime_ns"}}
                                  for name, record in stored.items()}
                    if normalized != snapshot:
                        continue
                    expected = _digest({"schema": _SCHEMA, "dataroot": str(self.dataroot),
                                        "version": self.version, "tables": stored})
                    if info["signature"] != expected or path.name != f"{self.version}-{expected}.sqlite3":
                        continue
                    # Do not adopt a partial/corrupt index containing only info.
                    db.execute("SELECT token,channel,record FROM calibration LIMIT 0")
                    db.execute("SELECT token,timestamp_us,tx,ty,tz,qw,qx,qy,qz FROM pose LIMIT 0")
                    db.execute("SELECT token,ordinal,sample_token,scene_token,channel,timestamp_us,filename,"
                               "previous_token,next_token,calibration_token,pose_token,width,height FROM data LIMIT 0")
                return path
            except (OSError, sqlite3.Error, ValueError, TypeError, KeyError):
                continue
        return None

    def _build_index(self, path, snapshot, signature):
        started = time.monotonic()
        _LOGGER.info("Building RGB metadata index at %s; the first full-dataset build can take several minutes", path)
        # Only the small sensor/calibration and sample-to-scene maps stay in RAM.
        directory = self.dataroot / self.version
        sensors = {r["token"]: r["channel"] for r in iter_json_records(directory / "sensor.json")}
        calibrations = {r["token"]: r for r in iter_json_records(directory / "calibrated_sensor.json")}
        scenes = {r["token"]: r["scene_token"] for r in iter_json_records(directory / "sample.json")}
        fd, temp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
        os.close(fd)
        try:
            with sqlite3.connect(temp_name) as db:
                db.execute("PRAGMA journal_mode=OFF")
                db.execute("PRAGMA synchronous=OFF")
                db.execute("PRAGMA temp_store=FILE")
                db.execute("PRAGMA cache_size=-32768")
                db.executescript("""
                    CREATE TABLE info(key TEXT PRIMARY KEY,value TEXT NOT NULL);
                    CREATE TABLE calibration(token TEXT PRIMARY KEY,channel TEXT NOT NULL,record TEXT NOT NULL);
                    CREATE TABLE pose(token TEXT PRIMARY KEY,timestamp_us INTEGER,tx REAL,ty REAL,tz REAL,qw REAL,qx REAL,qy REAL,qz REAL);
                    CREATE TABLE data(token TEXT PRIMARY KEY,ordinal INTEGER,sample_token TEXT,scene_token TEXT,channel TEXT,
                        timestamp_us INTEGER,filename TEXT,previous_token TEXT,next_token TEXT,calibration_token TEXT,
                        pose_token TEXT,width INTEGER,height INTEGER);
                """)
                db.executemany("INSERT INTO calibration VALUES(?,?,?)", (
                    (token, sensors[r["sensor_token"]], _json(r)) for token, r in calibrations.items()))
                def poses():
                    for r in iter_json_records(directory / "ego_pose.json"):
                        t, q = r["translation"], r["rotation"]
                        if len(t) != 3 or len(q) != 4:
                            raise ValueError(f"Malformed ego_pose {r.get('token')}")
                        yield (r["token"], r.get("timestamp"), *t, *q)
                _LOGGER.info("RGB metadata index: reading ego_pose.json")
                pose_count = 0
                for batch in _batches(poses()):
                    db.executemany("INSERT INTO pose VALUES(?,?,?,?,?,?,?,?,?)", batch)
                    pose_count += len(batch)
                _LOGGER.info("RGB metadata index: stored %s ego poses; reading sample_data.json", pose_count)
                def readings():
                    for ordinal, r in enumerate(iter_json_records(directory / "sample_data.json")):
                        calibration = calibrations.get(r["calibrated_sensor_token"])
                        if calibration is None:
                            raise ValueError(f"Missing calibrated_sensor for sample_data {r.get('token')}")
                        channel = sensors[calibration["sensor_token"]]
                        yield (r["token"], ordinal, r["sample_token"], scenes[r["sample_token"]], channel,
                               int(r["timestamp"]), r["filename"], r.get("prev", ""), r.get("next", ""),
                               r["calibrated_sensor_token"], r["ego_pose_token"], int(r.get("width", 0)), int(r.get("height", 0)))
                data_count = 0
                for batch in _batches(readings()):
                    db.executemany("INSERT INTO data VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)", batch)
                    data_count += len(batch)
                _LOGGER.info("RGB metadata index: stored %s sensor readings; creating lookup indices", data_count)
                db.execute("CREATE INDEX scene_channel_time ON data(scene_token,channel,timestamp_us)")
                db.execute("CREATE INDEX scene_time ON data(scene_token,timestamp_us)")
                db.execute("INSERT INTO info VALUES('signature',?)", (signature,))
                db.execute("INSERT INTO info VALUES('snapshot',?)", (_json(snapshot),))
                db.commit()
            # The dataset is assumed fixed during a run. A concurrent chmod or
            # chown must not discard a completed index or stop loader workers.
            os.replace(temp_name, path)
            _LOGGER.info("RGB metadata index ready: %s (%s poses, %s readings, %.1f seconds)",
                         path, pose_count, data_count, time.monotonic() - started)
        finally:
            Path(temp_name).unlink(missing_ok=True)

    def _db(self):
        if self._connection is not None and self._pid == os.getpid():
            return self._connection
        snapshot = self._snapshot()
        signature = _digest({"schema": _SCHEMA, "dataroot": str(self.dataroot), "version": self.version, "tables": snapshot})
        self.close()
        self.metadata_cache_dir.mkdir(parents=True, exist_ok=True)
        path = self.metadata_cache_dir / f"{self.version}-{signature}.sqlite3"
        if not self._valid_index(path, signature):
            compatible = self._compatible_index(snapshot)
            if compatible is not None:
                path = compatible
            else:
                _LOGGER.info("Waiting for RGB metadata index lock: %s", path.with_suffix(".lock"))
                with _lock(path.with_suffix(".lock")):
                    if not self._valid_index(path, signature):
                        compatible = self._compatible_index(snapshot)
                        if compatible is not None:
                            path = compatible
                        else:
                            self._build_index(path, snapshot, signature)
        _LOGGER.info("Using RGB metadata index: %s", path)
        self._connection = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
        self._connection.row_factory = sqlite3.Row
        self._pid, self._signature = os.getpid(), signature
        return self._connection

    def _path(self, filename):
        relative = Path(filename)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"nuScenes filename must be relative to dataroot: {filename}")
        return self.dataroot / relative

    def _pose(self, db, token):
        row = db.execute("SELECT * FROM pose WHERE token=?", (token,)).fetchone()
        if row is None:
            raise ValueError(f"Missing nuScenes ego_pose {token}")
        return _transform([row[k] for k in ("tx", "ty", "tz")], [row[k] for k in ("qw", "qx", "qy", "qz")])

    def _calibration(self, db, token):
        row = db.execute("SELECT record FROM calibration WHERE token=?", (token,)).fetchone()
        if row is None:
            raise ValueError(f"Missing nuScenes calibrated_sensor {token}")
        record = json.loads(row[0])
        return record, _transform(record["translation"], record["rotation"])

    def _scene(self, db, scene_token):
        if scene_token in self._scene_cache:
            cached = self._scene_cache[scene_token]
            if _identity(cached[2]["source"]["path"]) == cached[2]["source"]:
                self._scene_cache.move_to_end(scene_token)
                return cached
            del self._scene_cache[scene_token]
        rows = db.execute("""SELECT d.timestamp_us AS data_time,p.* FROM data d JOIN pose p ON p.token=d.pose_token
                             WHERE d.scene_token=? ORDER BY d.ordinal""", (scene_token,))
        poses = {}
        for row in rows:
            timestamp = row["timestamp_us"] if row["timestamp_us"] is not None else row["data_time"]
            poses[int(timestamp)] = ([row[k] for k in ("tx", "ty", "tz")], [row[k] for k in ("qw", "qx", "qy", "qz")])
        if not poses:
            raise ValueError(f"No ego trajectory for nuScenes scene {scene_token}")
        times = sorted(poses)
        trajectory = PoseTrajectory(np.asarray(times, dtype=np.int64), [poses[t][0] for t in times], [poses[t][1] for t in times])
        # Match the visualization/NCore convention: phase from first complete sweep.
        phase, phase_source = None, None
        for row in db.execute("SELECT token,filename FROM data WHERE scene_token=? AND channel='LIDAR_TOP' ORDER BY timestamp_us,ordinal", (scene_token,)):
            path = self._path(row["filename"])
            if path.is_file() and path.stat().st_size == HDL32E_BEAMS * HDL32E_COLUMNS * 5 * 4:
                full = np.fromfile(path, dtype=np.float32).reshape(-1, 5)
                phase = estimate_nominal_phase(full[:, :3])
                phase_source = {"sample_data_token": row["token"], "source": _identity(path)}
                break
        if phase is None:
            # Deterministic for partial-data installations; record the approximation.
            first = db.execute("SELECT token,filename FROM data WHERE scene_token=? AND channel='LIDAR_TOP' ORDER BY timestamp_us,ordinal LIMIT 1", (scene_token,)).fetchone()
            path = self._path(first["filename"]) if first else None
            if path is not None and path.is_file():
                partial = np.fromfile(path, dtype=np.float32)
                if len(partial) % 5:
                    raise ValueError(f"Invalid five-float nuScenes LiDAR file: {path}")
                phase = estimate_nominal_phase(partial.reshape(-1, 5)[:, :3])
                phase_source = {"sample_data_token": first["token"], "source": _identity(path), "partial_sweep": True}
            else:
                raise FileNotFoundError(f"Cannot establish scene timing phase: first LiDAR sweep is missing for scene {scene_token}")
        result = trajectory, phase, phase_source
        self._scene_cache[scene_token] = result
        while len(self._scene_cache) > 4:
            self._scene_cache.popitem(last=False)
        return result

    @staticmethod
    def _lidar_neighbor_time(db, scene_token, timestamp, *, following):
        aggregate, comparison = ("MIN", ">") if following else ("MAX", "<")
        return db.execute(
            f"SELECT {aggregate}(timestamp_us) FROM data WHERE scene_token=? AND channel='LIDAR_TOP' "
            f"AND timestamp_us{comparison}?",
            (scene_token, timestamp),
        ).fetchone()[0]

    def _recover_sweep_period(self, db, scene_token, end, previous, following):
        if following is not None:
            duration = following - end
            if _MIN_NEIGHBOR_PERIOD_US <= duration <= _MAX_SINGLE_PERIOD_US:
                return duration, "recovered_next_sweep_interval"

        for neighbor, forward, source in (
            (previous, False, "recovered_prior_sweep_interval"),
            (following, True, "recovered_next_neighbor_interval"),
        ):
            if neighbor is None:
                continue
            adjacent = self._lidar_neighbor_time(db, scene_token, neighbor, following=forward)
            if adjacent is not None:
                duration = abs(adjacent - neighbor)
                if _MIN_NEIGHBOR_PERIOD_US <= duration <= _MAX_SINGLE_PERIOD_US:
                    return duration, source
        return _NOMINAL_SWEEP_US, "recovered_nominal_50000us"

    def _interval(self, db, anchor):
        end = int(anchor["timestamp_us"])
        scene_token = anchor["scene_token"]
        linked_previous = db.execute(
            "SELECT timestamp_us FROM data WHERE token=? AND scene_token=? AND channel='LIDAR_TOP'",
            (anchor["previous_token"], scene_token),
        ).fetchone()
        previous = (linked_previous[0] if linked_previous is not None else
                    self._lidar_neighbor_time(db, scene_token, end, following=False))
        following = None
        if previous is not None:
            gap = end - previous
            source = "previous_sweep"
        else:
            following = self._lidar_neighbor_time(db, scene_token, end, following=True)
            if following is None:
                return end - _NOMINAL_SWEEP_US, end, "nominal_50000us_first_sweep"
            gap = following - end
            source = "next_sweep_interval"

        if 0 < gap <= _MAX_SINGLE_PERIOD_US:
            return end - gap, end, source
        if not _MAX_SINGLE_PERIOD_US < gap <= _MAX_DOUBLE_PERIOD_US:
            raise ValueError(f"Invalid nuScenes LiDAR interval for {anchor['token']}: {gap} us ({source})")

        # A gap of about two rotations still ends at the timestamp of one scan.
        if previous is not None:
            following = self._lidar_neighbor_time(db, scene_token, end, following=True)
        duration, source = self._recover_sweep_period(db, scene_token, end, previous, following)
        return end - duration, end, source

    def _cameras(self, db, scene_token, times):
        cameras = []
        low, high = int(times.min()) - self.max_time_delta_us, int(times.max()) + self.max_time_delta_us
        rows = db.execute("SELECT * FROM data WHERE scene_token=? AND channel LIKE 'CAM_%' AND timestamp_us BETWEEN ? AND ? ORDER BY channel,timestamp_us,ordinal", (scene_token, low, high))
        for row in rows:
            calibration, sensor_to_ego = self._calibration(db, row["calibration_token"])
            cameras.append(CameraObservation(row["channel"], row["timestamp_us"], self._path(row["filename"]),
                           calibration.get("camera_intrinsic"), self._pose(db, row["pose_token"]) @ sensor_to_ego,
                           row["width"], row["height"]))
        if not cameras:
            raise ValueError(f"No camera exposures within {self.max_time_delta_us} us of LiDAR acquisition times in scene {scene_token}; install camera sample/sweep metadata and images")
        return cameras

    def _load_image(self, path):
        identity = _identity(path)
        key = _digest(identity)
        self._used_images[str(path)] = identity
        if key in self._image_cache:
            self._image_cache.move_to_end(key)
            return self._image_cache[key]
        from PIL import Image
        with Image.open(path) as image:
            value = np.asarray(image.convert("RGB"), dtype=np.uint8)
        self._image_cache[key] = value
        while len(self._image_cache) > 12:
            self._image_cache.popitem(last=False)
        return value

    def _cached(self, path, key, count):
        if not path.is_file():
            return None
        try:
            with np.load(path, allow_pickle=False) as value:
                provenance = json.loads(str(value["provenance"].item()))
                color, valid, times = value["color"], value["color_valid"], value["point_timestamps_us"]
                if provenance.get("cache_key") != key or color.shape != (count, 3) or color.dtype != np.float32 or valid.shape != (count,) or valid.dtype != np.bool_ or times.shape != (count,) or times.dtype != np.int64:
                    return None
                if not np.isfinite(color).all() or np.any((color < 0) | (color > 255)) or np.any(times < 0) or np.any(color[~valid] != 0):
                    return None
                sources = list(provenance.get("camera_images", {}).values())
                sources.append(provenance["phase_source"]["source"])
                if any(_identity(source["path"]) != source for source in sources):
                    return None
                return {"color": color, "color_valid": valid, "point_timestamps_us": times,
                        "provenance": {**provenance, "cache_hit": True}}
        except (OSError, ValueError, TypeError, KeyError, EOFError, zipfile.BadZipFile):
            return None

    def _save(self, path, result):
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
        try:
            with os.fdopen(fd, "wb") as stream:
                np.savez_compressed(stream, color=result["color"], color_valid=result["color_valid"],
                                    point_timestamps_us=result["point_timestamps_us"],
                                    provenance=np.asarray(_json(result["provenance"])))
            os.replace(name, path)
        finally:
            Path(name).unlink(missing_ok=True)

    def colorize(self, raw, meta: Mapping):
        """Return colors/times in the unchanged, complete raw LiDAR row order.

        ``meta`` requires sample_token, sample_data_token, scene_token,
        timestamp_us and lidar_path. Invalid timing/calibration/image inputs
        raise; no keyframe-clock or constant-color success fallback is used.
        """
        raw = np.asarray(raw)
        if raw.ndim != 2 or raw.shape[1] != 5 or not len(raw) or not np.isfinite(raw).all():
            raise ValueError("RGB projection requires nonempty, finite, unfiltered raw LiDAR shape (N,5)")
        required = ("sample_token", "sample_data_token", "scene_token", "timestamp_us", "lidar_path")
        if not isinstance(meta, Mapping) or any(name not in meta for name in required):
            raise ValueError(f"RGB metadata requires {', '.join(required)}")
        rings = raw[:, 4]
        if np.any(rings != np.floor(rings)) or np.any((rings < 0) | (rings >= HDL32E_BEAMS)):
            raise ValueError("Nominal nuScenes timing requires integer ring IDs in [0,31]")
        db = self._db()
        anchor = db.execute("SELECT * FROM data WHERE token=?", (str(meta["sample_data_token"]),)).fetchone()
        if anchor is None or anchor["channel"] != "LIDAR_TOP":
            raise ValueError(f"No LIDAR_TOP sample_data record for {meta['sample_data_token']}")
        for key in ("sample_token", "scene_token", "timestamp_us"):
            if meta[key] != anchor[key]:
                raise ValueError(f"LiDAR metadata {key} disagrees with sample_data {anchor['token']}")
        path = self._path(anchor["filename"]).resolve()
        supplied = Path(meta["lidar_path"])
        supplied = (self.dataroot / supplied).resolve() if not supplied.is_absolute() else supplied.resolve()
        if supplied != path:
            raise ValueError("lidar_path disagrees with the sample_data filename")
        source = _identity(path)
        if source["size"] != raw.shape[0] * 5 * 4:
            raise ValueError("RGB projection must run before filtering/downsampling: raw point count differs from the LiDAR file")
        raw_hash = hashlib.sha256(np.ascontiguousarray(raw, dtype=np.float32).tobytes()).hexdigest()
        source_key = _digest(source)
        if source_key not in self._source_hashes:
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            self._source_hashes[source_key] = digest.hexdigest()
            while len(self._source_hashes) > 32:
                self._source_hashes.popitem(last=False)
        if raw_hash != self._source_hashes[source_key]:
            raise ValueError("RGB projection requires the original unmodified LiDAR file row order and values")
        start, end, interval_source = self._interval(db, anchor)
        config = {"max_time_delta_us": self.max_time_delta_us, "occlusion_tolerance_m": self.occlusion_tolerance_m}
        cache_inputs = {"algorithm": _ALGORITHM, "metadata": self._signature, "config": config,
                        "source": source, "raw_sha256": raw_hash, "anchor": dict(anchor)}
        if interval_source.startswith("recovered_"):
            # Earlier versions cached a stretched period for gaps just under 100 ms.
            cache_inputs["recovered_sweep_interval_us"] = [start, end]
        key = _digest(cache_inputs)
        cache_path = None if self.cache_dir is None else self.cache_dir / f"{key}.npz"
        if cache_path is not None:
            cached = self._cached(cache_path, key, len(raw))
            if cached is not None:
                return cached
        calibration, sensor_to_ego = self._calibration(db, anchor["calibration_token"])
        sensor_to_world = self._pose(db, anchor["pose_token"]) @ sensor_to_ego
        trajectory, phase, phase_source = self._scene(db, anchor["scene_token"])
        times = nominal_point_timestamps(raw[:, :3], rings.astype(np.int64), start, end, trajectory,
                                        sensor_to_ego, azimuth_phase_rad=phase,
                                        reference_sensor_to_world=sensor_to_world)
        world = compensated_points_to_world(raw[:, :3], end, trajectory, sensor_to_ego,
                                           reference_sensor_to_world=sensor_to_world)
        cameras = self._cameras(db, anchor["scene_token"], times)
        self._used_images = {}
        color, valid = project_camera_rgb(world, times, cameras, image_loader=self._load_image,
                                         **config)
        color = (color * 255).astype(np.float32)
        color[~valid] = 0
        result = {"color": color, "color_valid": valid, "point_timestamps_us": times,
                  "provenance": {"algorithm": _ALGORITHM, "ncore_commit": _NCORE,
                    "timing_quality": "estimated_nominal_hdl32e", "cache_key": key, "cache_hit": False,
                    "raw_sha256": raw_hash, "lidar_source": source, "metadata_signature": self._signature,
                    "sample_data_token": anchor["token"], "config": config, "camera_images": self._used_images.copy(),
                    "phase_source": phase_source, "phase_rad": phase, "sweep_interval_us": [start, end],
                    "sweep_interval_source": interval_source, "camera_observations": len(cameras),
                    "valid_fraction": float(valid.mean()), "color_units": "raw_0_255",
                    "assumptions": ["XYZ already ego-compensated to sweep-end reference; no double deskew",
                                    "nominal acquisition time is estimated, not measured", "static world; no moving-object compensation",
                                    "pinhole camera at recorded exposure pose; sparse LiDAR occlusion approximation"]}}
        if cache_path is not None:
            self._save(cache_path, result)
        return result
