"""Viewer-only aggregation of consecutive nuScenes LiDAR sweeps.

Each file already contains points ego-compensated to its own sweep-end LiDAR
frame. Previous sweeps therefore need one rigid source-to-current transform,
not another point-time deskew. RGB projection runs on each original raw file
before that transform. No moving-object motion compensation is attempted.
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
import threading

import numpy as np

from augmentation.features import build_input_features
from datasets._json import iter_json_records
from datasets.nuscenes import read_lidar_bin
from datasets.nuscenes_rgb import NuScenesRGBProjector, _SCHEMA, _digest, _transform


class SweepReader:
    """Add a current-plus-three-previous option to a keyframe reader.

    Construction and the single-sweep path stay lazy and preserve the original
    reader's output exactly. Four-sweep mode uses a thread-local projector so a
    browser request never reuses a SQLite connection created on another thread.
    An available metadata index is read in place. Without RGB and without an
    existing index, only the selected scene's LiDAR records/needed poses are
    retained while streaming the JSON tables; no full SQLite index is built.
    """

    def __init__(self, reader, *, metadata_cache_dir=None):
        self.reader = reader
        self.metadata_cache_dir = metadata_cache_dir
        self._local = threading.local()
        self._scene_records = OrderedDict()
        self._calibrations = None
        self._sample_scenes = None
        self._poses = {}

    def _projector(self):
        if not hasattr(self._local, "projector"):
            options = dict(self.reader.rgb_config or {})
            if self.metadata_cache_dir is not None:
                options["metadata_cache_dir"] = self.metadata_cache_dir
            self._local.projector = NuScenesRGBProjector(
                self.reader.dataroot, self.reader.version, **options
            )
        return self._local.projector

    def _metadata_db(self):
        projector = self._projector()
        if self.reader.rgb_config is not None:
            return projector._db()
        # A geometry-only comparison should not force a multi-GB RGB index
        # build. It can still use a verified index that already exists.
        snapshot = projector._snapshot()
        signature = _digest({
            "schema": _SCHEMA, "dataroot": str(projector.dataroot),
            "version": projector.version, "tables": snapshot,
        })
        path = projector.metadata_cache_dir / f"{projector.version}-{signature}.sqlite3"
        if projector._valid_index(path, signature) or projector._compatible_index(snapshot) is not None:
            return projector._db()
        return None

    def _small_metadata(self):
        if self._calibrations is None:
            directory = self.reader.dataroot / self.reader.version
            sensors = {r["token"]: r["channel"] for r in iter_json_records(directory / "sensor.json")}
            self._calibrations = {
                r["token"]: {**r, "channel": sensors.get(r["sensor_token"])}
                for r in iter_json_records(directory / "calibrated_sensor.json")
            }
            self._sample_scenes = {
                r["token"]: r["scene_token"] for r in iter_json_records(directory / "sample.json")
            }

    def _record(self, raw):
        calibration = self._calibrations.get(raw.get("calibrated_sensor_token"))
        if calibration is None:
            raise ValueError(f"Missing LiDAR calibration for sample_data {raw.get('token')}")
        scene = self._sample_scenes.get(raw.get("sample_token"))
        if scene is None:
            raise ValueError(f"Unknown parent sample for sample_data {raw.get('token')}")
        return {
            "token": raw["token"], "sample_token": raw["sample_token"],
            "scene_token": scene, "channel": calibration["channel"],
            "timestamp_us": int(raw["timestamp"]), "filename": raw["filename"],
            "previous_token": raw.get("prev", ""),
            "calibration_token": raw["calibrated_sensor_token"], "pose_token": raw["ego_pose_token"],
        }

    def _stream_scene(self, scene_token):
        self._small_metadata()
        if scene_token not in self._scene_records:
            directory = self.reader.dataroot / self.reader.version
            records = {}
            for raw in iter_json_records(directory / "sample_data.json"):
                if self._sample_scenes.get(raw.get("sample_token")) != scene_token:
                    continue
                calibration = self._calibrations.get(raw.get("calibrated_sensor_token"))
                if calibration is None:
                    raise ValueError(f"Missing calibration for sample_data {raw.get('token')}")
                if calibration["channel"] == "LIDAR_TOP":
                    record = self._record(raw)
                    if record["token"] in records:
                        raise ValueError(f"Duplicate LiDAR sample_data token {record['token']}")
                    records[record["token"]] = record
            self._scene_records[scene_token] = records
            while len(self._scene_records) > 4:
                self._scene_records.popitem(last=False)
        self._scene_records.move_to_end(scene_token)
        return self._scene_records[scene_token]

    def _lookup(self, token, db, records):
        if db is not None:
            row = db.execute("SELECT * FROM data WHERE token=?", (token,)).fetchone()
            return None if row is None else dict(row)
        if token in records:
            return records[token]
        # Only a malformed/cross-scene link needs this extra pass; normal
        # consecutive sweeps were retained together in _stream_scene.
        directory = self.reader.dataroot / self.reader.version
        for raw in iter_json_records(directory / "sample_data.json"):
            if raw.get("token") == token:
                return self._record(raw)
        return None

    def _chain(self, frame, db, records):
        result = []
        seen = set()
        token = frame.sample_data_token
        warning = None
        while token and len(result) < 4:
            if token in seen:
                raise ValueError(f"Cycle in LiDAR sweep chain at {token}")
            seen.add(token)
            record = self._lookup(token, db, records)
            if record is None:
                raise ValueError(f"Missing metadata for previous LiDAR sweep {token}")
            if record["channel"] != "LIDAR_TOP":
                raise ValueError(f"Previous sweep {token} is not a LIDAR_TOP reading")
            if record["scene_token"] != frame.scene_token:
                if not result:
                    raise ValueError("Current sweep metadata disagrees with its keyframe scene")
                warning = "Previous sweep belongs to another scene; aggregation stopped at the scene boundary."
                break
            if result and record["timestamp_us"] >= result[-1]["timestamp_us"]:
                raise ValueError("Previous LiDAR sweep timestamps must decrease strictly")
            if not result and (
                record["sample_token"] != frame.sample_token
                or record["timestamp_us"] != frame.timestamp_us
            ):
                raise ValueError("Current sweep metadata disagrees with its keyframe")
            result.append(record)
            token = record["previous_token"]
        if len(result) < 4 and warning is None:
            warning = "Fewer than three previous sweeps are available at the start of this scene."
        return result, warning

    def _world_transforms(self, records, db):
        projector = self._projector()
        if db is not None:
            return [
                projector._pose(db, record["pose_token"])
                @ projector._calibration(db, record["calibration_token"])[1]
                for record in records
            ]
        needed = {record["pose_token"] for record in records} - self._poses.keys()
        if needed:
            directory = self.reader.dataroot / self.reader.version
            for pose in iter_json_records(directory / "ego_pose.json"):
                if pose["token"] in needed:
                    self._poses[pose["token"]] = pose
            missing = needed - self._poses.keys()
            if missing:
                raise ValueError(f"Missing ego poses for LiDAR sweeps: {sorted(missing)}")
        result = []
        for record in records:
            pose = self._poses[record["pose_token"]]
            calibration = self._calibrations[record["calibration_token"]]
            result.append(
                _transform(pose["translation"], pose["rotation"])
                @ _transform(calibration["translation"], calibration["rotation"])
            )
        return result

    def _path(self, filename):
        relative = Path(filename)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Expected a dataset-relative LiDAR filename: {filename}")
        return self.reader.dataroot / relative

    def read(self, sample_token, sweeps=1):
        if isinstance(sweeps, (bool, np.bool_)) or not isinstance(sweeps, (int, np.integer)) or sweeps not in (1, 4):
            raise ValueError("sweeps must be 1 or 4")
        if sweeps == 1:
            return self.reader.read(sample_token)
        try:
            frame = self.reader._keyframes[sample_token]
        except KeyError:
            raise KeyError(f"No LIDAR_TOP keyframe for sample {sample_token!r}") from None
        db = self._metadata_db()
        records = {} if db is not None else self._stream_scene(frame.scene_token)
        chain, warning = self._chain(frame, db, records)
        world = self._world_transforms(chain, db)
        current_from_world = np.linalg.inv(world[0])
        point_parts = []
        sources = []
        for index, (record, world_from_source) in enumerate(zip(chain, world)):
            path = self._path(record["filename"])
            try:
                raw = read_lidar_bin(path)
            except FileNotFoundError as error:
                raise FileNotFoundError(
                    f"LiDAR sweep {record['token']} is missing: {path}; "
                    "install the sweep files or select the current sweep only"
                ) from error
            source_meta = {
                "sample_token": record["sample_token"], "sample_data_token": record["token"],
                "scene_token": record["scene_token"], "timestamp_us": record["timestamp_us"],
                "lidar_path": str(path), "coordinate_frame": "LIDAR_TOP", "version": self.reader.version,
            }
            point = {}
            source = {
                "sample_data_token": record["token"], "timestamp_us": record["timestamp_us"],
                "point_count": len(raw), "time_lag_s": (frame.timestamp_us - record["timestamp_us"]) / 1e6,
            }
            if self.reader.rgb_config is not None:
                projected = self._projector().colorize(raw, source_meta)
                point.update({
                    "color": np.ascontiguousarray(projected["color"], dtype=np.float32),
                    "color_valid": np.ascontiguousarray(projected["color_valid"], dtype=bool),
                    "point_timestamps_us": np.ascontiguousarray(projected["point_timestamps_us"], dtype=np.int64),
                })
                if point["color_valid"].shape != (len(raw),) or point["point_timestamps_us"].shape != (len(raw),):
                    raise ValueError("RGB projection must preserve every raw LiDAR row")
                source["rgb_projection"] = projected["provenance"]
            # RGB/timing above sees the original complete file. The rigid map
            # below changes only the viewer's coordinate representation.
            if index == 0:
                coord = np.ascontiguousarray(raw[:, :3])
            else:
                transform = current_from_world @ world_from_source
                coord = np.ascontiguousarray(
                    raw[:, :3].astype(np.float64) @ transform[:3, :3].T + transform[:3, 3],
                    dtype=np.float32,
                )
            point.update({
                "coord": coord, "strength": np.ascontiguousarray(raw[:, 3:4] / np.float32(255)),
                "sweep_index": np.full(len(raw), index, dtype=np.int64),
                "source_point_id": np.arange(len(raw), dtype=np.int64),
                "time_lag_s": np.full(len(raw), source["time_lag_s"], dtype=np.float32),
            })
            point_parts.append(point)
            sources.append(source)
        point = {key: np.ascontiguousarray(np.concatenate([part[key] for part in point_parts]))
                 for key in point_parts[0]}
        point.update({
            "origin_coord": point["coord"].copy(),
            "point_id": np.arange(len(point["coord"]), dtype=np.int64),
            "offset": np.array([len(point["coord"])], dtype=np.int64),
        })
        point["feat"] = build_input_features(point["coord"], point["strength"], point.get("color"))
        meta = {
            "sample_token": frame.sample_token, "sample_data_token": frame.sample_data_token,
            "scene_token": frame.scene_token, "timestamp_us": frame.timestamp_us,
            "lidar_path": str(frame.lidar_path), "coordinate_frame": "LIDAR_TOP", "version": self.reader.version,
            "sweeps_requested": 4, "sweeps_used": len(chain), "source_sweeps": sources,
            "aggregation_motion": "Ego-motion compensation only; moving objects may appear at several positions.",
        }
        if self.reader.rgb_config is not None:
            meta["rgb_projection"] = sources[0]["rgb_projection"]
        if warning is not None:
            meta["sweep_warning"] = warning
        return {"point": point, "meta": meta}
