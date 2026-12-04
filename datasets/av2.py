"""Argoverse 2 Sensor sweeps, recorded timing and optional camera RGB.

Native Feather schema and reference-ego convention follow the AV2 SDK:
https://github.com/argoverse/av2-api/blob/b7321d1f71f6ce0ecdd151f4f2b648338c191edd/src/av2/structures/sweep.py
Coloring geometry is adapted independently from the local motion-and-detection
visual_utils/argoverse loader. No external project is imported at runtime.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
from numbers import Integral, Real
import os
from pathlib import Path
import tempfile
import zipfile

import numpy as np

from .camera_projection import CameraObservation, project_camera_rgb

__all__ = ["AV2Reader", "AV2_RING_CAMERAS", "read_av2_feather"]

AV2_RING_CAMERAS = (
    "ring_front_center", "ring_front_left", "ring_front_right",
    "ring_rear_left", "ring_rear_right", "ring_side_left", "ring_side_right",
)
_AV2_CAMERAS = AV2_RING_CAMERAS + ("stereo_front_left", "stereo_front_right")

_POINT_COLUMNS = ("x", "y", "z", "intensity", "laser_number", "offset_ns")
_POSE_COLUMNS = ("qw", "qx", "qy", "qz", "tx_m", "ty_m", "tz_m")
_ALGORITHM = "sonata-lite.av2.recorded-time-rgb.v2"


def _read_table(path, columns):
    try:
        from pyarrow.feather import read_table
    except ImportError as error:
        raise ImportError("AV2 Feather input requires PyArrow; install requirements-av2.txt") from error
    table = read_table(path, columns=list(columns), memory_map=True, use_threads=False)
    if any(table[column].null_count for column in columns):
        raise ValueError(f"AV2 sensor fields contain null values: {path}")
    return table


def _transform(row):
    quaternion = np.array([row[key] for key in _POSE_COLUMNS[:4]], dtype=np.float64)
    translation = np.array([row[key] for key in _POSE_COLUMNS[4:]], dtype=np.float64)
    norm = np.linalg.norm(quaternion)
    if not np.isfinite(quaternion).all() or not np.isfinite(translation).all() or norm < 1e-12:
        raise ValueError("AV2 poses require finite translations and nonzero quaternions")
    w, x, y, z = quaternion / norm
    result = np.eye(4)
    result[:3, :3] = [[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]]
    result[:3, 3] = translation
    return result


def _identity(path):
    stat = path.stat()
    # Permission/ownership changes must not invalidate training data caches.
    return [str(path), stat.st_size, stat.st_mtime_ns]


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read_av2_feather(path):
    """Decode every native row without filtering or reordering it.

    XYZ is already ego-motion compensated into the sweep-reference ego frame.
    Recorded signed offsets are deltas from the filename reference timestamp;
    native returns can precede that timestamp slightly. Preserve those deltas
    for exposure selection, without applying a second geometric deskew.
    """
    path = Path(path)
    table = _read_table(path, _POINT_COLUMNS)
    values = {name: table[name].to_numpy(zero_copy_only=False) for name in _POINT_COLUMNS}
    coord = np.ascontiguousarray(np.column_stack([values[name] for name in ("x", "y", "z")]), dtype=np.float32)
    if not len(coord) or not np.isfinite(coord).all():
        raise ValueError(f"AV2 scan must contain nonempty finite XYZ: {path}")
    strength = np.asarray(values["intensity"])
    laser = np.asarray(values["laser_number"])
    offsets = np.asarray(values["offset_ns"])
    if strength.dtype.kind not in "iuf" or not np.isfinite(strength).all() or np.any((strength < 0) | (strength > 255)):
        raise ValueError(f"AV2 intensity must be in [0,255]: {path}")
    if laser.dtype.kind not in "iu" or np.any(laser > 63) or np.any(laser < 0):
        raise ValueError(f"AV2 laser numbers must be integers in [0,63]: {path}")
    if offsets.dtype.kind not in "iu" or np.any(offsets > np.iinfo(np.int64).max):
        raise ValueError(f"AV2 point offsets must be integer nanoseconds representable as int64: {path}")
    return {"coord": coord,
            "strength": np.ascontiguousarray(strength[:, None], dtype=np.float32) / np.float32(255),
            "laser_number": np.ascontiguousarray(laser, dtype=np.int64),
            "offset_ns": np.ascontiguousarray(offsets, dtype=np.int64)}


@dataclass(frozen=True)
class _Scan:
    log_id: str
    timestamp_ns: int
    path: Path
    index: int


@dataclass(frozen=True)
class _Camera:
    intrinsics: np.ndarray
    ego_from_camera: np.ndarray
    width: int
    height: int


class AV2Reader:
    """Read one reference scan and optional past sweeps from one official split.

    ``sweeps`` counts the current scan as well as previous scans. All support
    frames remain in the same log and within ``max_sweep_age_s``. They are
    colored in their own native frame, then rigidly aligned to the anchor ego
    frame. Single-sweep reads without RGB do not require poses/calibration.
    Raw colors are [0,255], missing colors black; model features normalize RGB
    once and intensity by 255. Per-point ``frame_id=0`` identifies the anchor.
    RGB uses the seven ring cameras by default. ``rgb.cameras`` can select a
    nonempty subset of named AV2 cameras; stereo cameras require explicit opt-in.
    """

    def __init__(self, dataroot, *, split="train", rgb=None, sweeps=1,
                 max_sweep_age_s=0.3, log_ids: Sequence[str] | None = None,
                 max_samples=None):
        root = Path(dataroot).expanduser().resolve()
        if not root.is_dir():
            raise NotADirectoryError(root)
        if split not in ("train", "val", "test"):
            raise ValueError("AV2 split must be train, val or test")
        if isinstance(sweeps, bool) or not isinstance(sweeps, Integral) or sweeps < 1:
            raise ValueError("sweeps must be a positive integer including the current scan")
        if (isinstance(max_sweep_age_s, bool) or not isinstance(max_sweep_age_s, Real)
                or not np.isfinite(max_sweep_age_s) or max_sweep_age_s < 0):
            raise ValueError("max_sweep_age_s must be finite and nonnegative")
        if max_samples is not None and (isinstance(max_samples, bool) or not isinstance(max_samples, Integral) or max_samples < 1):
            raise ValueError("max_samples must be a positive integer")
        if (root / "sensor").is_dir():
            root = root / "sensor"
        if (root / split).is_dir():
            split_root = root / split
        elif root.name == split:
            split_root, root = root, root.parent
        else:
            raise ValueError(f"AV2 root must contain the requested official {split!r} split")
        self.dataroot, self.split = root, split
        self.sweeps, self.max_sweep_age_s = int(sweeps), float(max_sweep_age_s)
        self.rgb_config = self._rgb_options(rgb)
        if isinstance(log_ids, (str, bytes)):
            raise ValueError("log_ids must be a sequence of log names, not a string")
        requested = None if log_ids is None else set(log_ids)
        if requested is not None and (not requested or any(not isinstance(value, str) or Path(value).name != value for value in requested)):
            raise ValueError("log_ids must be a nonempty sequence of log directory names")
        logs = {directory.name: directory for directory in sorted(split_root.iterdir())
                if directory.is_dir() and (directory / "sensors/lidar").is_dir()}
        if requested is not None:
            missing = requested - logs.keys()
            if missing:
                raise ValueError(f"AV2 logs absent from split {split}: {sorted(missing)}")
            logs = {name: directory for name, directory in logs.items() if name in requested}
        self._logs = logs
        self._timelines = {}
        self._scans = {}
        for log_id, directory in logs.items():
            timed = []
            for path in (directory / "sensors/lidar").glob("*.feather"):
                try:
                    timestamp = int(path.stem)
                except ValueError as error:
                    raise ValueError(f"Invalid AV2 LiDAR timestamp: {path}") from error
                if timestamp < 0 or timestamp > np.iinfo(np.int64).max:
                    raise ValueError(f"Invalid AV2 LiDAR timestamp: {path}")
                timed.append((timestamp, path))
            timed.sort()
            if len({timestamp for timestamp, _ in timed}) != len(timed):
                raise ValueError(f"Duplicate AV2 LiDAR timestamps in {directory}")
            frames = tuple(_Scan(log_id, timestamp, path, index) for index, (timestamp, path) in enumerate(timed))
            self._timelines[log_id] = frames
            self._scans.update((f"{log_id}/{frame.timestamp_ns}", frame) for frame in frames)
        self.sample_tokens = tuple(self._scans)
        if max_samples is not None:
            self.sample_tokens = self.sample_tokens[:int(max_samples)]
        if not self.sample_tokens:
            raise ValueError(f"No AV2 LiDAR scans in split {split}")
        self._anchor_tokens = frozenset(self.sample_tokens)
        self._metadata_cache = OrderedDict()
        self._image_cache = OrderedDict()

    @staticmethod
    def _rgb_options(rgb):
        if rgb is None or rgb is False:
            return None
        options = {} if rgb is True else dict(rgb) if isinstance(rgb, Mapping) else None
        if options is None:
            raise ValueError("rgb must be a boolean or options mapping")
        enabled = options.pop("enabled", True)
        if type(enabled) is not bool:
            raise ValueError("rgb.enabled must be boolean")
        allowed = {"cache_dir", "max_time_delta_us", "occlusion_tolerance_m", "cameras"}
        if set(options) - allowed:
            raise ValueError(f"Unknown AV2 RGB options: {sorted(set(options)-allowed)}")
        if not enabled:
            return None
        cameras = options.get("cameras", AV2_RING_CAMERAS)
        if (isinstance(cameras, (str, bytes)) or not isinstance(cameras, Sequence)
                or not cameras or any(not isinstance(name, str) for name in cameras)):
            raise ValueError("rgb.cameras must be a nonempty sequence of AV2 camera names")
        if len(set(cameras)) != len(cameras):
            raise ValueError("rgb.cameras must not contain duplicate camera names")
        if set(cameras) - set(_AV2_CAMERAS):
            raise ValueError(f"Unknown AV2 RGB cameras: {sorted(set(cameras)-set(_AV2_CAMERAS))}")
        # A canonical order also makes overlap ties and cache identities
        # independent of the order a config happens to list the same cameras.
        options["cameras"] = tuple(name for name in _AV2_CAMERAS if name in cameras)
        options.setdefault("max_time_delta_us", 25000)
        options.setdefault("occlusion_tolerance_m", .2)
        gap, tolerance = options["max_time_delta_us"], options["occlusion_tolerance_m"]
        if isinstance(gap, bool) or not isinstance(gap, Integral) or gap < 0:
            raise ValueError("max_time_delta_us must be a nonnegative integer")
        if isinstance(tolerance, bool) or not isinstance(tolerance, Real) or not np.isfinite(tolerance) or tolerance < 0:
            raise ValueError("occlusion_tolerance_m must be finite and nonnegative")
        options["max_time_delta_us"], options["occlusion_tolerance_m"] = int(gap), float(tolerance)
        if options.get("cache_dir") is not None:
            options["cache_dir"] = str(Path(options["cache_dir"]).expanduser().resolve())
        return options

    @property
    def feature_dim(self):
        return 7 if self.rgb_config is not None else 4

    def __len__(self):
        return len(self.sample_tokens)

    def __getstate__(self):
        state = self.__dict__.copy()
        state.update(_metadata_cache=OrderedDict(), _image_cache=OrderedDict())
        return state

    def _metadata(self, log_id):
        if log_id not in self._metadata_cache:
            directory = self._logs[log_id]
            pose_path = directory / "city_SE3_egovehicle.feather"
            rows = _read_table(pose_path, ("timestamp_ns", *_POSE_COLUMNS)).to_pylist()
            poses = {}
            for row in rows:
                timestamp = int(row["timestamp_ns"])
                if timestamp in poses:
                    raise ValueError(f"Duplicate AV2 ego pose timestamp in {pose_path}")
                poses[timestamp] = _transform(row)
            if not poses:
                raise ValueError(f"No AV2 ego poses in {pose_path}")
            cameras, image_times, image_paths = {}, {}, {}
            identities = [_identity(pose_path)]
            if self.rgb_config is not None:
                extrinsic_path = directory / "calibration/egovehicle_SE3_sensor.feather"
                intrinsic_path = directory / "calibration/intrinsics.feather"
                selected = self.rgb_config["cameras"]
                transforms = {}
                for row in _read_table(extrinsic_path, ("sensor_name", *_POSE_COLUMNS)).to_pylist():
                    name = row["sensor_name"]
                    if name not in selected:
                        continue
                    if name in transforms:
                        raise ValueError(f"Duplicate AV2 camera extrinsics: {name}")
                    transforms[name] = _transform(row)
                columns = ("sensor_name", "fx_px", "fy_px", "cx_px", "cy_px", "width_px", "height_px")
                intrinsic_rows = {}
                for row in _read_table(intrinsic_path, columns).to_pylist():
                    name = row["sensor_name"]
                    if name not in selected:
                        continue
                    if name in intrinsic_rows:
                        raise ValueError(f"Duplicate AV2 camera intrinsics: {name}")
                    intrinsic_rows[name] = row
                for name in selected:
                    if name not in intrinsic_rows:
                        raise ValueError(f"Selected AV2 camera lacks intrinsics: {name}")
                    row = intrinsic_rows[name]
                    image_dir = directory / "sensors/cameras" / name
                    if not image_dir.is_dir():
                        raise FileNotFoundError(f"AV2 RGB camera directory is missing: {image_dir}")
                    if name not in transforms:
                        raise ValueError(f"AV2 camera lacks extrinsics: {name}")
                    intrinsics = np.array([[row["fx_px"], 0, row["cx_px"]],
                                           [0, row["fy_px"], row["cy_px"]], [0, 0, 1]], dtype=np.float64)
                    # AV2 distributes undistorted images; use the SDK's pinhole
                    # matrix without reapplying calibration distortion terms.
                    # https://argoverse.github.io/user-guide/datasets/sensor.html
                    cameras[name] = _Camera(intrinsics, transforms[name], int(row["width_px"]), int(row["height_px"]))
                    paths = {}
                    for path in image_dir.iterdir():
                        if path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                            continue
                        stamp = int(path.stem)
                        if stamp < 0 or stamp in paths:
                            raise ValueError(f"Invalid or duplicate AV2 camera timestamp in {image_dir}")
                        paths[stamp] = path
                    if not paths:
                        raise FileNotFoundError(f"No AV2 RGB camera images in {image_dir}")
                    image_paths[name] = paths
                    image_times[name] = tuple(sorted(paths))
                if not cameras:
                    raise ValueError(f"No calibrated AV2 RGB cameras in {directory}")
                identities.extend((_identity(extrinsic_path), _identity(intrinsic_path)))
            self._metadata_cache[log_id] = (poses, cameras, image_times, image_paths, identities)
            if len(self._metadata_cache) > 3:
                self._metadata_cache.popitem(last=False)
        self._metadata_cache.move_to_end(log_id)
        return self._metadata_cache[log_id]

    def _load_image(self, path):
        identity = _identity(path)
        if path not in self._image_cache or self._image_cache[path][0] != identity:
            from PIL import Image
            with Image.open(path) as image:
                self._image_cache[path] = (identity, np.asarray(image.convert("RGB"), dtype=np.uint8))
            if len(self._image_cache) > 8:
                self._image_cache.popitem(last=False)
        self._image_cache.move_to_end(path)
        return self._image_cache[path][1]

    def _colorize(self, frame, raw, point_times_ns):
        poses, cameras, image_times, image_paths, identities = self._metadata(frame.log_id)
        if frame.timestamp_ns not in poses:
            raise ValueError(f"AV2 LiDAR reference pose is missing: {frame.log_id}/{frame.timestamp_ns}")
        options = self.rgb_config
        gap_ns = options["max_time_delta_us"] * 1000
        lower, upper = int(point_times_ns.min()) - gap_ns, int(point_times_ns.max()) + gap_ns
        observations = []
        image_identities = []
        for name, camera in cameras.items():
            times = image_times[name]
            selected = times[bisect_left(times, lower):bisect_right(times, upper)]
            for stamp in selected:
                if stamp not in poses:
                    raise ValueError(f"AV2 camera exposure pose is missing: {name}/{stamp}")
                path = image_paths[name][stamp]
                observations.append(CameraObservation(name, stamp // 1000, path, camera.intrinsics,
                                                      poses[stamp] @ camera.ego_from_camera,
                                                      camera.width, camera.height))
                image_identities.append(_identity(path))
        raw_hash = hashlib.sha256()
        raw_hash.update(raw["coord"].tobytes())
        raw_hash.update(point_times_ns.tobytes())
        signature = _digest({"algorithm": _ALGORITHM, "source": _identity(frame.path),
                             "rows": raw_hash.hexdigest(), "metadata": identities,
                             "images": image_identities, "cameras": options["cameras"],
                             "max_time_delta_us": options["max_time_delta_us"],
                             "occlusion_tolerance_m": options["occlusion_tolerance_m"]})
        cache = None
        if options.get("cache_dir"):
            namespace = _digest([str(self.dataroot), self.split, options["cameras"]])[:16]
            cache = Path(options["cache_dir"]) / namespace / frame.log_id / f"{frame.timestamp_ns}.npz"
            if cache.exists():
                try:
                    with np.load(cache, allow_pickle=False) as saved:
                        color, valid = saved["color"], saved["color_valid"]
                        if (str(saved["signature"].item()) == signature and color.shape == (len(raw["coord"]), 3)
                                and valid.shape == (len(color),) and valid.dtype == np.bool_
                                and np.isfinite(color).all() and np.all((color >= 0) & (color <= 255))
                                and np.all(color[~valid] == 0)):
                            return color.astype(np.float32), valid, True
                except (OSError, ValueError, KeyError, zipfile.BadZipFile, EOFError):
                    pass
        reference_pose = poses[frame.timestamp_ns]
        world = raw["coord"].astype(np.float64) @ reference_pose[:3, :3].T + reference_pose[:3, 3]
        colors, valid = project_camera_rgb(world, point_times_ns // 1000, observations,
                                          image_loader=self._load_image,
                                          max_time_delta_us=options["max_time_delta_us"],
                                          occlusion_tolerance_m=options["occlusion_tolerance_m"])
        colors = np.ascontiguousarray(colors * 255, dtype=np.float32)
        colors[~valid] = 0  # Shared projection kernel's display fallback is grey.
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            fd, name = tempfile.mkstemp(prefix=cache.name + ".", suffix=".tmp", dir=cache.parent)
            temporary = Path(name)
            try:
                with os.fdopen(fd, "wb") as stream:
                    np.savez_compressed(stream, color=colors, color_valid=valid, signature=signature)
                    stream.flush()
                    os.fsync(stream.fileno())
                temporary.replace(cache)
            finally:
                temporary.unlink(missing_ok=True)
        return colors, valid, False

    def read(self, sample_token):
        if sample_token not in self._anchor_tokens:
            raise KeyError(f"No AV2 anchor {sample_token!r} in the selected {self.split} split")
        anchor = self._scans[sample_token]
        frames = [anchor]
        timeline = self._timelines[anchor.log_id]
        for index in range(anchor.index - 1, -1, -1):
            if len(frames) >= self.sweeps:
                break
            frame = timeline[index]
            if (anchor.timestamp_ns - frame.timestamp_ns) > self.max_sweep_age_s * 1e9:
                break
            frames.append(frame)
        poses = self._metadata(anchor.log_id)[0] if len(frames) > 1 else None
        if poses is not None and any(frame.timestamp_ns not in poses for frame in frames):
            raise ValueError(f"Missing AV2 sweep/reference pose in log {anchor.log_id}")
        anchor_from_city = np.linalg.inv(poses[anchor.timestamp_ns]) if poses is not None else None
        rows, cache_hits = [], []
        for frame_id, frame in enumerate(frames):
            raw = read_av2_feather(frame.path)
            offsets = raw["offset_ns"]
            if np.any(offsets < -frame.timestamp_ns):
                raise ValueError("AV2 acquisition timestamp must be nonnegative")
            if np.any(offsets > np.iinfo(np.int64).max - frame.timestamp_ns):
                raise ValueError("AV2 acquisition timestamp overflows int64")
            times = offsets + np.int64(frame.timestamp_ns)
            coord = raw["coord"]
            row = {"strength": raw["strength"], "laser_number": raw["laser_number"],
                   "point_timestamps_ns": times, "point_timestamps_us": times // 1000,
                   "frame_id": np.full(len(coord), frame_id, dtype=np.int64)}
            if self.rgb_config is not None:
                row["color"], row["color_valid"], hit = self._colorize(frame, raw, times)
                cache_hits.append(hit)
            if frame_id:
                transform = anchor_from_city @ poses[frame.timestamp_ns]
                coord = coord.astype(np.float64) @ transform[:3, :3].T + transform[:3, 3]
            row["coord"] = np.ascontiguousarray(coord, dtype=np.float32)
            rows.append(row)
        point = {key: np.ascontiguousarray(np.concatenate([row[key] for row in rows])) for key in rows[0]}
        point["origin_coord"] = point["coord"].copy()
        point["point_id"] = np.arange(len(point["coord"]), dtype=np.int64)
        point["offset"] = np.array([len(point["coord"])], dtype=np.int64)
        from augmentation.features import build_input_features
        point["feat"] = build_input_features(point["coord"], point["strength"], point.get("color"))
        metadata = {"sample_token": sample_token, "scene_token": anchor.log_id,
                    "log_id": anchor.log_id, "source": "av2", "dataset": "av2", "split": self.split,
                    "timestamp_ns": anchor.timestamp_ns, "timestamp_us": anchor.timestamp_ns // 1000,
                    "lidar_path": str(anchor.path), "coordinate_frame": "ego", "version": "av2-sensor",
                    "sweeps_requested": self.sweeps, "sweeps_used": len(frames),
                    "sweep_tokens": [f"{frame.log_id}/{frame.timestamp_ns}" for frame in frames],
                    "sweep_ages_s": [(anchor.timestamp_ns-frame.timestamp_ns)/1e9 for frame in frames],
                    "sweep_point_counts": [len(row["coord"]) for row in rows]}
        if self.rgb_config is not None:
            metadata["rgb_projection"] = {"algorithm": _ALGORITHM, "cache_hit": all(cache_hits),
                                           "cache_hits_by_sweep": cache_hits, "point_times": "recorded_offset_ns",
                                           "cameras": list(self.rgb_config["cameras"]),
                                           "max_time_delta_us": self.rgb_config["max_time_delta_us"],
                                           "occlusion_tolerance_m": self.rgb_config["occlusion_tolerance_m"]}
        return {"point": point, "meta": metadata}
