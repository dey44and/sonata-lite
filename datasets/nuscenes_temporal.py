"""Optional reference-ego coordinates and past-sweep input for nuScenes SSL.

The legacy keyframe reader remains unchanged. This wrapper uses its anchor
index and the RGB projector's lazy SQLite metadata index, so adding historical
LiDAR does not load the complete ``sample_data`` table into every worker.
"""

from __future__ import annotations

from numbers import Integral, Real

import numpy as np

from augmentation.features import build_input_features
from .nuscenes import NuScenesKeyframeReader, read_lidar_bin
from .nuscenes_rgb import NuScenesRGBProjector


class NuScenesTemporalReader:
    """Read an anchor and optionally its preceding, pose-aligned LiDAR sweeps.

    ``sweeps`` counts the anchor itself: four means current + up to three past
    raw sweeps. Support sweeps must belong to the anchor's scene, follow its
    ``sample_data.prev`` chain and be no older than ``max_sweep_age_s``.
    Scene boundaries naturally produce fewer sweeps; scans are never padded.

    Each complete native sweep is colored before its coordinates are changed.
    nuScenes already deskews XYZ into that sweep's LiDAR-reference frame;
    alignment applies one rigid source-reference -> target-reference transform,
    without applying per-point ego motion again. ``frame_id`` is zero for
    anchor rows, then one, two, ... for retained preceding sweeps. Point IDs
    are unique within the aggregate. Feature intensity and RGB are normalized
    once, using the existing four/seven-channel feature builder.

    ``coordinate_frame='ego'`` produces reference-ego metric coordinates;
    ``'lidar'`` retains the anchor's LIDAR_TOP coordinate convention. Canonical
    coordinates are copied to ``origin_coord`` before augmentation. Official
    train/validation filtering is the dataset wrapper's responsibility; both
    anchors and their support sweeps always share a scene.
    """

    def __init__(self, dataroot, *, version="v1.0-trainval", rgb=None,
                 coordinate_frame="ego", sweeps=1, max_sweep_age_s=0.15,
                 metadata_cache_dir=None):
        if isinstance(sweeps, bool) or not isinstance(sweeps, Integral) or sweeps < 1:
            raise ValueError("sweeps must be a positive integer including the current scan")
        if (isinstance(max_sweep_age_s, bool)
                or not isinstance(max_sweep_age_s, Real)
                or not np.isfinite(max_sweep_age_s) or max_sweep_age_s < 0):
            raise ValueError("max_sweep_age_s must be finite and nonnegative")
        if coordinate_frame not in ("ego", "lidar"):
            raise ValueError("coordinate_frame must be 'ego' or 'lidar'")
        self.reader = NuScenesKeyframeReader(dataroot, version=version, rgb=rgb)
        self.dataroot, self.version = self.reader.dataroot, self.reader.version
        self.rgb_config = self.reader.rgb_config
        self._keyframes = self.reader._keyframes
        self.sample_tokens = self.reader.sample_tokens
        self.coordinate_frame = coordinate_frame
        self.sweeps = int(sweeps)
        self.max_sweep_age_s = float(max_sweep_age_s)
        self._max_age_us = int(round(self.max_sweep_age_s * 1_000_000))
        options = dict(self.reader.rgb_config or {})
        if metadata_cache_dir is not None:
            existing = options.get("metadata_cache_dir")
            if existing is not None and str(existing) != str(metadata_cache_dir):
                raise ValueError("Conflicting RGB and temporal metadata_cache_dir settings")
            options["metadata_cache_dir"] = metadata_cache_dir
        self._metadata = NuScenesRGBProjector(self.dataroot, self.version, **options)
        # A single metadata connection/projector is shared by the wrapper and
        # the legacy reader; its __getstate__ reopens SQLite on worker spawn.
        if self.reader.rgb_config is not None:
            self.reader._rgb_projector = self._metadata

    @property
    def feature_dim(self):
        return self.reader.feature_dim

    def __len__(self):
        return len(self.sample_tokens)

    def close(self):
        self._metadata.close()

    def _row(self, db, token):
        row = db.execute("SELECT * FROM data WHERE token=?", (token,)).fetchone()
        if row is None:
            raise ValueError(f"Missing nuScenes sample_data record {token!r}")
        if row["channel"] != "LIDAR_TOP":
            raise ValueError(f"Temporal support must be LIDAR_TOP, got {row['channel']!r}")
        return row

    def _frames(self, db, anchor):
        rows, seen = [anchor], {anchor["token"]}
        previous = anchor["previous_token"]
        while previous and len(rows) < self.sweeps:
            if previous in seen:
                raise ValueError("Cyclic nuScenes previous-sweep chain")
            seen.add(previous)
            row = self._row(db, previous)
            if row["scene_token"] != anchor["scene_token"]:
                break
            if row["timestamp_us"] >= rows[-1]["timestamp_us"]:
                raise ValueError("nuScenes previous-sweep timestamps must strictly decrease")
            if anchor["timestamp_us"] - row["timestamp_us"] > self._max_age_us:
                break
            rows.append(row)
            previous = row["previous_token"]
        return rows

    def read(self, sample_token):
        try:
            frame = self._keyframes[sample_token]
        except KeyError:
            raise KeyError(f"No LIDAR_TOP keyframe for sample {sample_token!r} in {self.version}") from None
        db = self._metadata._db()
        anchor = self._row(db, frame.sample_data_token)
        if anchor["sample_token"] != sample_token or anchor["scene_token"] != frame.scene_token:
            raise ValueError("Temporal anchor disagrees with the nuScenes keyframe index")
        anchor_ego_to_world = self._metadata._pose(db, anchor["pose_token"])
        _, anchor_sensor_to_ego = self._metadata._calibration(db, anchor["calibration_token"])
        target_to_world = anchor_ego_to_world
        if self.coordinate_frame == "lidar":
            target_to_world = target_to_world @ anchor_sensor_to_ego
        world_to_target = np.linalg.inv(target_to_world)
        frames = self._frames(db, anchor)
        coordinates, strengths, frame_ids = [], [], []
        colors, validity, times, rgb_provenance, records = [], [], [], [], []
        for frame_id, row in enumerate(frames):
            path = self._metadata._path(row["filename"])
            raw = read_lidar_bin(path)
            native_meta = {"sample_token": row["sample_token"], "sample_data_token": row["token"],
                           "scene_token": row["scene_token"], "timestamp_us": row["timestamp_us"],
                           "lidar_path": str(path)}
            if self.reader.rgb_config is not None:
                projected = self._metadata.colorize(raw, native_meta)
                colors.append(np.ascontiguousarray(projected["color"], dtype=np.float32))
                validity.append(np.ascontiguousarray(projected["color_valid"], dtype=bool))
                times.append(np.ascontiguousarray(projected["point_timestamps_us"], dtype=np.int64))
                rgb_provenance.append(projected["provenance"])
            if frame_id == 0 and self.coordinate_frame == "lidar":
                # Preserve bitwise native-coordinate parity for this mode.
                coord = raw[:, :3].copy()
            else:
                _, sensor_to_ego = self._metadata._calibration(db, row["calibration_token"])
                transform = world_to_target @ self._metadata._pose(db, row["pose_token"]) @ sensor_to_ego
                coord = raw[:, :3].astype(np.float64) @ transform[:3, :3].T + transform[:3, 3]
            coordinates.append(np.ascontiguousarray(coord, dtype=np.float32))
            strengths.append(np.ascontiguousarray(raw[:, 3:4] / np.float32(255)))
            frame_ids.append(np.full(len(raw), frame_id, dtype=np.int32))
            records.append({**native_meta, "frame_id": frame_id, "points": len(raw),
                            "age_s": (anchor["timestamp_us"] - row["timestamp_us"]) / 1_000_000})
        coord = np.ascontiguousarray(np.concatenate(coordinates))
        strength = np.ascontiguousarray(np.concatenate(strengths))
        point = {"coord": coord, "origin_coord": coord.copy(), "strength": strength,
                 "frame_id": np.concatenate(frame_ids),
                 "point_id": np.arange(len(coord), dtype=np.int64),
                 "offset": np.array([len(coord)], dtype=np.int64)}
        if colors:
            point.update(color=np.concatenate(colors), color_valid=np.concatenate(validity),
                         point_timestamps_us=np.concatenate(times))
        point["feat"] = build_input_features(coord, strength, point.get("color"))
        meta = {"sample_token": sample_token, "sample_data_token": frame.sample_data_token,
                "scene_token": frame.scene_token, "timestamp_us": frame.timestamp_us,
                "lidar_path": str(frame.lidar_path), "version": self.version,
                "coordinate_frame": "ego" if self.coordinate_frame == "ego" else "LIDAR_TOP",
                "source": "nuscenes", "dataset": "nuscenes",
                "sweeps_requested": self.sweeps, "sweeps_used": len(frames), "sweeps_actual": len(frames),
                "max_sweep_age_s": self.max_sweep_age_s, "sweep_frames": records,
                "temporal": {"frame_count": len(frames),
                             "frame_tokens": [row["token"] for row in frames],
                             "frame_timestamps_us": [row["timestamp_us"] for row in frames],
                             "frame_ages_s": [record["age_s"] for record in records]},
                "motion_compensation": "rigid_reference_pose_alignment; static world, no object-motion correction"}
        if rgb_provenance:
            meta["rgb_projection"] = rgb_provenance[0]
            meta["rgb_projection_sweeps"] = rgb_provenance
        return {"point": point, "meta": meta}
