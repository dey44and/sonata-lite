"""Shared RGB modality dropout before teacher/student crop generation.

Follows the whole-cloud and point-level operations in Utonia's released
outdoor recipe, adapted to copy-on-write NumPy dictionaries and diagnostics:
https://github.com/Pointcept/Pointcept/blob/77f87abe69bf098ebccf3e9b08400963954af6ac/configs/utonia/pretrain-utonia-v1m1-0-base_stagev2.py
"""

from collections.abc import Mapping
from numbers import Real

import numpy as np


def _fraction(value, name):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Real)
        or not np.isfinite(value)
        or not 0 <= value <= 1
    ):
        raise ValueError(f"{name} must be a finite number in [0, 1]")
    return float(value)


class RGBDropout:
    """Zero RGB for the full cloud and/or an independently selected subset.

    ``probability`` is the chance of removing all RGB; ``point_probability``
    is the independent chance of selecting ``floor(point_ratio * N)`` rows
    uniformly without replacement. The point operation still draws when the
    whole-cloud operation fires, so its decision is independent. Probability
    zero consumes no random numbers. Raw color stays in [0,255]. Coordinates,
    intensity, point rows and the original camera-validity mask are preserved.

    ``__call__`` returns a point dictionary. ``apply`` additionally returns
    diagnostics; both leave input arrays untouched. ``color_dropped`` records
    deliberately selected rows, including selections already missing RGB.
    """

    def __init__(self, probability=0.0, point_probability=0.0, point_ratio=0.1):
        self.probability = _fraction(probability, "rgb_drop_probability")
        self.point_probability = _fraction(point_probability, "rgb_point_drop_probability")
        self.point_ratio = _fraction(point_ratio, "rgb_point_drop_ratio")

    @property
    def enabled(self):
        return self.probability > 0 or self.point_probability > 0

    def __call__(self, point):
        return self.apply(point)[0]

    def apply(self, point):
        if not self.enabled:
            return point, None
        if not isinstance(point, Mapping) or "color" not in point:
            raise ValueError("enabled RGB dropout requires point color")
        color = np.asarray(point["color"])
        if (
            color.ndim != 2 or color.shape[1] != 3
            or color.dtype.kind not in "fiu" or not np.isfinite(color).all()
            or np.any((color < 0) | (color > 255))
        ):
            raise ValueError("color must have shape (N, 3) with finite RGB in [0, 255]")
        count = len(color)
        previous = point.get("color_dropped", np.zeros(count, dtype=bool))
        previous = np.asarray(previous)
        if previous.shape != (count,) or previous.dtype != np.bool_:
            raise ValueError("color_dropped must be a boolean array shaped (N,)")
        valid = point.get("color_valid")
        if valid is not None:
            valid = np.asarray(valid)
            if valid.shape != (count,) or valid.dtype != np.bool_:
                raise ValueError("color_valid must be a boolean array shaped (N,)")

        whole = self.probability > 0 and np.random.random() < self.probability
        partial = self.point_probability > 0 and np.random.random() < self.point_probability
        dropped = previous.copy()
        if whole:
            dropped[:] = True
        partial_count = int(count * self.point_ratio) if partial else 0
        if partial_count:
            indices = np.random.choice(count, partial_count, replace=False)
            dropped[indices] = True
        output = dict(point)
        output["color"] = color.copy()
        output["color"][dropped] = 0
        output["color_dropped"] = dropped
        diagnostics = {
            "whole_cloud_probability": self.probability,
            "point_dropout_probability": self.point_probability,
            "point_drop_ratio": self.point_ratio,
            "whole_cloud_applied": bool(whole),
            "point_dropout_applied": bool(partial),
            "input_points": count,
            "partial_selected_points": partial_count,
            "selected_points": int(dropped.sum()),
            "selected_camera_valid_points": int((dropped & valid).sum()) if valid is not None else None,
        }
        return output, diagnostics
