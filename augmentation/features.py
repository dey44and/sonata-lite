"""Build point features with the normalization used by Sonata and Concerto.

Coordinates stay in the augmented metric scene frame.
Missing RGB is represented by black, rather than an additional input channel.
"""

import numpy as np


def _matrix(value, *, name, rows, width):
    array = np.asarray(value)
    if array.ndim != 2 or array.shape != (rows, width):
        raise ValueError(f"{name} must have shape ({rows}, {width})")
    if array.dtype.kind not in "fiu" or not np.isfinite(array).all():
        raise ValueError(f"{name} must contain finite real numbers")
    return array


def build_input_features(coord, strength, color=None):
    """Return contiguous float32 ``[XYZ, I]`` or ``[XYZ, I, RGB]`` rows.

    ``coord`` has shape (N, 3), normalized ``strength`` has shape (N, 1), and
    optional ``color`` has shape (N, 3) with raw RGB values in [0, 255]. RGB
    values may be fractional, for example after bilinear image sampling.
    Inputs are never modified. No per-scan coordinate normalization is applied.
    """
    coord = np.asarray(coord)
    if coord.ndim != 2 or coord.shape[1] != 3:
        raise ValueError("coord must have shape (N, 3)")
    count = len(coord)
    coord = _matrix(coord, name="coord", rows=count, width=3)
    strength = _matrix(strength, name="strength", rows=count, width=1)
    if np.any((strength < 0) | (strength > 1)):
        raise ValueError("strength must already be normalized to [0, 1]")
    fields = [coord, strength]
    # Verify if the colors are stored as RGB values between 0 and 255, then divide their values by 255.
    if color is not None:
        color = _matrix(color, name="color", rows=count, width=3)
        if np.any((color < 0) | (color > 255)):
            raise ValueError("color must contain raw RGB values in [0, 255]")
        fields.append(color.astype(np.float32) / np.float32(255))
    with np.errstate(over="ignore", invalid="ignore"):
        features = np.ascontiguousarray(np.concatenate(fields, axis=1), dtype=np.float32)
    # Check for infinite values
    if not np.isfinite(features).all():
        raise ValueError("input features cannot be represented as finite float32")
    return features
