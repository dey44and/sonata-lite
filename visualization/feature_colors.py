"""Project and compare encoder features in the viewer's voxel order."""

from threading import Lock

import numpy as np


# Weights for successive RGB triplets of principal components, then brightness.
PCA_STYLES = {
    "sonata": ((0.6, 0.4), 1.2),
    "utonia": ((0.4, 0.2, 0.0, 0.4), 1.0),
}

# ColorBrewer Spectral in reverse order, as used in Sonata's similarity demo.
SPECTRAL_REVERSED = np.array(
    [
        [94, 79, 162], [50, 136, 189], [102, 194, 165], [171, 221, 164],
        [230, 245, 152], [255, 255, 191], [254, 224, 139], [253, 174, 97],
        [244, 109, 67], [213, 62, 79], [158, 1, 66],
    ],
    dtype=np.float32,
) / 255


def pca_colors(features, *, style="sonata"):
    """Map encoder features to RGB using the Sonata or Utonia outdoor blend."""
    weights, brightness = PCA_STYLES[style]
    components = 3 * len(weights)
    count, channels = features.shape
    rank = min(count - 1, channels, components)
    if rank <= 0:
        return np.full((count, 3), 0.5, dtype=np.float32)

    centered = features - features.mean(axis=0, dtype=np.float64).astype(features.dtype)
    if min(count, channels) <= components:
        _, _, vectors = np.linalg.svd(centered, full_matrices=False)
    else:
        # Randomized range finder with fixed seed and five power iterations.
        rng = np.random.default_rng(53124)
        sketch = rng.standard_normal((channels, rank), dtype=np.float32)
        basis, _ = np.linalg.qr(centered @ sketch)
        for _ in range(5):
            axes, _ = np.linalg.qr(centered.T @ basis)
            basis, _ = np.linalg.qr(centered @ axes)
        _, _, vectors = np.linalg.svd(basis.T @ centered, full_matrices=False)

    vectors = vectors[:rank]
    # Fix the arbitrary component signs so reopening a view preserves its colors.
    pivots = np.argmax(np.abs(vectors), axis=1)
    vectors *= np.sign(vectors[np.arange(rank), pivots])[:, None]
    projection = np.zeros((count, components), dtype=np.float32)
    projection[:, :rank] = centered @ vectors.T
    triplets = projection.reshape(count, len(weights), 3)
    rgb = sum(weight * triplets[:, group] for group, weight in enumerate(weights) if weight)
    rgb -= rgb.min(axis=0)
    span = rgb.max(axis=0)
    rgb = np.divide(rgb * brightness, span, out=np.full_like(rgb, 0.5), where=span > 1e-6)
    return np.clip(rgb, 0, 1)


def similarity_colors(scores):
    """Apply Sonata-style contrast using the median and top score percentiles."""
    median, highlight, top = np.quantile(scores, [0.5, 0.90, 0.98])
    relative = scores - highlight
    below = relative < 0
    relative[below] /= max(highlight - median, 1e-6)
    relative[~below] /= max(top - highlight, 1e-6)
    scaled = 1 / (1 + np.exp(-np.clip(relative, -30, 30)))
    scaled[below] *= 0.9
    palette_positions = np.linspace(0, 1, len(SPECTRAL_REVERSED))
    return np.column_stack(
        [np.interp(scaled, palette_positions, channel) for channel in SPECTRAL_REVERSED.T]
    )


class FeatureColors:
    """Run the backbone once per view, retaining features for subsequent picks."""

    def __init__(self, points, extract, *, pca_style="sonata"):
        if pca_style not in PCA_STYLES:
            raise ValueError(f"Unknown PCA style: {pca_style}")
        self.points = points
        self.extract = extract
        self.pca_style = pca_style
        self.features = {}
        self.pca = {}
        self.lock = Lock()

    def get(self, view, point):
        with self.lock:
            if view not in self.features:
                source = self.points[view]
                features = np.asarray(self.extract(source), dtype=np.float32, order="C")
                if features.ndim != 2 or features.shape[0] != len(source["coord"]):
                    raise ValueError("Expected one feature vector per displayed voxel")
                if not features.shape[1] or not np.isfinite(features).all():
                    raise ValueError("The backbone returned empty or nonfinite features")
                norms = np.linalg.norm(features, axis=1)
                inverse = np.divide(1, norms, out=np.zeros_like(norms), where=norms > 0)
                self.features[view] = (features, inverse)

            features, inverse = self.features[view]
            if point is None:
                if view not in self.pca:
                    self.pca[view] = pca_colors(features, style=self.pca_style).tolist()
                return {
                    "colors": self.pca[view],
                    "channels": features.shape[1],
                    "style": self.pca_style,
                }

        query = features[point] * inverse[point]
        scores = np.clip((features @ query) * inverse, -1, 1)
        return {"colors": similarity_colors(scores).tolist()}
