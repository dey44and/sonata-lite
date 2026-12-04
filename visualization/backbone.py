"""Run LitePT on the viewer's existing sampled voxels and return aligned rows."""

from collections.abc import Mapping
import json
from pathlib import Path

import numpy as np


def load_backbone(checkpoint, *, config=None, device=None, source="student"):
    """Load a local SSL or standalone encoder and return a per-view extractor.

    The extractor accepts a sampled view and returns a float32 feature row for
    every displayed voxel, in the exact input order. It exposes the expected
    ``in_channels`` and any saved ``rgb_options`` for preparing the input.
    """
    import torch

    from builder import build_model
    from trainer.losses import up_cast

    if source not in ("teacher", "student"):
        raise ValueError("backbone source must be teacher or student")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type not in ("cpu", "cuda"):
        raise ValueError("LitePT inference requires a CPU or CUDA device")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")

    # Trainer checkpoints include NumPy's RNG state alongside the weights.
    checkpoint = torch.load(
        Path(checkpoint).expanduser(), map_location="cpu", weights_only=False
    )
    if not isinstance(checkpoint, Mapping):
        raise ValueError("expected a LitePT checkpoint containing a state dictionary")
    if config is None:
        config = checkpoint.get("backbone_config", checkpoint.get("config"))
    elif not isinstance(config, Mapping):
        config = json.loads(Path(config).expanduser().read_text())
    if not isinstance(config, Mapping):
        raise ValueError("a standalone LitePT checkpoint needs its backbone config")

    training_config = checkpoint.get("config")
    if not isinstance(training_config, Mapping):
        training_config = config
    dataset_config = training_config.get("dataset")
    rgb_config = dataset_config.get("rgb") if isinstance(dataset_config, Mapping) else None

    model_config = config.get("model", config)
    if not isinstance(model_config, Mapping):
        raise ValueError("checkpoint config must describe a LitePT model")
    backbone_config = model_config.get("backbone", model_config)
    if not isinstance(backbone_config, Mapping):
        raise ValueError("checkpoint config must describe a LitePT backbone")
    backbone_config = dict(backbone_config)
    if source == "teacher":
        backbone_config.update(model_config.get("teacher_custom") or {})
    backbone_config.setdefault("enc_mode", True)
    if not backbone_config["enc_mode"] or backbone_config.get("type") not in ("LitePT", "LitePT-v1"):
        raise ValueError("viewer features require an encoder-only LitePT backbone")
    backbone_config["shuffle_orders"] = False

    weights = checkpoint.get("model", checkpoint.get("state_dict", checkpoint))
    if not isinstance(weights, Mapping) or not all(isinstance(name, str) for name in weights):
        raise ValueError("checkpoint is missing the backbone state dictionary")
    if any(name.startswith(("teacher.backbone.", "student.backbone.")) for name in weights):
        prefix = f"{source}.backbone."
    elif any(name.startswith("backbone.") for name in weights):
        prefix = "backbone."
    else:
        prefix = ""
    if prefix:
        weights = {
            name[len(prefix):]: value for name, value in weights.items() if name.startswith(prefix)
        }
        if not weights:
            raise ValueError(f"SSL checkpoint is missing {source} backbone weights")

    backbone = build_model(backbone_config)
    backbone.load_state_dict(weights, strict=True)
    backbone.to(device).eval().requires_grad_(False)
    if device.type == "cpu":
        from spconv.constants import ALL_WEIGHT_IS_KRSC
        from spconv.core import ConvAlgo
        from spconv.pytorch.conv import SparseConvolution

        # CUDA builds default to an implicit GEMM that cannot run on CPU.
        # When both algorithms share a kernel layout, keep the weights as loaded.
        for module in backbone.modules():
            if isinstance(module, SparseConvolution):
                if module.algo != ConvAlgo.Native:
                    if not ALL_WEIGHT_IS_KRSC:
                        raise ValueError("CPU inference requires native SpConv or the shared kernel layout")
                    module.algo = ConvAlgo.Native
                # SpConv applies bias as a separate add in this path. Its fused
                # inference bias only works on CUDA; the convolution is unchanged.
                if module.bias is not None:
                    module.train()
    levels = model_config.get("up_cast_level", min(2, backbone.num_stages - 1))
    if not isinstance(levels, int) or not 0 <= levels < backbone.num_stages:
        raise ValueError("up_cast_level must fit the LitePT encoder hierarchy")
    amp_dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16}.get(config.get("amp"))
    use_amp = (
        device.type == "cuda" and amp_dtype is not None and model_config.get("backbone_amp", True)
    )
    in_channels = backbone_config.get("in_channels", 4)

    @torch.inference_mode()
    def infer(point):
        if "grid_coord" not in point or "grid_size" not in point:
            raise ValueError("backbone features require a voxel-sampled view")
        coord = point["coord"]
        rows = len(coord)
        if rows == 0:
            raise ValueError("backbone features require at least one occupied voxel")
        features = point.get("feat")
        if features is None:
            # The shared input was sampled before the crop feature transform.
            from augmentation.features import build_input_features

            features = build_input_features(coord, point["strength"], point.get("color"))
        if features.shape != (rows, in_channels):
            raise ValueError(f"the backbone expects {in_channels} input features per voxel")
        packed = {
            "coord": torch.as_tensor(coord, dtype=torch.float32, device=device),
            "grid_coord": torch.as_tensor(point["grid_coord"], dtype=torch.long, device=device),
            "grid_size": float(point["grid_size"]),
            "feat": torch.as_tensor(features, dtype=torch.float32, device=device),
            "offset": torch.tensor([rows], dtype=torch.long, device=device),
        }
        if "mask" in point:
            packed["mask"] = torch.as_tensor(point["mask"], dtype=torch.bool, device=device)

        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            encoded = backbone(packed)
        encoded = up_cast(encoded, levels)
        features = encoded["feat"].float()
        # Sonata broadcasts the concatenated representation through the remaining
        # pooling levels, keeping the original sampled-voxel order for point picking.
        while "pooling_parent" in encoded:
            features = features[encoded["pooling_inverse"].long()]
            encoded = encoded["pooling_parent"]
        if len(features) != rows or not torch.equal(encoded["grid_coord"], packed["grid_coord"]):
            raise ValueError("encoder features do not align with the displayed input voxels")
        if not bool(torch.isfinite(features).all()):
            raise ValueError("backbone produced nonfinite features")
        return features.cpu().numpy()

    infer.in_channels = in_channels
    infer.rgb_options = (
        {name: value for name, value in rgb_config.items() if name != "enabled"}
        if isinstance(rgb_config, Mapping) else {}
    )
    return infer
