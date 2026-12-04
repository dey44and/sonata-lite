"""Reader, feature packing and configuration checks for optional camera RGB."""

import json
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
import pytest

from augmentation import NuScenesSSLViews
from builder import build_transform
from datasets import NuScenesKeyframeReader


@pytest.fixture
def rgb_scan(tmp_path):
    metadata = tmp_path / "v1.0-mini"
    metadata.mkdir()
    raw = np.array([[1, 2, 3, 255, 31], [4, 5, 6, 127.5, 0]], dtype=np.float32)
    raw.tofile(tmp_path / "scan.bin")
    tables = {
        "sensor": [{"token": "lidar", "channel": "LIDAR_TOP", "modality": "lidar"}],
        "calibrated_sensor": [{"token": "calib", "sensor_token": "lidar"}],
        "sample": [{"token": "sample", "scene_token": "scene"}],
        "sample_data": [{"token": "scan", "sample_token": "sample", "calibrated_sensor_token": "calib",
                         "filename": "scan.bin", "timestamp": 1_500_000_000_050_000, "is_key_frame": True}],
    }
    for table, rows in tables.items():
        (metadata / f"{table}.json").write_text(json.dumps(rows))
    return tmp_path, raw


def test_reader_passes_raw_order_to_projection_and_normalizes_once(rgb_scan, monkeypatch):
    root, raw = rgb_scan
    calls = []

    class Projector:
        def __init__(self, dataroot, version, **options):
            calls.append((dataroot, version, options))

        def colorize(self, points, meta):
            np.testing.assert_array_equal(points, raw)
            assert meta["sample_data_token"] == "scan"
            return {
                "color": np.array([[255, 127.5, 0], [0, 0, 0]], dtype=np.float32),
                "color_valid": np.array([True, False]),
                "point_timestamps_us": np.array([1_500_000_000_010_001, 1_500_000_000_020_003]),
                "provenance": {"timing_model": "fixture"},
            }

    module = ModuleType("datasets.nuscenes_rgb")
    module.NuScenesRGBProjector = Projector
    monkeypatch.setitem(sys.modules, "datasets.nuscenes_rgb", module)
    reader = NuScenesKeyframeReader(root, rgb={"enabled": True, "max_time_delta_us": 12_345})
    assert reader.feature_dim == 7
    item = reader.read("sample")
    point = item["point"]
    np.testing.assert_array_equal(point["feat"], [[1, 2, 3, 1, 1, .5, 0], [4, 5, 6, .5, 0, 0, 0]])
    np.testing.assert_array_equal(point["origin_coord"], raw[:, :3])
    np.testing.assert_array_equal(point["point_id"], [0, 1])
    assert point["point_timestamps_us"].dtype == np.int64
    assert len(point["coord"]) == len(raw)
    assert item["meta"]["rgb_projection"] == {"timing_model": "fixture"}
    reader.read("sample")
    assert calls == [(root, "v1.0-mini", {"max_time_delta_us": 12_345})]


@pytest.mark.parametrize("options", [None, False, {"enabled": False}])
def test_opt_out_preserves_four_channel_input_without_projection(rgb_scan, options):
    reader = NuScenesKeyframeReader(rgb_scan[0], rgb=options)
    assert reader.feature_dim == 4
    point = reader.read("sample")["point"]
    assert point["feat"].shape == (2, 4)
    assert "color" not in point
    assert reader._rgb_projector is None


@pytest.mark.parametrize("options", [{"unknown": 2}, {"enabled": "true"}, "rgb", 1])
def test_invalid_rgb_options_fail_during_reader_creation(rgb_scan, options):
    with pytest.raises(ValueError):
        NuScenesKeyframeReader(rgb_scan[0], rgb=options)


def test_rgb_views_collate_seven_channels_without_diagnostic_arrays():
    from trainer.data import collate_ssl_views

    coord = np.column_stack((np.arange(20), np.zeros((20, 2)))).astype(np.float32)
    color = np.tile([255., 127.5, 0.], (20, 1)).astype(np.float32)
    item = {"point": {"coord": coord, "origin_coord": coord.copy(),
                      "strength": np.full((20, 1), .5, dtype=np.float32), "color": color,
                      "color_valid": np.ones(20, dtype=bool)}, "meta": {}}
    result = NuScenesSSLViews(max_size=20, jitter_sigma=0, mask_jitter=0)(item)
    result["training_step"] = 0
    packed = collate_ssl_views([result])
    for group in ("global", "masked_global", "local"):
        features = packed[group]["feat"].numpy()
        assert features.shape[1] == 7
        np.testing.assert_array_equal(features[:, 3:], np.tile([.5, 1., .5, 0.], (len(features), 1)))
        assert "color_valid" not in packed[group]


def test_seven_channel_config_builds_and_keeps_legacy_recipe():
    config_dir = Path(__file__).resolve().parents[1] / "configs"
    old = json.loads((config_dir / "nuscenes_ssl_litept_s_mig71.json").read_text())
    new = json.loads((config_dir / "nuscenes_ssl_litept_s_rgb_mig71.json").read_text())
    assert new["model"]["backbone"]["in_channels"] == 7
    assert old["model"]["backbone"]["in_channels"] == 4
    for key in ("batch_size", "epochs", "total_steps", "optimizer", "lr_schedule"):
        assert new[key] == old[key]
    assert new["output_dir"] != old["output_dir"]
    augment = build_transform(new["dataset"]["augmentation"])
    assert isinstance(augment, NuScenesSSLViews)


def test_trainer_rejects_reader_backbone_channel_mismatch(tmp_path):
    from torch import nn
    from trainer.engine import SSLTrainer

    class Dataset:
        feature_dim = 7

    config = {"total_steps": 1, "device": "cpu", "output_dir": str(tmp_path),
              "model": {"backbone": {"in_channels": 4}}, "dataset": {}}
    with pytest.raises(ValueError, match="7 input channels.*in_channels=4"):
        SSLTrainer(config, model=nn.Linear(7, 2), dataset=Dataset())


def test_actual_seven_channel_input_embedding_and_mask_boundary():
    import torch
    from litept_v1 import LitePT

    # Stop before SpConv's CUDA kernel while exercising the actual seven-channel
    # pre-embedding and sparse-feature mask replacement, rather than a toy stem.
    model = LitePT(in_channels=7, stride=(), enc_depths=(0,), enc_channels=(36,),
                   enc_num_head=(2,), enc_patch_size=(16,), enc_conv=(False,),
                   enc_attn=(False,), enc_rope_freq=(100.,), enc_mode=True).eval()
    captured = []

    class ReachedStem(Exception):
        pass

    def stop_before_spatial_kernel(_module, inputs):
        point = inputs[0]
        captured.append((point.feat.detach().clone(), point.sparse_conv_feat.features.detach().clone()))
        raise ReachedStem

    grid = torch.tensor([[10, 10, 10], [11, 10, 10], [10, 11, 10], [11, 11, 10]])
    features = torch.tensor([[1., 1., 1., .5, .2, .3, .4]]).repeat(4, 1)
    mask = torch.tensor([False, True, True, False])
    handle = model.embedding.register_forward_pre_hook(stop_before_spatial_kernel)
    try:
        for change in (0., .5):
            changed = features.clone()
            changed[:, 4:] += change
            with pytest.raises(ReachedStem):
                model({"feat": changed, "coord": grid.float() * .1, "grid_coord": grid,
                       "grid_size": .1, "offset": torch.tensor([4]), "mask": mask})
    finally:
        handle.remove()
    first, second = captured[0][0], captured[1][0]
    assert first.shape == (4, 36)
    assert not torch.equal(first[~mask], second[~mask])
    torch.testing.assert_close(first[mask], second[mask], rtol=0, atol=0)
    for dense, sparse in captured:
        torch.testing.assert_close(dense, sparse, rtol=0, atol=0)
