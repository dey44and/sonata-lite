"""CLI overrides must reach source leaves and preserve mixture semantics."""

from copy import deepcopy
import json
import sys
from types import SimpleNamespace

import pytest
import torch

import train


def mixed_config():
    def leaf(reader_type, root):
        reader = {"type": reader_type, "dataroot": root}
        if reader_type == "NuScenesTemporalReader":
            reader["version"] = "v1.0-trainval"
        else:
            reader["split"] = "train"
        return {"type": "OutdoorSSLDataset", "reader": reader, "split": "train",
                "augmentation": {"type": "NuScenesSSLViews", "max_size": 16384,
                                 "mask_schedule": {"type": "MaskSchedule", "total_steps": 100}}}
    return {"total_steps": 100, "dataset": {"type": "MixedSSLDataset", "sources": [
        {"name": "nuscenes", "dataset": leaf("NuScenesTemporalReader", "/nuScenes")},
        {"name": "av2", "dataset": leaf("AV2Reader", "/av2"), "samples_per_epoch": 35000},
    ]}}


@pytest.fixture
def capture_trainer(monkeypatch):
    captured = {"built": False, "run": None, "loaded": None}
    def build(spec):
        captured["built"] = True
        captured["config"] = deepcopy(spec["config"])
        return SimpleNamespace(run=lambda **options: captured.update(run=options),
                               load_checkpoint=lambda path: captured.update(loaded=path))
    monkeypatch.setitem(sys.modules, "builder", SimpleNamespace(build_trainer=build))
    for key in ("WORLD_SIZE", "RANK", "LOCAL_RANK", "SONATA_STOP_FILE"):
        monkeypatch.delenv(key, raising=False)
    return captured


def invoke(tmp_path, config, arguments=()):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    train.main(["--config", str(path), *arguments])
    assert json.loads(path.read_text()) == config


def test_mixed_config_without_top_level_augmentation_reaches_trainer(tmp_path, capture_trainer):
    config = mixed_config()
    invoke(tmp_path, config, ["--stop-after", "2"])
    assert capture_trainer["config"] == config
    assert capture_trainer["run"] == {"stop_after": 2}


def test_steps_and_point_cap_update_all_mixed_source_leaves(tmp_path, capture_trainer):
    config = mixed_config()
    invoke(tmp_path, config, ["--steps", "78880", "--max-points", "1024"])
    actual = capture_trainer["config"]
    assert actual["total_steps"] == 78880
    assert "augmentation" not in actual["dataset"]
    assert actual["dataset"]["sources"][1]["samples_per_epoch"] == 35000
    for source in actual["dataset"]["sources"]:
        augmentation = source["dataset"]["augmentation"]
        assert augmentation["max_size"] == 1024
        assert augmentation["mask_schedule"]["total_steps"] == 78880


def test_recursive_nested_leaf_schedule_update(tmp_path, capture_trainer):
    config = mixed_config()
    config["dataset"]["sources"][1]["dataset"] = mixed_config()["dataset"]
    invoke(tmp_path, config, ["--steps", "500", "--max-points", "256"])
    actual = capture_trainer["config"]["dataset"]
    leaves = [actual["sources"][0]["dataset"],
              *[source["dataset"] for source in actual["sources"][1]["dataset"]["sources"]]]
    for leaf in leaves:
        assert leaf["augmentation"]["max_size"] == 256
        assert leaf["augmentation"]["mask_schedule"]["total_steps"] == 500


@pytest.mark.parametrize("arguments", [["--dataroot", "/new"], ["--version", "v1.0-mini"],
                                       ["--split", "val"], ["--max-samples", "3"]])
def test_ambiguous_mixture_overrides_fail_before_trainer(tmp_path, capture_trainer, capsys, arguments):
    with pytest.raises(SystemExit) as failure:
        invoke(tmp_path, mixed_config(), arguments)
    assert failure.value.code == 2
    assert "each source" in capsys.readouterr().err
    assert not capture_trainer["built"]


def test_standalone_outdoor_nuscenes_reader_overrides(tmp_path, capture_trainer):
    config = mixed_config()
    config["dataset"] = config["dataset"]["sources"][0]["dataset"]
    invoke(tmp_path, config, ["--dataroot", "/cluster/nuScenes", "--version", "v1.0-mini",
                              "--split", "mini_train", "--max-samples", "3", "--max-points", "128"])
    actual = capture_trainer["config"]["dataset"]
    assert actual["reader"]["dataroot"] == "/cluster/nuScenes"
    assert actual["reader"]["version"] == "v1.0-mini"
    assert "dataroot" not in actual and "version" not in actual
    assert actual["split"] == "mini_train" and actual["max_samples"] == 3
    assert actual["augmentation"]["max_size"] == 128


def test_standalone_outdoor_av2_split_updates_reader_and_wrapper(tmp_path, capture_trainer):
    config = mixed_config()
    config["dataset"] = config["dataset"]["sources"][1]["dataset"]
    invoke(tmp_path, config, ["--dataroot", "/cluster/av2", "--split", "val", "--max-samples", "2"])
    actual = capture_trainer["config"]["dataset"]
    assert actual["reader"]["dataroot"] == "/cluster/av2"
    assert actual["reader"]["split"] == actual["split"] == "val"
    assert actual["max_samples"] == 2


@pytest.mark.parametrize("kind", ["OutdoorSSLDataset", "AV2SSLDataset"])
def test_av2_rejects_unsupported_metadata_version(tmp_path, capture_trainer, capsys, kind):
    dataset = mixed_config()["dataset"]["sources"][1]["dataset"]
    if kind == "AV2SSLDataset":
        dataset = {"type": kind, "dataroot": "/av2", "split": "train"}
    with pytest.raises(SystemExit) as failure:
        invoke(tmp_path, {"total_steps": 100, "dataset": dataset}, ["--version", "v1.0-mini"])
    assert failure.value.code == 2 and "no metadata --version" in capsys.readouterr().err
    assert not capture_trainer["built"]


def test_missing_optional_augmentation_accepts_cap_without_creating_mask_schedule(tmp_path, capture_trainer):
    config = mixed_config()
    for source in config["dataset"]["sources"]:
        source["dataset"].pop("augmentation")
    invoke(tmp_path, config, ["--max-points", "256", "--steps", "500"])
    for source in capture_trainer["config"]["dataset"]["sources"]:
        assert source["dataset"]["augmentation"] == {"type": "NuScenesSSLViews", "max_size": 256}


def test_mixed_checkpoint_resume_recursively_preserves_horizon(tmp_path, capture_trainer):
    checkpoint = tmp_path / "last.pt"
    config = mixed_config()
    torch.save({"config": config}, checkpoint)
    train.main(["--resume", str(checkpoint)])
    assert capture_trainer["loaded"] == checkpoint
    assert capture_trainer["config"] == config


def test_invalid_cap_fails_before_trainer(tmp_path, capture_trainer, capsys):
    with pytest.raises(SystemExit) as failure:
        invoke(tmp_path, mixed_config(), ["--max-points", "0"])
    assert failure.value.code == 2 and "positive integer" in capsys.readouterr().err
    assert not capture_trainer["built"]
