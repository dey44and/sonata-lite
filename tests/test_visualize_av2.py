"""AV2 viewer CLI routing, native sweeps and checkpoint compatibility."""

from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np
import pytest

import visualize_views


TOKENS = ("log-a/1000000000", "log-a/1100000000")


@pytest.fixture
def viewer_cli(monkeypatch):
    import augmentation
    import datasets
    from visualization import backbone

    calls = {"readers": [], "reads": [], "augmentations": [], "served": []}

    class FakeReader:
        sample_tokens = TOKENS

        def __init__(self, dataroot, *, split="train", **kwargs):
            self.options = {"dataroot": dataroot, "split": split, **kwargs}
            calls["readers"].append(self.options)

        def __len__(self):
            return len(self.sample_tokens)

        def read(self, token):
            if token not in self.sample_tokens:
                raise KeyError(f"No AV2 anchor {token!r} in the selected split")
            calls["reads"].append(token)
            sweeps = self.options.get("sweeps", 1)
            coord = np.arange(sweeps * 9, dtype=np.float32).reshape(-1, 3)
            point = {
                "coord": coord,
                "origin_coord": coord.copy(),
                "strength": np.full((len(coord), 1), .5, dtype=np.float32),
            }
            if "rgb" in self.options:
                point["color"] = np.full((len(coord), 3), 127.5, dtype=np.float32)
                point["color_valid"] = np.ones(len(coord), dtype=bool)
            return {"point": point, "meta": {"sample_token": token, "sweeps_used": sweeps}}

    class FakeViews:
        def __init__(self, **kwargs):
            calls["augmentation_options"] = kwargs

        def __call__(self, item, **kwargs):
            # Aggregate view generation must not change the process RNG state.
            random.random()
            np.random.random()
            calls["augmentations"].append((item, kwargs))
            point = item["point"]
            return {
                "meta": item["meta"],
                "shared_input": point,
                "global_views": [point, point],
                "masked_global_views": [point, point],
                "local_views": [point] * 4,
            }

    def reject_nuscenes(*args, **kwargs):
        raise AssertionError("AV2 visualization must not instantiate a nuScenes reader")

    def serve(views, **kwargs):
        calls["served"].append((views, kwargs))

    def run(*argv, channels=None, rgb_options=None):
        if channels is not None:
            extractor = SimpleNamespace(in_channels=channels, rgb_options=rgb_options or {})
            calls["extractor"] = extractor
            monkeypatch.setattr(backbone, "load_backbone", lambda *a, **k: extractor)
        visualize_views.main(["--dataset", "av2", "--dataroot", "/av2", "--no-browser", *argv])
        return calls

    monkeypatch.setattr(datasets, "AV2Reader", FakeReader)
    monkeypatch.setattr(datasets, "NuScenesKeyframeReader", reject_nuscenes)
    monkeypatch.setattr(augmentation, "NuScenesSSLViews", FakeViews)
    monkeypatch.setattr(visualize_views, "serve_views", serve)
    return run, calls


@pytest.mark.parametrize("rgb_args", [[], ["--rgb"], ["--rgb", "--rgb-cache-dir", "/cache/av2"]])
def test_av2_selects_native_training_reader_and_optional_ring_rgb(viewer_cli, rgb_args):
    run, _ = viewer_cli
    calls = run("--sample-token", TOKENS[1], "--white-background", *rgb_args)
    options = calls["readers"][0]
    assert options["dataroot"] == Path("/av2")
    assert options["split"] == "train"
    assert "version" not in options
    if not rgb_args:
        assert "rgb" not in options
    else:
        assert options["rgb"] == ({"cache_dir": Path("/cache/av2")} if "--rgb-cache-dir" in rgb_args else {})
    assert calls["reads"] == [TOKENS[1]]
    views, served = calls["served"][0]
    assert views["meta"]["sample_token"] == TOKENS[1]
    assert served["white_background"] and not served["open_browser"]
    assert "feature_extractor" not in served


@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_av2_split_and_sample_index_are_forwarded(viewer_cli, split):
    run, _ = viewer_cli
    calls = run("--split", split, "--sample-index", "1")
    assert calls["readers"][0]["split"] == split
    assert calls["reads"] == [TOKENS[1]]


def test_av2_four_sweep_dropdown_uses_native_reader_and_restores_rng(viewer_cli):
    run, _ = viewer_cli
    calls = run("--rgb", "--rgb-cache-dir", "/cache/av2", "--sample-token", TOKENS[1])
    initial_views, served = calls["served"][0]
    before_python, before_numpy = random.getstate(), np.random.get_state()
    aggregate_views, original = served["sweep_loader"](4)
    assert random.getstate() == before_python
    for actual, expected in zip(np.random.get_state(), before_numpy):
        np.testing.assert_equal(actual, expected)
    options = calls["readers"][1]
    assert options["split"] == "train"
    assert options["sweeps"] == 4
    assert options["max_sweep_age_s"] == .31
    assert options["rgb"] == {"cache_dir": Path("/cache/av2")}
    assert aggregate_views["meta"]["sweeps_used"] == 4
    assert len(original["coord"]) == 4 * len(initial_views["shared_input"]["coord"])
    assert initial_views["meta"]["sweeps_used"] == 1
    assert calls["reads"] == [TOKENS[1], TOKENS[1]]


@pytest.mark.parametrize("cache_args", [[], ["--rgb-cache-dir", "/cache/av2"]])
def test_seven_channel_checkpoint_uses_av2_rgb_defaults_instead_of_nuscenes_options(viewer_cli, cache_args):
    run, _ = viewer_cli
    calls = run(
        "--checkpoint", "rgb.pt", *cache_args, channels=7,
        rgb_options={"cache_dir": "/cache/nuscenes", "metadata_cache_dir": "/metadata/nuscenes",
                     "max_time_delta_us": 100000, "occlusion_tolerance_m": .8},
    )
    assert calls["readers"][0]["rgb"] == ({"cache_dir": Path("/cache/av2")} if cache_args else {})
    assert calls["served"][0][1]["feature_extractor"] is calls["extractor"]


def test_four_channel_checkpoint_does_not_require_rgb_for_av2_pca(viewer_cli):
    run, _ = viewer_cli
    calls = run("--checkpoint", "lidar.pt", "--pca-style", "utonia", channels=4)
    assert "rgb" not in calls["readers"][0]
    options = calls["served"][0][1]
    assert options["feature_extractor"] is calls["extractor"]
    assert options["pca_style"] == "utonia"


@pytest.mark.parametrize("selection", [["--sample-token", "missing/123"], ["--sample-index", "2"], ["--sample-index", "-1"]])
def test_av2_bad_sample_selection_reports_cli_error_without_starting_server(viewer_cli, selection):
    run, calls = viewer_cli
    with pytest.raises(SystemExit) as error:
        run(*selection)
    assert error.value.code == 2
    assert not calls["served"]


def test_av2_rejects_nuscenes_metadata_index_flag_before_reading(viewer_cli, capsys):
    run, calls = viewer_cli
    with pytest.raises(SystemExit) as error:
        run("--rgb", "--rgb-metadata-cache-dir", "/metadata")
    assert error.value.code == 2
    assert "--rgb-metadata-cache-dir" in capsys.readouterr().err
    assert not calls["readers"]


def test_av2_point_budget_override_is_used_by_the_view_generator(viewer_cli):
    run, _ = viewer_cli
    calls = run("--max-points", "16384", "--mask-size", "2", "--mask-ratio", ".7")
    assert calls["augmentation_options"]["max_size"] == 16384
    assert calls["augmentation_options"]["mask_size"] == 2
    assert calls["augmentation_options"]["mask_ratio"] == .7


@pytest.mark.parametrize("value", ["0", "-1"])
def test_av2_rejects_invalid_point_budget_before_reading(viewer_cli, value):
    run, calls = viewer_cli
    with pytest.raises(SystemExit) as error:
        run("--max-points", value)
    assert error.value.code == 2
    assert not calls["readers"]


def test_nuscenes_rejects_av2_split_flag(capsys):
    with pytest.raises(SystemExit) as error:
        visualize_views.main(["--split", "train"])
    assert error.value.code == 2
    assert "--split" in capsys.readouterr().err
