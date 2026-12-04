"""CPU-only checks for preparing cached colors without augmented training views."""

import copy
import json

import numpy as np
import pytest

from scripts import prepare_nuscenes_rgb as prepare


@pytest.fixture
def fake_data(tmp_path, monkeypatch):
    configuration = {
        "dataset": {
            "type": "NuScenesSSLDataset",
            "dataroot": "/unused/nuscenes",
            "version": "v1.0-trainval",
            "scene_names": ["scene-selected"],
            "rgb": {"enabled": True, "cache_dir": "/unused/rgb-cache"},
        },
        "augmentation": {"yaw_probability": 1.0, "jitter_sigma": 50},
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(configuration))
    points = {
        "scan-a": {
            "coord": np.array([[1, 2, 3], [4, 5, 6], [-1, -2, -3]], dtype=np.float32),
            "origin_coord": np.array([[1, 2, 3], [4, 5, 6], [-1, -2, -3]], dtype=np.float32),
            "color": np.array([[255, 127.6, 63.4], [0, 0, 0], [3, 5, 7]], dtype=np.float32),
            "color_valid": np.array([True, False, True]),
        },
        "scan-b": {
            "coord": np.array([[10, 20, 30], [40, 50, 60]], dtype=np.float32),
            "origin_coord": np.array([[10, 20, 30], [40, 50, 60]], dtype=np.float32),
            "color": np.zeros((2, 3), dtype=np.float32),
            "color_valid": np.array([False, False]),
        },
    }
    provenance = {
        token: {"algorithm": "test-projection-v1", "lidar_token": token, "camera_tokens": [f"camera-{token}"]}
        for token in points
    }
    calls = {"build": [], "read": []}

    class FakeReader:
        rgb_config = {"cache_dir": "/unused/rgb-cache"}

        def read(self, token):
            calls["read"].append(token)
            return {"point": points[token], "meta": {"rgb_projection": provenance[token]}}

    class FakeDataset:
        feature_dim = 7
        sample_tokens = tuple(points)
        reader = FakeReader()

        def __getitem__(self, index):
            raise AssertionError("Cache preparation must not generate augmented dataset items")

    dataset = FakeDataset()

    def build(config):
        calls["build"].append(copy.deepcopy(config))
        # Model the dataset's scan limit while keeping data/augmentation out of it.
        if "max_samples" in config:
            dataset.sample_tokens = tuple(points)[: config["max_samples"]]
        return dataset

    monkeypatch.setattr(prepare, "build_dataset", build)
    return config_path, configuration, dataset, points, provenance, calls


def test_preparation_reads_raw_scans_and_reports_weighted_coverage(fake_data, tmp_path, capsys):
    config_path, config, dataset, points, provenance, calls = fake_data
    report_path = tmp_path / "reports" / "coverage.json"
    report = prepare.main(["--config", str(config_path), "--report", str(report_path)])

    assert calls["build"] == [config["dataset"]]
    assert calls["read"] == ["scan-a", "scan-b"]
    assert report["config"] == str(config_path.resolve())
    assert report["version"] == "v1.0-trainval"
    assert report["split"] is None
    assert report["scans"] == 2
    assert report["point_count"] == 5
    assert report["colored_points"] == 2
    assert report["coverage"] == pytest.approx(2 / 5)
    assert report["records"] == [
        {"sample_token": "scan-a", "point_count": 3, "colored_points": 2,
         "coverage": 2 / 3, "rgb_projection": provenance["scan-a"]},
        {"sample_token": "scan-b", "point_count": 2, "colored_points": 0,
         "coverage": 0.0, "rgb_projection": provenance["scan-b"]},
    ]
    assert json.loads(report_path.read_text()) == report
    assert report_path.read_text().endswith("\n")
    output = capsys.readouterr().out
    assert "RGB cache 1/2: scan-a, 2/3 colored" in output
    assert "RGB cache 2/2: scan-b, 0/2 colored" in output
    assert f"Report: {report_path}" in output


@pytest.mark.parametrize("split", ["train", "val", "mini_train", "mini_val", "test"])
def test_dataset_overrides_apply_before_selection_and_leave_config_file_intact(fake_data, split):
    config_path, config, dataset, points, provenance, calls = fake_data
    before = config_path.read_text()
    report = prepare.main([
        "--config", str(config_path), "--version", "v1.0-mini", "--split", split,
        "--max-samples", "1",
    ])
    expected = {**config["dataset"], "version": "v1.0-mini", "split": split, "max_samples": 1}
    expected.pop("scene_names")
    assert calls["build"] == [expected]
    assert calls["read"] == ["scan-a"]
    assert report["scans"] == 1
    assert report["version"] == "v1.0-mini"
    assert report["split"] == split
    assert config_path.read_text() == before


def test_explicit_scan_tokens_keep_requested_order_without_duplicate_reads(fake_data):
    config_path, config, dataset, points, provenance, calls = fake_data
    report = prepare.main([
        "--config", str(config_path),
        "--sample-token", "scan-b", "--sample-token", "scan-a", "--sample-token", "scan-b",
    ])
    assert calls["read"] == ["scan-b", "scan-a"]
    assert [record["sample_token"] for record in report["records"]] == ["scan-b", "scan-a"]
    assert report["scans"] == 2
    assert report["point_count"] == 5


@pytest.mark.parametrize("token", ["missing-scan", "scan-b"])
def test_rejects_tokens_outside_the_selected_scans_before_reading(fake_data, token, capsys):
    config_path, config, dataset, points, provenance, calls = fake_data
    with pytest.raises(SystemExit) as error:
        prepare.main([
            "--config", str(config_path), "--max-samples", "1", "--sample-token", token,
        ])
    assert error.value.code == 2
    assert calls["read"] == []
    assert "outside the selected split" in capsys.readouterr().err


@pytest.mark.parametrize(
    "feature_dim, rgb_config, expected",
    [
        (4, None, "must enable dataset.rgb"),
        (7, {}, "cache_dir is required"),
        (7, {"cache_dir": None}, "cache_dir is required"),
    ],
)
def test_rejects_disabled_rgb_or_missing_persistent_cache(fake_data, feature_dim, rgb_config, expected, capsys):
    config_path, config, dataset, points, provenance, calls = fake_data
    dataset.feature_dim = feature_dim
    dataset.reader.rgb_config = rgb_config
    with pytest.raises(SystemExit) as error:
        prepare.main(["--config", str(config_path)])
    assert error.value.code == 2
    assert calls["read"] == []
    assert expected in capsys.readouterr().err


@pytest.mark.parametrize("log_every", ["0", "-2"])
def test_rejects_invalid_logging_interval_before_building_dataset(fake_data, log_every, capsys):
    config_path, config, dataset, points, provenance, calls = fake_data
    with pytest.raises(SystemExit) as error:
        prepare.main(["--config", str(config_path), "--log-every", log_every])
    assert error.value.code == 2
    assert calls["build"] == []
    assert "--log-every must be positive" in capsys.readouterr().err


def test_optional_ply_exports_metric_original_xyz_and_retains_invalid_black_rows(fake_data, tmp_path):
    config_path, config, dataset, points, provenance, calls = fake_data
    # A different working coordinate verifies that export takes original XYZ.
    points["scan-a"]["coord"] += 100
    ply_dir = tmp_path / "review" / "ply"
    prepare.main(["--config", str(config_path), "--ply-dir", str(ply_dir)])

    assert sorted(path.name for path in ply_dir.iterdir()) == ["scan-a.ply", "scan-b.ply"]
    lines = (ply_dir / "scan-a.ply").read_text().splitlines()
    assert lines[:3] == ["ply", "format ascii 1.0", "element vertex 3"]
    assert "property uchar color_valid" in lines
    values = np.array([
        [float(value) for value in line.split()]
        for line in lines[lines.index("end_header") + 1:]
    ])
    np.testing.assert_allclose(values[:, :3], points["scan-a"]["origin_coord"])
    np.testing.assert_array_equal(values[:, 3:6], [[255, 128, 63], [0, 0, 0], [3, 5, 7]])
    np.testing.assert_array_equal(values[:, 6], [1, 0, 1])
    assert len(values) == 3  # The unobserved point is exported rather than discarded.
    lines = (ply_dir / "scan-b.ply").read_text().splitlines()
    assert "element vertex 2" in lines
    assert len(lines[lines.index("end_header") + 1:]) == 2
