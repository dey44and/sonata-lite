"""Browser payload correspondence and the local viewer's HTTP integration."""

import json
from pathlib import Path
import random
from threading import Event, Thread
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np
import pytest

from visualize_views import create_server, main, make_payload


def example_views():
    original = {
        "coord": np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32),
        "origin_coord": np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32),
        "strength": np.array([[0.25], [0.75]], dtype=np.float32),
    }
    augmented = {
        "coord": np.array([[10, 20, 30]], dtype=np.float32),
        "origin_coord": original["origin_coord"][[1]],
        "strength": original["strength"][[1]],
        "grid_size": 0.1,
    }
    return {
        "meta": {"sample_token": "example", "coordinate_frame": "LIDAR_TOP"},
        "global_views": [augmented, augmented],
        "local_views": [augmented] * 4,
    }, original


def test_payload_keeps_exact_view_points_and_original_correspondences():
    views, original = example_views()
    payload = json.loads(json.dumps(make_payload(views, original=original, seed=42)))
    assert len(payload["views"]) == 7
    assert payload["meta"]["seed"] == 42
    assert payload["meta"]["grid_size"] == 0.1
    np.testing.assert_array_equal(payload["views"][0]["coord"], original["coord"])
    for encoded in payload["views"][1:]:
        assert encoded["count"] == 1
        assert encoded["coord"] == [[10.0, 20.0, 30.0]]
        assert encoded["origin_coord"] == [[4.0, 5.0, 6.0]]
        assert encoded["strength"] == [0.75]
    # Preparing the display leaves the supplied metadata and arrays untouched.
    assert "seed" not in views["meta"]
    np.testing.assert_array_equal(original["coord"], [[1, 2, 3], [4, 5, 6]])
    assert len(make_payload(views)["views"]) == 6


def test_payload_preserves_camera_rgb_and_validity_in_each_views_point_order():
    views, original = example_views()
    original["color"] = np.array([[0, 0, 0], [255, 127.5, 63.75]], dtype=np.float32)
    original["color_valid"] = np.array([False, True])
    for point in views["global_views"] + views["local_views"]:
        point["color"] = original["color"][[1]].copy()
        point["color_valid"] = original["color_valid"][[1]].copy()
    views["shared_input"] = {
        key: value[::-1].copy() for key, value in original.items()
    }
    payload = make_payload(views, original=original)
    raw, shared, *crops = payload["views"]
    assert raw["color"] == [[0, 0, 0], [1, 0.5, 0.25]]
    assert raw["color_valid"] == [False, True]
    assert shared["color"] == [[1, 0.5, 0.25], [0, 0, 0]]
    assert shared["color_valid"] == [True, False]
    assert shared["origin_coord"] == original["origin_coord"][::-1].tolist()
    for crop in crops:
        assert crop["color"] == [[1, 0.5, 0.25]]
        assert crop["color_valid"] == [True]
        assert crop["origin_coord"] == original["origin_coord"][[1]].tolist()
    assert all("features" not in entry for entry in payload["views"])
    np.testing.assert_array_equal(original["color"][1], [255, 127.5, 63.75])


@pytest.mark.parametrize(
    "color, valid",
    [
        (np.zeros((1, 3)), np.ones(2, dtype=bool)),
        (np.zeros((2, 3)), np.ones(1, dtype=bool)),
        (np.zeros((2, 3)), np.ones(2, dtype=np.int32)),
        (np.array([[0, 0, 0], [256, 0, 0]]), np.ones(2, dtype=bool)),
    ],
)
def test_payload_rejects_invalid_or_misaligned_camera_rgb(color, valid):
    views, original = example_views()
    original.update(color=color, color_valid=valid)
    with pytest.raises(ValueError):
        make_payload(views, original=original)


def test_payload_includes_actual_masks_without_regenerating_or_removing_points():
    views, original = example_views()
    views["masked_global_views"] = []
    for mask in ([True, False], [False, True]):
        views["masked_global_views"].append(
            {
                **original,
                "mask": np.array(mask, dtype=bool),
                "mask_size": 0.4,
                "mask_ratio": 0.3,
            }
        )
    payload = json.loads(json.dumps(make_payload(views, original=original)))
    assert len(payload["views"]) == 9
    assert [view["kind"] for view in payload["views"]] == [
        "original",
        "global",
        "global",
        "masked_global",
        "masked_global",
        "local",
        "local",
        "local",
        "local",
    ]
    for encoded, expected in zip(payload["views"][3:5], views["masked_global_views"]):
        assert encoded["count"] == len(original["coord"])
        np.testing.assert_array_equal(encoded["coord"], expected["coord"])
        np.testing.assert_array_equal(encoded["origin_coord"], expected["origin_coord"])
        assert encoded["mask"] == expected["mask"].tolist()
        assert all(type(value) is bool for value in encoded["mask"])
        assert encoded["mask_size"] == 0.4
        assert encoded["mask_ratio"] == 0.3
    assert "mask" not in payload["views"][1]
    np.testing.assert_array_equal(
        views["masked_global_views"][0]["mask"], [True, False]
    )


def test_payload_includes_scheduled_step_and_effective_masking_values():
    views, original = example_views()
    views["masked_global_views"] = [
        {
            **original,
            "mask": np.array([True, False]),
            "mask_size": 0.25,
            "mask_ratio": 0.5,
            "mask_step": np.int64(25),
            "mask_total_steps": np.int64(1000),
        }
    ]
    encoded = json.loads(json.dumps(make_payload(views)))["views"][2]
    assert encoded["mask_step"] == 25
    assert encoded["mask_total_steps"] == 1000
    assert encoded["mask_size"] == 0.25
    assert encoded["mask_ratio"] == 0.5
    assert "mask_step" not in make_payload(views)["views"][0]


@pytest.mark.parametrize("presample, expected_count", [(True, 3), (False, 12)])
def test_shared_baseline_preserves_crop_points_masks_and_random_state(
    presample, expected_count
):
    from augmentation import NuScenesSSLViews

    coord = np.zeros((12, 3), dtype=np.float32)
    coord[:, 0] = np.r_[np.linspace(0.001, 0.045, 10), 1.01, 2.01]
    original = {
        "coord": coord,
        "origin_coord": coord.copy(),
        "strength": np.ones((12, 1), dtype=np.float32),
        "point_id": np.arange(12),
    }
    item = {"point": original, "meta": {"sample_token": "shared-baseline"}}

    random.seed(42)
    np.random.seed(42)
    plain = NuScenesSSLViews(presample=presample)(item)
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    random.seed(42)
    np.random.seed(42)
    captured = NuScenesSSLViews(presample=presample)(item, return_shared=True)

    assert random.getstate() == python_state
    for actual, expected in zip(np.random.get_state(), numpy_state):
        np.testing.assert_equal(actual, expected)
    assert "shared_input" not in plain
    assert captured["meta"] == plain["meta"]
    for group in ("global_views", "local_views", "masked_global_views"):
        for actual, expected in zip(captured[group], plain[group]):
            assert actual.keys() == expected.keys()
            for key in expected:
                np.testing.assert_equal(actual[key], expected[key])

    shared = captured["shared_input"]
    assert len(shared["coord"]) == expected_count
    np.testing.assert_array_equal(shared["coord"], coord[shared["point_id"]])
    for group in ("global_views", "local_views"):
        for view in captured[group]:
            assert np.isin(view["point_id"], shared["point_id"]).all()
    if presample:
        assert len(np.unique(shared["grid_coord"], axis=0)) == expected_count
    payload = make_payload(captured, original=original)
    baseline = next(view for view in payload["views"] if view["kind"] == "shared")
    assert baseline["count"] == expected_count
    np.testing.assert_array_equal(baseline["coord"], shared["coord"])
    assert payload["views"][0]["name"] == "Original keyframe (raw)"
    if presample:
        assert baseline["grid_size"] == 0.1
        assert "0.1 m voxel sampled" in baseline["name"]
    else:
        assert "presampling disabled" in baseline["name"]


@pytest.mark.parametrize(
    "argv, expected_fixed, expected_step, expected_source, expected_pca_style",
    [
        ([], (0.4, 0.3), None, None, None),
        (["--white-background"], (0.4, 0.3), None, None, None),
        (["--mask-size", "0.2", "--mask-ratio", "0.6"], (0.2, 0.6), None, None, None),
        (["--total-steps", "1000"], None, 0, None, None),
        (["--total-steps", "1000", "--step", "50"], None, 50, None, None),
        (["--checkpoint", "example.pt"], (0.4, 0.3), None, "student", "sonata"),
        (
            [
                "--checkpoint", "example.pt", "--backbone-source", "teacher",
                "--pca-style", "utonia",
            ],
            (0.4, 0.3), None, "teacher", "utonia",
        ),
    ],
)
def test_cli_forwards_masking_and_backbone_options_without_starting_server(
    monkeypatch, argv, expected_fixed, expected_step, expected_source, expected_pca_style
):
    import augmentation
    import datasets
    import visualize_views
    from visualization import backbone

    calls = {}
    schedule = object()
    extractor = SimpleNamespace(in_channels=4)
    views, original = example_views()
    views["masked_global_views"] = []
    views["shared_input"] = original
    item = {"point": original}

    def make_schedule(total_steps):
        calls["total_steps"] = total_steps
        return schedule

    class FakeViews:
        def __init__(self, **kwargs):
            calls["config"] = kwargs

        def __call__(self, data, **kwargs):
            assert data is item
            calls["generate"] = kwargs
            return views

    class FakeReader:
        sample_tokens = ["sample"]

        def __init__(self, *args, **kwargs):
            pass

        def __len__(self):
            return 1

        def read(self, token):
            assert token == "sample"
            return item

    def fake_serve(data, **kwargs):
        assert data is views
        assert kwargs["original"] is original
        assert not kwargs["open_browser"]
        assert kwargs["white_background"] == ("--white-background" in argv)
        if expected_source:
            assert kwargs["feature_extractor"] is extractor
            assert kwargs["backbone_name"] == f"example.pt ({expected_source})"
            assert kwargs.get("pca_style", "sonata") == expected_pca_style
        else:
            assert "feature_extractor" not in kwargs
        calls["served"] = True

    def fake_load(checkpoint, *, source, **kwargs):
        assert checkpoint.name == "example.pt"
        calls["source"] = source
        return extractor

    monkeypatch.setattr(augmentation, "NuScenesSSLViews", FakeViews)
    monkeypatch.setattr(
        augmentation, "MaskSchedule", make_schedule, raising=False
    )
    monkeypatch.setattr(datasets, "NuScenesKeyframeReader", FakeReader)
    monkeypatch.setattr(backbone, "load_backbone", fake_load)
    monkeypatch.setattr(visualize_views, "serve_views", fake_serve)
    main([*argv, "--no-browser"])
    assert calls["served"]
    assert calls.get("source") == expected_source
    if expected_fixed is not None:
        assert calls["config"] == {
            "grid_size": 0.1,
            "mask_size": expected_fixed[0],
            "mask_ratio": expected_fixed[1],
        }
        assert calls["generate"] == {"return_shared": True}
        assert "total_steps" not in calls
    else:
        assert calls["total_steps"] == 1000
        assert calls["config"] == {"grid_size": 0.1, "mask_schedule": schedule}
        assert calls["generate"] == {"step": expected_step, "return_shared": True}


@pytest.mark.parametrize(
    "argv",
    [
        ["--step", "10"],
        ["--total-steps", "1000", "--mask-size", "0.4"],
        ["--total-steps", "1000", "--mask-ratio", "0.3"],
    ],
)
def test_cli_rejects_ambiguous_mask_configuration(argv):
    with pytest.raises(SystemExit) as error:
        main(argv)
    assert error.value.code == 2


@pytest.mark.parametrize(
    "rgb_args, checkpoint_channels, expected_rgb",
    [
        ([], None, None),
        (["--rgb"], None, {}),
        (
            ["--rgb", "--rgb-cache-dir", "rgb-cache", "--rgb-metadata-cache-dir", "metadata"],
            None,
            {"cache_dir": Path("rgb-cache"), "metadata_cache_dir": Path("metadata")},
        ),
        (["--checkpoint", "rgb.pt"], 7, {"cache_dir": "saved", "max_time_delta_us": 80_000}),
        (
            ["--checkpoint", "rgb.pt", "--rgb-cache-dir", "override"],
            7,
            {"cache_dir": Path("override"), "max_time_delta_us": 80_000},
        ),
        (["--checkpoint", "lidar.pt"], 4, None),
    ],
)
@pytest.mark.parametrize("schedule_args", [[], ["--total-steps", "1000"]])
def test_cli_forwards_rgb_and_all_rotation_overrides(
    monkeypatch, rgb_args, checkpoint_channels, expected_rgb, schedule_args
):
    import augmentation
    import datasets
    import visualize_views
    from visualization import backbone

    calls = {}
    views, original = example_views()
    views.update(shared_input=original, masked_global_views=[])
    item = {"point": original}
    rotations = {
        "yaw_probability": 0.9, "yaw_max_degrees": 150,
        "roll_probability": 0.3, "roll_max_degrees": 5,
        "pitch_probability": 0.4, "pitch_max_degrees": 7,
    }

    class FakeReader:
        sample_tokens = ["sample"]

        def __init__(self, dataroot, *, version, **kwargs):
            calls["reader"] = kwargs

        def __len__(self):
            return 1

        def read(self, token):
            return item

    class FakeViews:
        def __init__(self, **kwargs):
            calls["augment"] = kwargs

        def __call__(self, data, **kwargs):
            assert data is item
            return views

    monkeypatch.setattr(datasets, "NuScenesKeyframeReader", FakeReader)
    monkeypatch.setattr(augmentation, "NuScenesSSLViews", FakeViews)
    monkeypatch.setattr(
        backbone, "load_backbone",
        lambda *args, **kwargs: SimpleNamespace(
            in_channels=checkpoint_channels, rgb_options={"cache_dir": "saved", "max_time_delta_us": 80_000}
        ),
    )
    monkeypatch.setattr(visualize_views, "serve_views", lambda *args, **kwargs: None)
    rotation_args = [
        part for key, value in rotations.items()
        for part in (f"--{key.replace('_', '-')}", str(value))
    ]
    main([*rgb_args, *schedule_args, *rotation_args, "--no-browser"])
    assert calls["reader"] == ({} if expected_rgb is None else {"rgb": expected_rgb})
    assert {key: calls["augment"][key] for key in rotations} == rotations


@pytest.mark.parametrize("option", ["--rgb-cache-dir", "--rgb-metadata-cache-dir"])
def test_cli_rgb_cache_flags_require_rgb(option, capsys):
    with pytest.raises(SystemExit) as error:
        main([option, "cache", "--no-browser"])
    assert error.value.code == 2
    assert "require --rgb" in capsys.readouterr().err


@pytest.mark.parametrize("style", ["sonata", "utonia"])
def test_cli_pca_style_requires_checkpoint(style, capsys):
    with pytest.raises(SystemExit) as error:
        main(["--pca-style", style, "--no-browser"])
    assert error.value.code == 2
    message = capsys.readouterr().err.splitlines()[-1]
    assert "--pca-style" in message and "--checkpoint" in message


@pytest.mark.parametrize("white_background", [False, True])
def test_local_server_supplies_data_and_offline_modules_without_exposing_project(white_background):
    views, original = example_views()
    server = create_server(views, original=original, port=0, white_background=white_background)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}"
    try:
        with urlopen(f"{url}/api/views", timeout=5) as response:
            assert response.headers.get_content_type() == "application/json"
            payload = json.load(response)
            assert payload["views"][1]["name"] == "Global 0 (principal)"
            assert payload.get("white_background", False) is white_background
        for path, content_type in (
            ("/", "text/html"),
            ("/viewer.js", "text/javascript"),
            ("/vendor/three.module.min.js", "text/javascript"),
            ("/vendor/three.core.min.js", "text/javascript"),
            ("/vendor/OrbitControls.js", "text/javascript"),
        ):
            with urlopen(url + path, timeout=5) as response:
                assert response.headers.get_content_type() == content_type
                assert response.read()
        with pytest.raises(HTTPError) as error:
            urlopen(f"{url}/../datasets/nuscenes.py", timeout=5)
        assert error.value.code == 404
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_viewer_serves_requests_while_browser_launcher_is_waiting(monkeypatch):
    import visualize_views

    views, original = example_views()
    server = create_server(views, original=original, port=0)
    url = f"http://127.0.0.1:{server.server_port}/"
    browser_opened = Event()
    release_browser = Event()
    server_started = Event()
    serve_forever = server.serve_forever

    def blocking_open(address):
        assert address == url
        browser_opened.set()
        release_browser.wait(timeout=10)

    def start_serving():
        server_started.set()
        serve_forever()

    monkeypatch.setattr(visualize_views, "create_server", lambda *a, **kw: server)
    monkeypatch.setattr(visualize_views.webbrowser, "open", blocking_open)
    monkeypatch.setattr(server, "serve_forever", start_serving)
    thread = Thread(target=visualize_views.serve_views, args=(views,), daemon=True)
    thread.start()
    try:
        assert browser_opened.wait(timeout=5)
        with urlopen(url, timeout=5) as response:
            assert response.status == 200
    finally:
        release_browser.set()
        if server_started.wait(timeout=5):
            server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.mark.parametrize("style", [None, "utonia"])
def test_feature_colors_follow_voxel_rows_and_reuse_inference(style):
    views, original = example_views()
    sampled = {
        **original,
        "origin_coord": original["coord"][::-1].copy(),
        "grid_coord": np.array([[0, 0, 0], [30, 30, 30]]),
        "grid_size": 0.1,
    }
    views["shared_input"] = sampled
    calls = []

    def extract(point):
        assert point is sampled
        calls.append(point)
        return np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32)

    options = {} if style is None else {"pca_style": style}
    server = create_server(
        views, original=original, port=0, feature_extractor=extract,
        backbone_name="test model", **options,
    )
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}"

    def get(path):
        with urlopen(url + path, timeout=5) as response:
            return json.load(response)

    try:
        payload = get("/api/views")
        assert payload["meta"]["backbone"] == "test model"
        assert payload["views"][1]["features"] is True
        assert "features" not in payload["views"][0]
        assert not calls

        first = get("/api/features?view=1&point=0")["colors"]
        projection = get("/api/features?view=1")
        second = get("/api/features?view=1&point=1")["colors"]
        assert len(calls) == 1
        np.testing.assert_array_equal(first, second[::-1])
        assert first[0][0] > first[1][0]
        assert projection["channels"] == 3
        assert projection["style"] == (style or "sonata")
        assert np.shape(projection["colors"]) == (2, 3)
        assert projection["colors"][0] != projection["colors"][1]
        assert get("/api/features?view=1") == projection

        for query, status in [
            ("view=0", 404), ("view=1&point=2", 400), ("view=1&view=2", 400),
        ]:
            with pytest.raises(HTTPError) as error:
                get(f"/api/features?{query}")
            assert error.value.code == status
            with error.value as response:
                assert json.load(response)["error"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_utonia_pca_blends_the_outdoor_component_groups():
    from visualization.feature_colors import pca_colors

    # Distinct axis variances fix the component order, and the viewer fixes signs.
    axes = np.diag(np.arange(12, 0, -1, dtype=np.float32))
    features = np.concatenate((axes, -axes), axis=0)
    rgb = 0.4 * features[:, :3] + 0.2 * features[:, 3:6] + 0.4 * features[:, 9:12]
    expected = (rgb - rgb.min(axis=0)) / np.ptp(rgb, axis=0)
    np.testing.assert_allclose(pca_colors(features, style="utonia"), expected, atol=1e-6)
