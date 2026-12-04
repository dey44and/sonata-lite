"""Inspect deliberate RGB removal separately from missing camera projections."""

import copy
from html.parser import HTMLParser
import json
from threading import Thread
from urllib.request import urlopen

import numpy as np
import pytest

from visualize_views import create_server, main, make_payload


def example_rgb_dropout():
    coord = np.arange(12, dtype=np.float32).reshape(4, 3)
    original = {
        "coord": coord,
        "origin_coord": coord.copy(),
        "strength": np.full((4, 1), .5, dtype=np.float32),
        "color": np.array([[255, 0, 0], [0, 0, 0], [0, 128, 255], [255, 255, 255]], dtype=np.float32),
        "color_valid": np.array([True, False, True, True]),
    }
    before = {key: value[[2, 0, 1]].copy() for key, value in original.items()}
    before.update(grid_size=.1, color_dropped=np.zeros(3, dtype=bool))
    after = copy.deepcopy(before)
    after["color_dropped"] = np.array([True, False, True])
    after["color"][after["color_dropped"]] = 0
    crop = {key: value[[1, 0]].copy() if isinstance(value, np.ndarray) else value
            for key, value in after.items()}
    views = {
        "meta": {"rgb_dropout": {
            "whole_cloud_applied": False,
            "point_dropout_applied": True,
            "point_drop_ratio": .1,
            "input_points": 3,
            "selected_points": 2,
        }},
        "shared_input_before_rgb_dropout": before,
        "shared_input": after,
        "global_views": [crop],
        "masked_global_views": [],
        "local_views": [],
    }
    return views, original


def test_payload_preserves_matched_before_after_points_and_distinct_validity():
    views, original = example_rgb_dropout()
    untouched = copy.deepcopy((views, original))
    payload = json.loads(json.dumps(make_payload(views, original=original)))
    raw, before, after, crop = payload["views"]
    assert [v["kind"] for v in payload["views"]] == ["original", "shared_before_rgb_dropout", "shared", "global"]
    assert "before RGB dropout" in before["name"]
    assert "after RGB dropout" in after["name"]
    assert before["coord"] == after["coord"]
    assert before["origin_coord"] == after["origin_coord"]
    assert before["color_dropped"] == [False, False, False]
    assert after["color_dropped"] == [True, False, True]
    assert before["color_valid"] == after["color_valid"] == [True, True, False]
    assert before["color"][0] == pytest.approx([0, 128 / 255, 1])
    assert after["color"] == [[0, 0, 0], [1, 0, 0], [0, 0, 0]]
    assert crop["color_dropped"] == [False, True]
    assert crop["color_valid"] == [True, True]
    assert crop["color"] == [[1, 0, 0], [0, 0, 0]]
    assert "color_dropped" not in raw
    assert raw["color"][2] == before["color"][0]
    assert payload["meta"]["rgb_dropout"] == views["meta"]["rgb_dropout"]
    for group in ("shared_input_before_rgb_dropout", "shared_input"):
        for key, expected in untouched[0][group].items():
            np.testing.assert_equal(views[group][key], expected)
    np.testing.assert_array_equal(original["color"], untouched[1]["color"])


@pytest.mark.parametrize("invalid", [np.array([True]), np.array([0, 1, 0]), np.zeros((3, 1), dtype=bool)])
def test_payload_rejects_misaligned_or_nonboolean_dropout_flags(invalid):
    views, original = example_rgb_dropout()
    views["shared_input"]["color_dropped"] = invalid
    with pytest.raises(ValueError, match="color_dropped.*boolean.*aligned"):
        make_payload(views, original=original)


def test_dropout_marker_requires_rgb():
    views, original = example_rgb_dropout()
    del original["color"]
    del original["color_valid"]
    original["color_dropped"] = np.zeros(4, dtype=bool)
    with pytest.raises(ValueError, match="color_dropped requires point color"):
        make_payload(views, original=original)


class InputCollector(HTMLParser):
    def __init__(self):
        super().__init__()
        self.inputs = {}

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if tag == "input" and "id" in attributes:
            self.inputs[attributes["id"]] = attributes


def test_server_delivers_before_after_rgb_and_unchecked_display_highlight():
    views, original = example_rgb_dropout()
    server = create_server(views, original=original, port=0)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    address = f"http://127.0.0.1:{server.server_port}"
    try:
        with urlopen(address + "/api/views", timeout=5) as response:
            data = json.load(response)
        with urlopen(address + "/", timeout=5) as response:
            html = response.read().decode()
        parser = InputCollector()
        parser.feed(html)
        control = parser.inputs["show-rgb-dropped"]
        assert control["type"] == "checkbox"
        assert "checked" not in control  # Actual black RGB is the default display.
        assert control["aria-describedby"] == "rgb-dropout-info"
        assert data["views"][2]["color_dropped"] == [True, False, True]
        assert data["views"][2]["color_valid"] == [True, True, False]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.mark.parametrize("scheduled", [False, True])
def test_cli_forwards_explicit_dropout_without_mutating_reader_or_original(monkeypatch, scheduled):
    import augmentation
    import datasets
    import visualize_views

    views, original = example_rgb_dropout()
    calls = {}
    item = {"point": original, "meta": {}}

    class FakeReader:
        sample_tokens = ["sample"]

        def __init__(self, dataroot, *, version, **kwargs):
            calls["reader"] = kwargs

        def __len__(self):
            return 1

        def read(self, token):
            assert token == "sample"
            return item

    class FakeViews:
        def __init__(self, **kwargs):
            calls["augment"] = kwargs

        def __call__(self, data, **kwargs):
            assert data is item
            calls["generate"] = kwargs
            return views

    def serve(data, **kwargs):
        assert data is views
        assert kwargs["original"] is original
        calls["served"] = True

    monkeypatch.setattr(datasets, "NuScenesKeyframeReader", FakeReader)
    monkeypatch.setattr(augmentation, "NuScenesSSLViews", FakeViews)
    monkeypatch.setattr(visualize_views, "serve_views", serve)
    args = ["--rgb", "--rgb-drop-probability", ".2", "--rgb-point-drop-probability", ".5",
            "--rgb-point-drop-ratio", ".1", "--no-browser"]
    if scheduled:
        args.extend(["--total-steps", "1000", "--step", "50"])
    main(args)
    assert calls["reader"] == {"rgb": {}}
    assert {key: calls["augment"][key] for key in (
        "rgb_drop_probability", "rgb_point_drop_probability", "rgb_point_drop_ratio"
    )} == {"rgb_drop_probability": .2, "rgb_point_drop_probability": .5, "rgb_point_drop_ratio": .1}
    assert calls["generate"] == ({"step": 50, "return_shared": True} if scheduled else {"return_shared": True})
    assert calls["served"]
    assert "color_dropped" not in original


@pytest.mark.parametrize("option", ["--rgb-drop-probability", "--rgb-point-drop-probability", "--rgb-point-drop-ratio"])
def test_cli_dropout_options_require_rgb(option, capsys):
    with pytest.raises(SystemExit) as error:
        main([option, ".1", "--no-browser"])
    assert error.value.code == 2
    assert "RGB dropout options require --rgb" in capsys.readouterr().err


@pytest.mark.parametrize("option", ["--rgb-drop-probability", "--rgb-point-drop-probability", "--rgb-point-drop-ratio"])
@pytest.mark.parametrize("value", ["-0.1", "1.1", "nan", "inf"])
def test_cli_rejects_invalid_dropout_probabilities_before_loading_data(option, value, capsys):
    with pytest.raises(SystemExit) as error:
        main(["--rgb", option, value, "--no-browser"])
    assert error.value.code == 2
    assert "must be finite and between 0 and 1" in capsys.readouterr().err
