"""Keep one/four-sweep geometry and feature requests aligned across HTTP switches."""

from concurrent.futures import ThreadPoolExecutor
import copy
import json
from threading import Event, Thread
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np
import pytest

from visualize_views import create_server


def sweep_views(count, *, offset=0):
    coord = np.arange(count * 3, dtype=np.float32).reshape(count, 3) + offset
    original = {
        "coord": coord,
        "origin_coord": coord.copy(),
        "strength": np.full((count, 1), .5, dtype=np.float32),
        "feat": np.column_stack((coord, np.full(count, .5))).astype(np.float32),
    }
    shared = {
        **{name: value.copy() for name, value in original.items()},
        "grid_coord": np.arange(count * 3).reshape(count, 3),
        "grid_size": .1,
    }
    views = {
        "meta": {"sample_token": "current", "sweeps_used": 1 if offset == 0 else 4},
        "shared_input": shared,
        "global_views": [],
        "masked_global_views": [],
        "local_views": [],
    }
    return views, original


@pytest.fixture
def running_server():
    servers = []

    def start(views, original, **kwargs):
        server = create_server(views, original=original, port=0, **kwargs)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        servers.append((server, thread))
        base = f"http://127.0.0.1:{server.server_port}"

        def get(path):
            try:
                response = urlopen(base + path, timeout=5)
            except HTTPError as error:
                response = error
            with response:
                return response.status, json.load(response)

        return get

    yield start
    for server, thread in servers:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_four_sweeps_load_lazily_and_switching_back_preserves_initial_views(running_server):
    single, original = sweep_views(2)
    four, aggregate = sweep_views(5, offset=100)
    untouched = copy.deepcopy((single, original))
    calls = []

    def load(count):
        calls.append(count)
        return four, aggregate

    get = running_server(single, original, sweep_loader=load, white_background=True)
    status, initial = get("/api/views")
    assert status == 200
    assert initial["sweeps"] == 1
    assert initial["sweep_options"] == [
        {"value": 1, "label": "Current sweep"},
        {"value": 4, "label": "Current + previous 3 sweeps"},
    ]
    assert initial["white_background"] is True
    assert initial["views"][0]["count"] == 2
    assert calls == []
    status, history = get("/api/views?sweeps=4")
    assert status == 200
    assert history["sweeps"] == 4
    assert history["white_background"] is True
    assert history["views"][0]["count"] == 5
    np.testing.assert_array_equal(history["views"][0]["coord"], aggregate["coord"])
    assert history["meta"]["sweeps_used"] == 4
    assert get("/api/views?sweeps=4") == (200, history)
    assert get("/api/views?sweeps=1") == (200, initial)
    assert get("/api/views") == (200, initial)
    assert calls == [4]
    for key, value in untouched[1].items():
        np.testing.assert_array_equal(original[key], value)
    for key, value in untouched[0]["shared_input"].items():
        np.testing.assert_equal(single["shared_input"][key], value)


def test_pca_and_similarity_keep_separate_feature_caches_for_each_sweep_mode(running_server):
    single, original = sweep_views(2)
    four, aggregate = sweep_views(5, offset=100)
    load_calls = []
    feature_calls = []

    def load(count):
        load_calls.append(count)
        return four, aggregate

    def extract(point):
        feature_calls.append(point)
        return point["coord"] + np.array([.1, 1, 3], dtype=np.float32)

    get = running_server(single, original, sweep_loader=load, feature_extractor=extract)
    status, first = get("/api/features?view=1")
    assert status == 200
    assert np.shape(first["colors"]) == (2, 3)
    assert first["channels"] == 3
    # Loading features directly must prepare the requested mode without a
    # preceding geometry fetch from a particular browser tab.
    status, second = get("/api/features?sweeps=4&view=1")
    assert status == 200
    assert np.shape(second["colors"]) == (5, 3)
    assert load_calls == [4]
    status, picked = get("/api/features?sweeps=4&view=1&point=4")
    assert status == 200
    assert np.shape(picked["colors"]) == (5, 3)
    assert get("/api/features?sweeps=1&view=1") == (200, first)
    assert get("/api/features?sweeps=4&view=1") == (200, second)
    assert len(feature_calls) == 2
    assert feature_calls[0] is single["shared_input"]
    assert feature_calls[1] is four["shared_input"]
    # The same point index is legal in the aggregate and outside the original.
    status, error = get("/api/features?sweeps=1&view=1&point=4")
    assert status == 400 and error["error"]
    status, error = get("/api/features?sweeps=4&view=0")
    assert status == 404 and error["error"]


def test_malformed_mode_queries_do_not_load_any_sweeps(running_server):
    single, original = sweep_views(2)
    calls = []

    def load(count):
        calls.append(count)
        return sweep_views(5, offset=100)

    get = running_server(
        single, original, sweep_loader=load,
        feature_extractor=lambda point: point["coord"],
    )
    for path in [
        "/api/views?sweeps=0", "/api/views?sweeps=2", "/api/views?sweeps=",
        "/api/views?sweeps=no", "/api/views?sweeps=1&sweeps=4",
        "/api/views?unknown=4", "/api/views?sweeps=4&view=1",
        "/api/features?sweeps=2&view=1", "/api/features?sweeps=4&sweeps=1&view=1",
        "/api/features?sweeps=4&view=1&view=2", "/api/features?sweeps=4&view=bad",
        "/api/features?sweeps=4&view=1&point=bad", "/api/features?sweeps=4",
    ]:
        status, payload = get(path)
        assert status == 400, (path, status, payload)
        assert payload["error"]
    assert calls == []


def test_legacy_server_keeps_default_routes_and_rejects_unavailable_aggregate(running_server):
    single, original = sweep_views(2)
    get = running_server(single, original)
    status, payload = get("/api/views")
    assert status == 200
    assert "sweep_options" not in payload
    assert payload["views"][0]["count"] == 2
    status, error = get("/api/views?sweeps=4")
    assert status == 400 and error["error"]
    status, error = get("/api/features?view=1")
    assert status == 404 and error["error"]


def test_failed_aggregate_load_can_retry_without_damaging_single_sweep(running_server):
    single, original = sweep_views(2)
    four, aggregate = sweep_views(5, offset=100)
    calls = []

    def load(count):
        calls.append(count)
        if len(calls) == 1:
            raise FileNotFoundError("preceding sweep.bin is missing")
        return four, aggregate

    get = running_server(single, original, sweep_loader=load)
    original_status, initial = get("/api/views")
    status, error = get("/api/views?sweeps=4")
    assert status == 500
    assert "preceding sweep.bin" in error["error"]
    assert get("/api/views?sweeps=1") == (original_status, initial)
    status, recovered = get("/api/views?sweeps=4")
    assert status == 200 and recovered["views"][0]["count"] == 5
    assert calls == [4, 4]


def test_concurrent_aggregate_requests_share_one_load_and_one_feature_extraction(running_server):
    single, original = sweep_views(2)
    four, aggregate = sweep_views(5, offset=100)
    loading = Event()
    release = Event()
    load_calls = []
    feature_calls = []

    def load(count):
        load_calls.append(count)
        loading.set()
        assert release.wait(timeout=5)
        return four, aggregate

    def extract(point):
        feature_calls.append(point)
        return point["coord"]

    get = running_server(single, original, sweep_loader=load, feature_extractor=extract)
    with ThreadPoolExecutor(max_workers=3) as pool:
        first = pool.submit(get, "/api/views?sweeps=4")
        assert loading.wait(timeout=5)
        second = pool.submit(get, "/api/features?sweeps=4&view=1")
        third = pool.submit(get, "/api/features?sweeps=4&view=1&point=0")
        release.set()
        statuses = [future.result(timeout=5)[0] for future in (first, second, third)]
    assert statuses == [200, 200, 200]
    assert load_calls == [4]
    assert len(feature_calls) == 1 and feature_calls[0] is four["shared_input"]
