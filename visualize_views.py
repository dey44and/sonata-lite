"""Inspect generated SSL views and optional backbone features in a local browser.

Run ``python visualize_views.py --help`` for the nuScenes/AV2 CLI, or call
``serve_views(views, original=item["point"])`` with an existing augmentation result.
Generate with ``return_shared=True`` to include the exact sampled crop input.
"""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
from pathlib import Path
import random
from threading import RLock, Thread
from time import perf_counter
from urllib.parse import parse_qs, urlsplit
import webbrowser

import numpy as np

from augmentation.features import build_input_features
from visualization.feature_colors import FeatureColors, PCA_STYLES


ASSET_DIR = Path(__file__).resolve().parent / "visualization"
STATIC_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/viewer.js": ("viewer.js", "text/javascript; charset=utf-8"),
    "/vendor/three.module.min.js": (
        "vendor/three.module.min.js",
        "text/javascript; charset=utf-8",
    ),
    "/vendor/three.core.min.js": (
        "vendor/three.core.min.js",
        "text/javascript; charset=utf-8",
    ),
    "/vendor/OrbitControls.js": (
        "vendor/OrbitControls.js",
        "text/javascript; charset=utf-8",
    ),
}


def _view_points(views, original):
    if original is not None:
        yield "Original keyframe (raw)", "original", original
    if "shared_input_before_rgb_dropout" in views:
        yield (
            "Shared keyframe (before RGB dropout)",
            "shared_before_rgb_dropout",
            views["shared_input_before_rgb_dropout"],
        )
    if "shared_input" in views:
        shared = views["shared_input"]
        phase = "after RGB dropout; " if "shared_input_before_rgb_dropout" in views else ""
        name = (
            f"Shared keyframe ({phase}{shared['grid_size']:g} m voxel sampled)"
            if "grid_size" in shared
            else f"Shared keyframe ({phase}crop input, presampling disabled)"
        )
        yield name, "shared", shared
    for index, point in enumerate(views["global_views"]):
        suffix = " (principal)" if index == 0 else ""
        yield f"Global {index}{suffix}", "global", point
    for index, point in enumerate(views.get("masked_global_views", [])):
        yield f"Masked global {index}", "masked_global", point
    for index, point in enumerate(views["local_views"]):
        yield f"Local {index}", "local", point


def make_payload(
    views: dict, *, original: dict | None = None, seed=None, backbone: str | None = None
) -> dict:
    """Serialize actual view points, preserving both coordinate representations.

    ``original`` is the raw reader's point dictionary. ``shared_input``, when
    present in views, is the actual input used for crop generation. No display
    subsampling, regeneration, or modification of supplied points takes place.
    """
    entries = []

    for name, kind, point in _view_points(views, original):
        entry = {
            "name": name,
            "kind": kind,
            "count": len(point["coord"]),
            "coord": point["coord"].tolist(),
            "origin_coord": point["origin_coord"].tolist(),
            "strength": point["strength"].reshape(-1).tolist(),
        }
        if "color" in point:
            # Reader colors stay in camera RGB [0,255]; display uses sRGB [0,1].
            color = build_input_features(
                point["coord"], point["strength"], point["color"]
            )[:, 4:]
            valid = np.asarray(
                point.get("color_valid", np.ones(entry["count"], dtype=bool))
            )
            if valid.shape != (entry["count"],) or valid.dtype.kind != "b":
                raise ValueError("color_valid must be a boolean array aligned with color")
            entry["color"] = color.tolist()
            entry["color_valid"] = valid.tolist()
        elif "color_valid" in point:
            raise ValueError("color_valid requires point color")
        if "color_dropped" in point:
            dropped = np.asarray(point["color_dropped"])
            if "color" not in point:
                raise ValueError("color_dropped requires point color")
            if dropped.shape != (entry["count"],) or dropped.dtype.kind != "b":
                raise ValueError("color_dropped must be a boolean array aligned with color")
            entry["color_dropped"] = dropped.tolist()
        if "grid_size" in point:
            entry["grid_size"] = float(point["grid_size"])
        sampled = "grid_coord" in point and "grid_size" in point
        if backbone is not None and kind != "original" and sampled and entry["count"]:
            entry["features"] = True
        if kind == "masked_global":
            entry["mask"] = point["mask"].tolist()
            entry["mask_size"] = float(point["mask_size"])
            entry["mask_ratio"] = float(point["mask_ratio"])
            for key in ("mask_step", "mask_total_steps"):
                if key in point:
                    entry[key] = int(point[key])
        entries.append(entry)

    if not entries:
        raise ValueError("There are no views to display")

    meta = dict(views.get("meta", {}))
    if views["global_views"]:
        meta["grid_size"] = float(views["global_views"][0]["grid_size"])
    if seed is not None:
        meta["seed"] = seed
    if backbone is not None:
        meta["backbone"] = backbone
    return {"meta": meta, "views": entries}


def create_server(
    views: dict,
    *,
    original: dict | None = None,
    port: int = 8765,
    seed=None,
    feature_extractor=None,
    backbone_name: str = "LitePT",
    pca_style: str = "sonata",
    white_background: bool = False,
    sweep_loader=None,
) -> ThreadingHTTPServer:
    """Create a loopback-only server; the caller starts and closes it."""
    json_type = "application/json; charset=utf-8"
    mode_lock = RLock()
    modes = {}

    def encode(data):
        return json.dumps(data, allow_nan=False, separators=(",", ":")).encode("utf-8")

    def prepare_mode(count, mode_views, mode_original):
        payload = make_payload(
            mode_views, original=mode_original, seed=seed,
            backbone=backbone_name if feature_extractor is not None else None,
        )
        if white_background:
            payload["white_background"] = True
        if sweep_loader is not None:
            payload["sweeps"] = count
            if count == 4:
                for entry in payload["views"]:
                    if entry["kind"] == "original":
                        entry["name"] = "Aggregated sweeps (raw, current LiDAR frame)"
                    elif entry["kind"] in ("shared", "shared_before_rgb_dropout"):
                        entry["name"] = entry["name"].replace("Shared keyframe", "Shared sweeps", 1)
            payload["sweep_options"] = [
                {"value": 1, "label": "Current sweep"},
                {"value": 4, "label": "Current + previous 3 sweeps"},
            ]
            meta = payload["meta"]
            meta.setdefault("sweeps_requested", count)
            meta.setdefault("sweeps_used", count)
            if count == 1 and mode_original is not None:
                meta.setdefault("source_sweeps", [{
                    "sample_data_token": meta.get("sample_data_token"),
                    "timestamp_us": meta.get("timestamp_us"),
                    "point_count": len(mode_original["coord"]),
                    "time_lag_s": 0.0,
                }])
        colors = None
        if feature_extractor is not None:
            points = {
                index: point
                for index, (_, _, point) in enumerate(_view_points(mode_views, mode_original))
                if payload["views"][index].get("features")
            }
            colors = FeatureColors(points, feature_extractor, pca_style=pca_style)
        # Publish a mode only after all preparation/serialization succeeds.
        return payload, encode(payload), colors

    modes[1] = prepare_mode(1, views, original)

    def get_mode(count):
        with mode_lock:
            if count not in modes:
                mode_views, mode_original = sweep_loader(count)
                modes[count] = prepare_mode(count, mode_views, mode_original)
            return modes[count]

    def parse_sweeps(params):
        count = int(params.get("sweeps", ["1"])[0])
        if count not in (1, 4) or (count != 1 and sweep_loader is None):
            raise ValueError
        return count

    assets = {
        route: ((ASSET_DIR / filename).read_bytes(), content_type)
        for route, (filename, content_type) in STATIC_FILES.items()
    }
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlsplit(self.path)
            if url.path == "/api/views":
                self.send_views(url.query)
                return
            if url.path == "/api/features":
                self.send_features(url.query)
                return
            resource = assets.get(url.path)
            if resource is None:
                self.send_error(404)
                return
            self.send_resource(*resource)

        def send_views(self, query):
            params = parse_qs(query, keep_blank_values=True)
            try:
                if params.keys() - {"sweeps"} or any(len(values) != 1 for values in params.values()):
                    raise ValueError
                count = parse_sweeps(params)
            except (ValueError, TypeError):
                self.send_json({"error": "Expected sweeps=1 or sweeps=4 when sweep switching is available"}, HTTPStatus.BAD_REQUEST)
                return
            try:
                _, body, _ = get_mode(count)
            except Exception as error:
                self.send_json({"error": str(error)}, HTTPStatus.INTERNAL_SERVER_ERROR)
                return
            self.send_resource(body, json_type)

        def send_features(self, query):
            if feature_extractor is None:
                self.send_json({"error": "No backbone loaded"}, HTTPStatus.NOT_FOUND)
                return
            params = parse_qs(query, keep_blank_values=True)
            try:
                if params.keys() - {"view", "point", "sweeps"} or any(
                    len(values) != 1 for values in params.values()
                ):
                    raise ValueError
                count = parse_sweeps(params)
                view = int(params["view"][0])
                point = int(params["point"][0]) if "point" in params else None
            except (KeyError, ValueError):
                self.send_json(
                    {"error": "Expected a view index, optional point index and sweeps=1 or sweeps=4"},
                    HTTPStatus.BAD_REQUEST,
                )
                return
            try:
                # Both modes share one model and the augmentation uses global
                # NumPy/Python RNGs. Serialize loading and model inference.
                with mode_lock:
                    payload, _, feature_colors = get_mode(count)
                    if view not in feature_colors.points:
                        self.send_json(
                            {"error": "Backbone features are unavailable for this view"},
                            HTTPStatus.NOT_FOUND,
                        )
                        return
                    if point is not None and not 0 <= point < payload["views"][view]["count"]:
                        self.send_json({"error": "Point index is outside the view"}, HTTPStatus.BAD_REQUEST)
                        return
                    result = feature_colors.get(view, point)
            except Exception as error:
                self.send_json({"error": str(error)}, HTTPStatus.INTERNAL_SERVER_ERROR)
                return
            self.send_json(result)

        def send_json(self, data, status=HTTPStatus.OK):
            self.send_resource(encode(data), json_type, status)

        def send_resource(self, body, content_type, status=HTTPStatus.OK):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            try:
                self.end_headers()
                self.wfile.write(body)
            except ConnectionError:
                # The browser can cancel an obsolete point query while it runs.
                pass

        def log_message(self, format, *args):
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def serve_views(
    views: dict,
    *,
    original: dict | None = None,
    port: int = 8765,
    open_browser: bool = True,
    seed=None,
    feature_extractor=None,
    backbone_name: str = "LitePT",
    pca_style: str = "sonata",
    white_background: bool = False,
    sweep_loader=None,
) -> None:
    """Display an existing augmentation result until interrupted with Ctrl+C."""
    server = create_server(
        views,
        original=original,
        port=port,
        seed=seed,
        feature_extractor=feature_extractor,
        backbone_name=backbone_name,
        pca_style=pca_style,
        white_background=white_background,
        sweep_loader=sweep_loader,
    )
    url = f"http://127.0.0.1:{server.server_port}/"
    try:
        print(f"View SSL crops at {url}\nPress Ctrl+C to stop.", flush=True)
        if open_browser:
            # Remote IDE browser launchers may wait for the page to respond.
            Thread(target=webbrowser.open, args=(url,), daemon=True).start()
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nViewer stopped.")
    finally:
        server.server_close()


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", choices=("nuscenes", "av2"), default="nuscenes",
        help="source dataset (default: %(default)s)",
    )
    parser.add_argument(
        "--dataroot",
        type=Path,
        default=Path("/home/cristian/Datasets/nuScenes"),
        help="dataset root (nuScenes default: %(default)s)",
    )
    parser.add_argument("--version", default="v1.0-mini", help="nuScenes metadata version")
    parser.add_argument(
        "--split", choices=("train", "val", "test"),
        help="AV2 official split (default: train)",
    )
    parser.add_argument(
        "--rgb", action="store_true",
        help="project camera RGB onto LiDAR points (automatic for seven-channel checkpoints)",
    )
    parser.add_argument("--rgb-cache-dir", type=Path, help="optional projected RGB cache")
    parser.add_argument(
        "--rgb-metadata-cache-dir", type=Path,
        help="optional nuScenes camera/ego-pose metadata index directory",
    )
    for name, description in (
        ("rgb_drop_probability", "chance of erasing RGB for the entire shared cloud (default: 0)"),
        ("rgb_point_drop_probability", "independent chance of erasing RGB for a subset of points (default: 0)"),
        ("rgb_point_drop_ratio", "fraction of shared points whose RGB is erased when partial dropout applies (default: 0.1)"),
    ):
        parser.add_argument(f"--{name.replace('_', '-')}", type=float, help=description)
    sample = parser.add_mutually_exclusive_group()
    sample.add_argument("--sample-index", type=int, default=0)
    sample.add_argument(
        "--sample-token", help="nuScenes token or AV2 log_id/timestamp_ns",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--checkpoint", type=Path, help="Sonata-Lite SSL checkpoint for feature coloring"
    )
    parser.add_argument(
        "--backbone-config", type=Path,
        help="override the checkpoint's backbone configuration with a JSON file",
    )
    parser.add_argument(
        "--backbone-source", choices=("teacher", "student"),
        help="weights to load (default: student)",
    )
    parser.add_argument(
        "--pca-style", choices=PCA_STYLES,
        help="PCA color blend, Sonata or Utonia outdoor (default: sonata)",
    )
    parser.add_argument("--device", help="backbone device, e.g. cpu, cuda or cuda:1 (default: auto)")
    parser.add_argument(
        "--grid-size", type=float, default=0.10, help="voxel width in meters"
    )
    parser.add_argument(
        "--max-points", type=int,
        help="maximum voxelized points per global crop (default: augmentation default)",
    )
    for axis, probability, degrees in (
        ("yaw", 0.5, 180), ("roll", 0, 180 / 64), ("pitch", 0, 180 / 64)
    ):
        parser.add_argument(
            f"--{axis}-probability", type=float,
            help=f"probability of {axis} augmentation (default: {probability:g})",
        )
        parser.add_argument(
            f"--{axis}-max-degrees", type=float,
            help=f"maximum absolute {axis} angle (default: {degrees:g})",
        )
    parser.add_argument(
        "--mask-size",
        type=float,
        help="fixed masking patch width in meters (default: 0.4)",
    )
    parser.add_argument(
        "--mask-ratio",
        type=float,
        help="fixed fraction of occupied patches to mask (default: 0.3)",
    )
    parser.add_argument(
        "--total-steps",
        type=int,
        help="enable Sonata's progressive masking schedule for this training length",
    )
    parser.add_argument(
        "--step",
        type=int,
        help="training step to inspect with --total-steps (default: 0)",
    )
    parser.add_argument(
        "--port", type=int, default=8765, help="local port; 0 chooses a free port"
    )
    parser.add_argument(
        "--no-browser", action="store_true", help="print the URL without opening it"
    )
    parser.add_argument(
        "--white-background", action="store_true",
        help="use a white point-cloud background and gray mask highlights",
    )
    args = parser.parse_args(argv)

    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be in [0, 2**32)")
    if not 0 <= args.port <= 65535:
        parser.error("--port must be in [0, 65535]")
    if args.max_points is not None and args.max_points < 1:
        parser.error("--max-points must be positive")
    if args.dataset == "nuscenes" and args.split is not None:
        parser.error("--split is an AV2 option; use --version for nuScenes")
    if args.dataset == "av2" and args.rgb_metadata_cache_dir is not None:
        parser.error("--rgb-metadata-cache-dir is a nuScenes option; AV2 uses native Feather metadata")
    rgb_dropout_options = {
        name: getattr(args, name)
        for name in ("rgb_drop_probability", "rgb_point_drop_probability", "rgb_point_drop_ratio")
        if getattr(args, name) is not None
    }
    for name, value in rgb_dropout_options.items():
        if not np.isfinite(value) or not 0 <= value <= 1:
            parser.error(f"--{name.replace('_', '-')} must be finite and between 0 and 1")
    if args.checkpoint is None and any(
        value is not None
        for value in (args.backbone_config, args.backbone_source, args.device, args.pca_style)
    ):
        parser.error("--backbone-config, --backbone-source, --device and --pca-style require --checkpoint")
    if args.total_steps is None and args.step is not None:
        parser.error("--step requires --total-steps")
    if args.total_steps is not None and (
        args.mask_size is not None or args.mask_ratio is not None
    ):
        parser.error(
            "--total-steps cannot be combined with --mask-size or --mask-ratio"
        )

    # Reading and augmentation remain the project's existing NumPy pipeline.
    from augmentation import NuScenesSSLViews, MaskSchedule
    from datasets import AV2Reader, NuScenesKeyframeReader

    try:
        feature_options = {}
        rgb_options = {}
        use_rgb = args.rgb
        if args.checkpoint is not None:
            from visualization.backbone import load_backbone

            source = args.backbone_source or "student"
            print(f"Loading {source} backbone from {args.checkpoint}...", flush=True)
            extractor = load_backbone(
                args.checkpoint, config=args.backbone_config, device=args.device, source=source,
            )
            feature_options = {
                "feature_extractor": extractor,
                "backbone_name": f"{args.checkpoint.name} ({source})",
                "pca_style": args.pca_style or "sonata",
            }
            if extractor.in_channels == 7:
                use_rgb = True
                # Projection timing and camera selection belong to the source
                # dataset. A nuScenes checkpoint must not give AV2 its camera
                # names, metadata index, cache or 100 ms exposure threshold.
                if args.dataset == "nuscenes":
                    rgb_options = extractor.rgb_options.copy()
                print("Using seven input channels (XYZ, intensity, RGB).", flush=True)

        cache_overrides = {
            name: value for name, value in (
                ("cache_dir", args.rgb_cache_dir),
                ("metadata_cache_dir", args.rgb_metadata_cache_dir),
            ) if value is not None
        }
        if not use_rgb:
            if cache_overrides:
                parser.error("--rgb-cache-dir and --rgb-metadata-cache-dir require --rgb or a seven-channel checkpoint")
            if rgb_dropout_options:
                parser.error("RGB dropout options require --rgb or a seven-channel checkpoint")
        rgb_options.update(cache_overrides)

        rotation_options = {
            name: getattr(args, name)
            for axis in ("yaw", "roll", "pitch")
            for name in (f"{axis}_probability", f"{axis}_max_degrees")
            if getattr(args, name) is not None
        }
        crop_options = {"max_size": args.max_points} if args.max_points is not None else {}
        if args.total_steps is not None:
            augment = NuScenesSSLViews(
                grid_size=args.grid_size,
                mask_schedule=MaskSchedule(args.total_steps),
                **crop_options,
                **rotation_options,
                **rgb_dropout_options,
            )
        else:
            augment = NuScenesSSLViews(
                grid_size=args.grid_size,
                mask_size=0.4 if args.mask_size is None else args.mask_size,
                mask_ratio=0.3 if args.mask_ratio is None else args.mask_ratio,
                **crop_options,
                **rotation_options,
                **rgb_dropout_options,
            )
        reader_options = {"rgb": rgb_options} if use_rgb else {}
        if args.dataset == "av2":
            print(f"Indexing AV2 {args.split or 'train'} scans...", flush=True)
            reader = AV2Reader(args.dataroot, split=args.split or "train", **reader_options)
        else:
            print(f"Indexing {args.version} keyframes...", flush=True)
            reader = NuScenesKeyframeReader(
                args.dataroot, version=args.version, **reader_options
            )
        if args.sample_token is None:
            if not 0 <= args.sample_index < len(reader):
                parser.error(f"--sample-index must be in [0, {len(reader) - 1}]")
            token = reader.sample_tokens[args.sample_index]
        else:
            token = args.sample_token
        if use_rgb:
            if args.dataset == "av2":
                print(
                    f"Reading AV2 LiDAR and seven-ring-camera RGB for {token} "
                    "(reusing validated color caches when available)...",
                    flush=True,
                )
            else:
                rgb_logger = logging.getLogger("datasets.nuscenes_rgb")
                if not rgb_logger.hasHandlers():
                    rgb_logger.addHandler(logging.StreamHandler())
                rgb_logger.setLevel(logging.INFO)
                print(
                    f"Reading LiDAR and projecting camera RGB for {token}...\n"
                    "First use of a metadata cache may take several minutes; "
                    "--rgb-metadata-cache-dir can reuse an existing index.",
                    flush=True,
                )
        else:
            print(f"Reading LiDAR for {token}...", flush=True)
        random.seed(args.seed)
        np.random.seed(args.seed)
        read_started = perf_counter()
        item = reader.read(token)
        print(
            f"Loaded {len(item['point']['coord'])} points in "
            f"{perf_counter() - read_started:.2f}s.",
            flush=True,
        )
        print(f"Generating augmented views (seed={args.seed})...", flush=True)
        augment_started = perf_counter()
        if args.total_steps is not None:
            views = augment(
                item, step=0 if args.step is None else args.step, return_shared=True
            )
        else:
            views = augment(item, return_shared=True)
        print(f"Generated views in {perf_counter() - augment_started:.2f}s.", flush=True)
        print(f"shared_input: {len(views['shared_input']['coord'])}", flush=True)
        for kind in ("global_views", "masked_global_views", "local_views"):
            print(f"{kind}: {[len(view['coord']) for view in views[kind]]}", flush=True)
        if views.get("meta", {}).get("rgb_dropout") is not None:
            print("RGB dropout: " + json.dumps(views["meta"]["rgb_dropout"]), flush=True)

        def load_sweep_mode(count):
            print(f"Loading current + previous {count - 1} LiDAR sweeps...", flush=True)
            started = perf_counter()
            if args.dataset == "av2":
                # AV2 runs at 10 Hz. The small allowance includes the third
                # preceding scan despite ordinary timestamp jitter around 0.3 s.
                # Its native reader colors each source sweep before alignment.
                combined = AV2Reader(
                    args.dataroot, split=args.split or "train", sweeps=count,
                    max_sweep_age_s=0.31, **reader_options,
                ).read(token)
            else:
                from visualization.sweeps import SweepReader

                combined = SweepReader(reader).read(token, sweeps=count)
            # Keep the original single-sweep result cached, and use the same
            # seed/settings for the aggregation comparison without changing the
            # process RNG state for other requests.
            python_rng = random.getstate()
            numpy_rng = np.random.get_state()
            try:
                random.seed(args.seed)
                np.random.seed(args.seed)
                if args.total_steps is not None:
                    combined_views = augment(
                        combined, step=0 if args.step is None else args.step, return_shared=True,
                    )
                else:
                    combined_views = augment(combined, return_shared=True)
            finally:
                random.setstate(python_rng)
                np.random.set_state(numpy_rng)
            print(
                f"Prepared {combined['meta'].get('sweeps_used', count)} sweeps, "
                f"{len(combined['point']['coord'])} raw points in {perf_counter() - started:.2f}s.",
                flush=True,
            )
            return combined_views, combined["point"]

        serve_views(
            views,
            original=item["point"],
            port=args.port,
            open_browser=not args.no_browser,
            seed=args.seed,
            white_background=args.white_background,
            sweep_loader=load_sweep_mode,
            **feature_options,
        )
    except (OSError, ValueError, KeyError, RuntimeError, ImportError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
