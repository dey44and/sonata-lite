"""Prepare a separate lidarseg overlay using tiny synthetic metadata and scans."""

import copy
import hashlib
import importlib
import io
import json
from pathlib import Path
import tarfile
from types import SimpleNamespace

import pytest


@pytest.fixture
def lidarseg_bundle(tmp_path, monkeypatch):
    preparation = importlib.import_module("scripts.prepare_lidarseg")
    monkeypatch.setattr(preparation, "_official_scene_splits", lambda: {
        "train": {"scene-train"}, "val": {"scene-val"},
    })
    monkeypatch.setattr(preparation, "_coarse_mapping", lambda categories: {
        index: index % 17 for index in range(32)
    })
    base, output = tmp_path / "base", tmp_path / "overlay"
    metadata = base / "v1.0-trainval"
    metadata.mkdir(parents=True)
    for folder in ("samples/LIDAR_TOP", "sweeps", "maps"):
        (base / folder).mkdir(parents=True, exist_ok=True)
    categories = [{"token": f"category-{index}", "name": f"class-{index}",
                   "description": f"Synthetic class {index}", "index": index}
                  for index in range(32)]
    base_categories = [{key: value for key, value in row.items() if key != "index"}
                       for row in categories[:2]]
    tables = {
        "category": base_categories,
        "sensor": [{"token": "lidar-sensor", "channel": "LIDAR_TOP", "modality": "lidar"}],
        "calibrated_sensor": [{"token": "lidar-calibration", "sensor_token": "lidar-sensor"}],
        "scene": [{"token": f"scene-token-{split}", "name": f"scene-{split}"}
                  for split in ("train", "val")],
        "sample": [{"token": f"sample-{split}", "scene_token": f"scene-token-{split}"}
                   for split in ("train", "val")],
        "sample_data": [{
            "token": f"sample-data-{split}", "sample_token": f"sample-{split}",
            "calibrated_sensor_token": "lidar-calibration", "is_key_frame": True,
            "filename": f"samples/LIDAR_TOP/{split}.pcd.bin", "timestamp": index,
        } for index, split in enumerate(("train", "val"))],
    }
    for name, records in tables.items():
        (metadata / f"{name}.json").write_text(json.dumps(records))
    # The on-disk scan format has five float32 values (20 bytes) per point.
    (base / "samples/LIDAR_TOP/train.pcd.bin").write_bytes(bytes(20 * 3))
    (base / "samples/LIDAR_TOP/val.pcd.bin").write_bytes(bytes(20 * 2))
    labels = [{"token": f"sample-data-{split}",
               "filename": f"lidarseg/v1.0-trainval/{split}_lidarseg.bin"}
              for split in ("train", "val")]
    members = {
        "v1.0-trainval/category.json": json.dumps(categories).encode(),
        "v1.0-trainval/lidarseg.json": json.dumps(labels).encode(),
        labels[0]["filename"]: bytes([0, 4, 31]),
        labels[1]["filename"]: bytes([4, 4]),
    }
    archive = tmp_path / "lidarseg.tar.gz"

    def write_archive(overrides=None, *, omit=(), extra_members=()):
        contents = {name: value for name, value in members.items() if name not in omit}
        contents.update(overrides or {})
        with tarfile.open(archive, "w:gz") as stream:
            for name, value in contents.items():
                info = tarfile.TarInfo(name)
                info.size = len(value)
                stream.addfile(info, io.BytesIO(value))
            for info in extra_members:
                stream.addfile(info, io.BytesIO(b"x") if info.isfile() else None)
        return archive

    write_archive()
    return SimpleNamespace(module=preparation, base=base, metadata=metadata,
                           output=output, archive=archive, categories=categories,
                           labels=labels, write_archive=write_archive)


def test_overlay_has_own_semantic_metadata_and_preserves_every_base_file(lidarseg_bundle, tmp_path):
    bundle = lidarseg_bundle
    before = {path.relative_to(bundle.base): path.read_bytes()
              for path in bundle.base.rglob("*") if path.is_file()}
    report_path = tmp_path / "preparation.json"
    report = bundle.module.prepare_lidarseg(bundle.archive, bundle.base, bundle.output,
                                            report_path=report_path)
    assert report["status"] == "passed"
    expected_counts = {
        "label_files": 2, "labeled_points": 5,
        "train_frames": 1, "val_frames": 1, "train_scenes": 1, "val_scenes": 1,
    }
    assert all(report["counts"][key] == value for key, value in expected_counts.items())
    assert report["category_count"] == 32
    expected_histogram = [0] * 32
    expected_histogram[0], expected_histogram[4], expected_histogram[31] = 1, 3, 1
    assert report["label_histogram"] == expected_histogram
    expected_coarse_histogram = [0] * 17
    expected_coarse_histogram[0], expected_coarse_histogram[4], expected_coarse_histogram[14] = 1, 3, 1
    assert report["coarse_label_histogram"] == expected_coarse_histogram
    assert Path(report["overlay_root"]) == bundle.output.resolve()
    assert report["archive_sha256"] == hashlib.sha256(bundle.archive.read_bytes()).hexdigest()
    assert "symlinked_metadata_files" in report
    assert json.loads(report_path.read_text()) == report
    overlay_metadata = bundle.output / "v1.0-trainval"
    for filename in ("category.json", "lidarseg.json"):
        assert not (overlay_metadata / filename).is_symlink()
    assert json.loads((overlay_metadata / "category.json").read_text()) == bundle.categories
    for source in bundle.metadata.glob("*.json"):
        if source.name != "category.json":
            link = overlay_metadata / source.name
            assert link.is_symlink()
            assert link.resolve() == source.resolve()
    for folder in ("samples", "sweeps", "maps"):
        link = bundle.output / folder
        assert link.is_symlink()
        assert link.resolve() == (bundle.base / folder).resolve()
    assert {path.relative_to(bundle.base): path.read_bytes()
            for path in bundle.base.rglob("*") if path.is_file()} == before


@pytest.mark.parametrize("labels", [bytes([0, 4]), bytes([0, 4, 32])],
                         ids=["wrong-point-count", "unknown-label-index"])
def test_rejects_misaligned_or_invalid_point_labels(lidarseg_bundle, labels):
    bundle = lidarseg_bundle
    bundle.write_archive({bundle.labels[0]["filename"]: labels})
    with pytest.raises(ValueError):
        bundle.module.prepare_lidarseg(bundle.archive, bundle.base, bundle.output)
    assert bundle.output.is_dir()  # Preserve partial preparation for inspection.


@pytest.mark.parametrize("missing", ["label", "scan"])
def test_missing_referenced_label_or_scan_is_explicit(lidarseg_bundle, missing):
    bundle = lidarseg_bundle
    if missing == "label":
        bundle.write_archive(omit=(bundle.labels[1]["filename"],))
    else:
        (bundle.base / "samples/LIDAR_TOP/val.pcd.bin").unlink()
    with pytest.raises(FileNotFoundError):
        bundle.module.prepare_lidarseg(bundle.archive, bundle.base, bundle.output)


@pytest.mark.parametrize("corruption", [
    "wrong-category-count", "duplicate-index", "lost-base-category", "renamed-base-category",
])
def test_semantic_categories_preserve_complete_indices_and_base_identity(lidarseg_bundle, corruption):
    bundle = lidarseg_bundle
    categories = copy.deepcopy(bundle.categories)
    if corruption == "wrong-category-count":
        categories.pop()
    elif corruption == "duplicate-index":
        categories[-1]["index"] = 30
    elif corruption == "lost-base-category":
        categories[0]["token"] = "different-category-token"
    else:
        categories[0]["name"] = "different-category-name"
    bundle.write_archive({"v1.0-trainval/category.json": json.dumps(categories).encode()})
    with pytest.raises(ValueError):
        bundle.module.prepare_lidarseg(bundle.archive, bundle.base, bundle.output)


@pytest.mark.parametrize("kind", ["traversal", "absolute", "symlink", "hardlink"])
def test_unsafe_archive_members_cannot_escape_or_alias_overlay(lidarseg_bundle, tmp_path, kind):
    bundle = lidarseg_bundle
    escaped = tmp_path / "escaped.txt"
    info = tarfile.TarInfo(str(escaped) if kind == "absolute" else "../escaped.txt")
    info.size = 1
    if kind in ("symlink", "hardlink"):
        info.name = "lidarseg/v1.0-trainval/linked.bin"
        info.type = tarfile.SYMTYPE if kind == "symlink" else tarfile.LNKTYPE
        info.linkname = str(escaped)
        info.size = 0
    bundle.write_archive(extra_members=(info,))
    with pytest.raises(ValueError):
        bundle.module.prepare_lidarseg(bundle.archive, bundle.base, bundle.output)
    assert not escaped.exists()
    assert not (bundle.output / info.name).is_symlink()


def test_existing_output_is_refused_without_overwriting_it(lidarseg_bundle):
    bundle = lidarseg_bundle
    bundle.output.mkdir()
    sentinel = bundle.output / "preserve.txt"
    sentinel.write_text("existing output")
    with pytest.raises(FileExistsError):
        bundle.module.prepare_lidarseg(bundle.archive, bundle.base, bundle.output)
    assert sentinel.read_text() == "existing output"
    assert list(bundle.output.iterdir()) == [sentinel]


def test_report_path_cannot_write_through_a_new_overlay_data_symlink(lidarseg_bundle):
    bundle = lidarseg_bundle
    before = {path.relative_to(bundle.base): path.read_bytes()
              for path in bundle.base.rglob("*") if path.is_file()}
    report_path = bundle.output / "samples/newdir/report.json"
    assert not report_path.parent.exists()
    with pytest.raises(ValueError):
        bundle.module.prepare_lidarseg(bundle.archive, bundle.base, bundle.output,
                                        report_path=report_path)
    assert not (bundle.base / "samples/newdir").exists()
    assert not (bundle.base / "samples/newdir/report.json").exists()
    assert {path.relative_to(bundle.base): path.read_bytes()
            for path in bundle.base.rglob("*") if path.is_file()} == before
