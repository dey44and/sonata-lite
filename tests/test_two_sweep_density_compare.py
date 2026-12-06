"""Eligible-anchor matching and temporal density use raw weighted counts."""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from experiments.nuscenes_av2_mixture.two_sweep_density.compare import (
    LABELS, cohort_index, compare_studies, resummarize_report,
)
from scripts.inspect_view_spatial_coverage import spatial_statistics


def spatial(x, count):
    xyz = np.tile([x, 0., 0.], (count, 1))
    return spatial_statistics(xyz, center=[x, 0, 0])


def frame_counts(current, historical=0):
    total = current+historical
    counts = {"0": current}
    if historical:
        counts["1"] = historical
    return {"frame_counts": counts,
            "current_point_count": current, "history_point_count": historical,
            "current_fraction": current/total, "history_fraction": historical/total}


def record(source, token, scene, count, distance, index, available, weight, *, double=False):
    current = spatial(distance, count)
    combined = spatial(distance, count*2) if double else deepcopy(current)
    views = {name: deepcopy(current if name.startswith("local_") else combined)
             for name in ("global_0", "global_1", "local_0", "local_1", "local_2", "local_3",
                          "masked_global_0", "masked_global_1")}
    unions = {name: {"spatial": deepcopy(current if name == "local" else combined),
                     "shared_point_count": combined["point_count"],
                     "shared_points_by_range": combined["points_by_range"],
                     "retention_fraction": .5 if double and name == "local" else 1.}
              for name in ("global", "local", "all")}
    return {"source": source, "sample_token": token, "scene": scene,
            "global_sample_index": index, "training_step": 7888,
            "available_scene_frames": available, "sampling_weight": weight,
            "raw": deepcopy(combined), "shared": combined, "views": views, "unions": unions}


def attach_temporal(row, *, double):
    count = row["raw"]["point_count"]//2 if double else row["raw"]["point_count"]
    used = 2 if double else 1
    row["temporal"] = {"sweeps_requested": used, "sweeps_used": used,
                       "sweep_ages_s": [0., .045 if row["sample_token"] == "a" else .055] if double else [0.],
                       "local_frame_policy": "reference", "raw": frame_counts(count, count if double else 0),
                       "shared": frame_counts(count, count if double else 0),
                       "views": {name: frame_counts(stats["point_count"] if name.startswith("local_") else count,
                                                    count if double and not name.startswith("local_") else 0)
                                 for name, stats in row["views"].items()}}


@pytest.fixture
def studies(tmp_path):
    base = json.loads((Path(__file__).resolve().parents[1]/"reports/sampling_coverage/nuscenes-av2-view-spatial-coverage.json").read_text())
    cohort = {"status": "complete", "complete": True,
              "source_namespace_offsets": {"nuscenes": 0, "av2": 12}, "sources": {}}
    groups = {"nuscenes": [{"scene": "A", "tokens": ["a"], "available_scene_frames": 9, "sampling_weight": 9.},
                            {"scene": "B", "tokens": ["b"], "available_scene_frames": 1, "sampling_weight": 1.}],
              "av2": [{"scene": "C", "tokens": ["c", "d"], "available_scene_frames": 4, "sampling_weight": 2.}]}
    for source in groups:
        cohort["sources"][source] = {"available_training_frames": 12 if source == "nuscenes" else 4,
                                      "eligible_training_frames": 10 if source == "nuscenes" else 4,
                                      "available_scenes": len(groups[source]), "selected_scenes": len(groups[source]),
                                      "selected_frames": sum(len(v["tokens"]) for v in groups[source]),
                                      "cohort": deepcopy(groups[source])}
    one_rows = [record("nuscenes", "a", "A", 1, 1., 0, 10, 5.),
                record("nuscenes", "excluded", "A", 3, 25., 1, 10, 5.),
                record("nuscenes", "b", "B", 10, 70., 2, 2, 2.),
                record("av2", "c", "C", 3, 25., 12, 4, 2.),
                record("av2", "d", "C", 3, 25., 13, 4, 2.)]
    two_rows = [record("nuscenes", "a", "A", 1, 1., 0, 9, 9., double=True),
                record("nuscenes", "b", "B", 10, 70., 2, 1, 1., double=True),
                deepcopy(one_rows[-2]), deepcopy(one_rows[-1])]
    for row in two_rows:
        attach_temporal(row, double=row["source"] == "nuscenes")
    old_groups = deepcopy(groups)
    old_groups["nuscenes"][0].update(tokens=["a", "excluded"], available_scene_frames=10, sampling_weight=5.)
    old_groups["nuscenes"][1].update(available_scene_frames=2, sampling_weight=2.)
    modes = {}
    for mode, rows in (("single", one_rows), ("double", two_rows)):
        modes[mode] = {}
        for label in LABELS:
            report = deepcopy(base)
            report.update(requested_frames=len(rows), successful_frames=len(rows), failed_frames=0)
            path = tmp_path/f"{mode}-{label}.jsonl"
            path.write_text("".join(json.dumps(row)+"\n" for row in rows))
            report["records_jsonl"] = str(path)
            low = float(label.split("-")[0])
            for source in report["training_dataset_config"]["sources"]:
                source["dataset"]["augmentation"]["global_view_scale"] = [low, 1.]
                if mode == "double" and source["name"] == "nuscenes":
                    source["dataset"]["reader"].update(sweeps=2, max_sweep_age_s=.06)
            for source, plan in report["plans"].items():
                chosen = groups[source] if mode == "double" else old_groups[source]
                plan.update(available_training_frames=12 if source == "nuscenes" else 4,
                            available_scenes=len(chosen), selected_scenes=len(chosen),
                            selected_frames=sum(len(v["tokens"]) for v in chosen),
                            cohort=deepcopy(chosen), global_view_scale=[low, 1.])
            modes[mode][label] = report
    return modes["single"], modes["double"], cohort


def mutate_journal(report, mutate):
    path = Path(report["records_jsonl"])
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    mutate(rows)
    path.write_text("".join(json.dumps(row)+"\n" for row in rows))


def test_old_journal_is_filtered_and_reweighted_before_summary(studies):
    single, _, cohort = studies
    result, identities = resummarize_report(single[LABELS[0]], cohort, mode="single")
    assert result["successful_frames"] == 4
    assert result["journal_validation"]["excluded_original_frames"] == 1
    assert ("nuscenes", "excluded") not in identities
    stats = result["sources"]["nuscenes"]["baselines"]["shared"]
    assert stats["mean_points_per_view"] == pytest.approx((9*1+1*10)/10)
    assert stats["sampling_weight_sum"] == 10
    assert result["sources"]["av2"]["baselines"]["shared"]["mean_points_per_view"] == 3


def test_density_ratios_use_frame_means_and_local_retention_is_not_point_share(studies):
    single, double, cohort = studies
    result = compare_studies(single, double, cohort)
    assert result["av2_per_frame_geometry_identical"] is True
    assert result["preserved_current_frame_cardinality_checks"] == 6
    density = result["density"]["shared"]
    assert density["nuscenes_single_to_av2_ratio"] == pytest.approx(1.9/3)
    assert density["nuscenes_two_to_av2_ratio"] == pytest.approx(3.8/3)
    assert density["nuscenes_two_to_single_ratio"] == 2
    stats = result["variants"][LABELS[0]]["sources"]["nuscenes_two"]
    assert stats["unions"]["local"]["shared_point_retention_fraction"] == .5
    assert stats["unions"]["local"]["current_frame_reference_retention_fraction"] == 1
    assert sum(v["point_share"] for v in stats["groups"]["local"]["distance_bins"]) == pytest.approx(1)
    temporal = stats["temporal"]
    assert temporal["stages"]["local"]["history_point_fraction"] == 0
    assert temporal["stages"]["shared"]["mean_current_points_per_view"] == pytest.approx(1.9)
    assert temporal["history_age_mean_s"] == pytest.approx(.046)
    assert temporal["history_age_histogram_ms_lower_edge"] == {"45": 1, "55": 1}


@pytest.mark.parametrize("kind", ["duplicate", "missing", "error", "wrong_scene", "wrong_weight", "wrong_index"])
def test_bad_old_journal_or_namespace_is_rejected(studies, kind):
    single, _, cohort = studies
    report = single[LABELS[0]]
    def mutate(rows):
        if kind == "duplicate": rows.append(deepcopy(rows[0]))
        elif kind == "missing": rows.pop(0)
        elif kind == "error": rows[0]["error"] = "InvalidInput"
        elif kind == "wrong_scene": rows[0]["scene"] = "wrong"
        elif kind == "wrong_weight": rows[0]["sampling_weight"] = 8
        else: rows[0]["global_sample_index"] = 1000
    mutate_journal(report, mutate)
    with pytest.raises(ValueError):
        resummarize_report(report, cohort, mode="single")


@pytest.mark.parametrize("kind", ["cohort_duplicate", "cohort_weight", "cohort_partial", "report_partial", "report_source"])
def test_invalid_cohort_and_partial_or_wrong_source_reports_are_rejected(studies, kind):
    single, _, cohort = studies
    report = single[LABELS[0]]
    if kind == "cohort_duplicate": cohort["sources"]["nuscenes"]["cohort"][0]["tokens"].append("a")
    elif kind == "cohort_weight": cohort["sources"]["nuscenes"]["cohort"][0]["sampling_weight"] = 3
    elif kind == "cohort_partial": cohort["complete"] = False
    elif kind == "report_partial": report["status"] = "running"
    else: report["sources"]["bad"] = report["sources"].pop("av2")
    with pytest.raises(ValueError):
        resummarize_report(report, cohort, mode="single")


@pytest.mark.parametrize("kind", ["missing_temporal", "too_old", "wrong_used", "historical_local", "av2_changed", "current_cardinality", "index_changed", "local_policy", "other_reader_change"])
def test_cross_mode_temporal_or_geometry_violations_fail(studies, kind):
    single, double, cohort = studies
    report = double[LABELS[0]]
    if kind == "local_policy":
        for candidate in double.values():
            candidate["training_dataset_config"]["sources"][0]["dataset"]["augmentation"]["local_frame_policy"] = "all"
    elif kind == "other_reader_change":
        for candidate in double.values():
            candidate["training_dataset_config"]["sources"][0]["dataset"]["reader"]["rgb"]["occlusion_tolerance_m"] = .3
    else:
        def mutate(rows):
            row = rows[0]
            if kind == "missing_temporal": row.pop("temporal")
            elif kind == "too_old": row["temporal"]["sweep_ages_s"][1] = .07
            elif kind == "wrong_used": row["temporal"]["sweeps_used"] = 1
            elif kind == "historical_local": row["temporal"]["views"]["local_0"] = frame_counts(0, row["views"]["local_0"]["point_count"])
            elif kind == "av2_changed": rows[-1]["views"]["global_0"]["crop_radius_xy_p90_m"] = 99
            elif kind == "current_cardinality":
                row["temporal"]["shared"] = frame_counts(0, row["shared"]["point_count"])
            else: row["global_sample_index"] += 1
        mutate_journal(report, mutate)
    with pytest.raises(ValueError):
        compare_studies(single, double, cohort)
