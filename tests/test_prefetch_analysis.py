"""Controlled prefetch comparisons from synthetic complete benchmark artifacts."""

import json

import pytest

from scripts.analyze_prefetch import analyze_comparison, main, TIMING_FIELDS
from scripts.benchmark_mig71 import timing_distribution


def write_run(directory, factor, *, batch_seconds=2.0, cpu_wait=.002, stream_gap=.001, epochs=200):
    directory.mkdir(parents=True, exist_ok=True)
    config = {
        "batch_size": 16, "num_workers": 8, "prefetch_factor": factor,
        "total_steps": epochs * 1758, "output_dir": str(directory), "save_every": 250,
        "optimizer": {"lr": .004 * 16 / 96},
        "dataset": {"split": "train", "augmentation": {"max_size": 16384}},
        "wandb": {"enabled": True, "mode": "online", "project": "sonata-lite",
                  "name": f"benchmark-prefetch-{factor}", "log_every": 10},
        "benchmark": {"measured_batches": 300},
    }
    if epochs != 200:
        config["epochs"] = epochs
    rows = []
    for step in range(330):
        phase = "runtime_warmup" if step < 30 else "measured"
        checkpoint = 3.0 if (step + 1) % 250 == 0 else 0.0
        rows.append({
            "phase": phase, "step": step, "phase_batch": step + 1 if step < 30 else step - 29,
            "batch_size": 16, "prefetch_factor": factor, "optimizer_step": True,
            "data_wait_seconds": cpu_wait,
            "train_step_seconds": batch_seconds - cpu_wait - .005,
            "logging_seconds": .004, "checkpoint_seconds": checkpoint,
            "batch_cpu_wall_seconds": batch_seconds + checkpoint,
            "instrumentation_and_bookkeeping_seconds": .001,
            "default_stream_data_wait_seconds": stream_gap,
            "sample_tokens": [f"sample-{step}-{index}" for index in range(16)],
            "packed_point_counts": {"global": 1000 + step, "masked_global": 1000 + step,
                                    "local": 500 + step},
        })
    phases = {}
    for phase in ("runtime_warmup", "measured"):
        selected = [row for row in rows if row["phase"] == phase]
        wall = sum(row["batch_cpu_wall_seconds"] for row in selected)
        phases[phase] = {
            "consumed_batches": len(selected), "consumed_frames": len(selected) * 16,
            "successful_optimizer_updates": len(selected), "skipped_batches": 0,
            "amp_overflow_skips": 0, "no_match_skips": 0, "wall_seconds": wall,
            "timing_distributions": {key: timing_distribution([row[key] for row in selected], wall)
                                     for key in TIMING_FIELDS},
        }
    target = config["total_steps"]
    training_seconds = target * batch_seconds + (target // 250) * 3
    report = {
        "status": "completed", "batch_size": 16, "num_workers": 8, "prefetch_factor": factor,
        "runtime_warmup_batches": 30, "measured_batches": 300, "batches_per_epoch": 1758,
        "dataset_size": 28130, "preserved_total_schedule_steps": target,
        "final_global_step": 330, "final_successful_optimizer_updates": 330,
        "gpu": {"cuda_visible_devices": "MIG-same-uuid"}, "phases": phases,
        "timing_seconds": {"measured_window_including_periodic_checkpoints_and_logging":
                           phases["measured"]["wall_seconds"]},
        "projection": {"target_epochs": epochs, "target_consumed_batches": target,
                       "projected_training_seconds": training_seconds,
                       "projected_job_seconds": training_seconds + 20,
                       "checkpoint_cadence_adjustment_available": True},
        "wandb_run_url": f"https://example.test/prefetch-{factor}",
    }
    (directory / "config.json").write_text(json.dumps(config))
    (directory / "benchmark.json").write_text(json.dumps(report))
    (directory / "diagnostics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


@pytest.fixture
def pair(tmp_path):
    write_run(tmp_path / "prefetch-1", 1)
    write_run(tmp_path / "prefetch-2", 2, batch_seconds=1.98)
    return tmp_path


def mutate(path, change, *, lines=False):
    value = ([json.loads(line) for line in path.read_text().splitlines()] if lines
             else json.loads(path.read_text()))
    change(value)
    path.write_text("".join(json.dumps(row) + "\n" for row in value) if lines else json.dumps(value))


def test_controlled_comparison_reports_timing_projection_blocks_and_small_gain(pair):
    report = analyze_comparison(pair)
    assert report["controlled_comparison"]
    assert all(report["controls"].values())
    assert report["control_failures"] == []
    baseline = report["runs"]["prefetch_1"]
    assert baseline["mean_seconds_per_batch"] == pytest.approx(2.01)
    assert baseline["frames_per_second"] == pytest.approx(16 / 2.01)
    assert baseline["normalized_200_epoch_training_days"] == pytest.approx((351600 * 2 + 1406 * 3) / 86400)
    assert baseline["projected_training_epochs"] == 200
    assert baseline["projected_training_days"] == baseline["normalized_200_epoch_training_days"]
    assert baseline["projected_job_days"] == baseline["normalized_200_epoch_job_days"]
    cpu = baseline["timing_distributions"]["data_wait_seconds"]
    assert cpu["mean_seconds"] == pytest.approx(.002)
    assert cpu["p95_seconds"] == pytest.approx(.002)
    assert cpu["fraction_of_phase_wall_time"] == pytest.approx(.6 / 603)
    gap = baseline["timing_distributions"]["default_stream_data_wait_seconds"]
    assert gap["mean_seconds"] == pytest.approx(.001)
    assert gap["p95_seconds"] == pytest.approx(.001)
    assert gap["fraction_of_phase_wall_time"] == pytest.approx(.3 / 603)
    assert report["comparison"]["raw_throughput_improvement_percent"] == pytest.approx((603 / 597 - 1) * 100)
    assert report["verdict"]["prefetch_benefit"] == "no_demonstrated_meaningful_benefit"
    assert report["verdict"]["loader_diagnosis"] == "data_wait_not_major"
    blocks = report["measured_blocks_50"]
    assert len(blocks) == 6
    assert blocks[0]["prefetch_1_steps"] == blocks[0]["prefetch_2_steps"] == [30, 79]
    assert blocks[0]["seconds_per_batch_difference_pf2_minus_pf1"] == pytest.approx(-.02)
    assert blocks[4]["prefetch_1"]["mean_checkpoint_seconds"] == .06
    assert any("Sequential cache" in caveat for caveat in report["caveats"])
    assert any("not whole-device utilization" in caveat for caveat in report["caveats"])
    assert report["comparison"]["projected_job_days_difference_pf2_minus_pf1"] == report["comparison"]["normalized_200_epoch_job_days_difference_pf2_minus_pf1"]


def test_configured_80_epoch_comparison_is_valid_without_false_200_epoch_labels(pair):
    for factor, seconds in ((1, 2.0), (2, 1.98)):
        write_run(pair / f"prefetch-{factor}", factor, batch_seconds=seconds, epochs=80)
    report = analyze_comparison(pair)
    assert report["controlled_comparison"]
    assert report["control_failures"] == []
    for factor, seconds in ((1, 2.0), (2, 1.98)):
        summary = report["runs"][f"prefetch_{factor}"]
        assert summary["projected_training_epochs"] == 80
        assert summary["projected_training_days"] == pytest.approx((140640 * seconds + 562 * 3) / 86400)
        assert summary["projected_job_days"] > summary["projected_training_days"]
        assert not any("200_epoch" in key for key in summary)
    assert "projected_job_days_difference_pf2_minus_pf1" in report["comparison"]
    assert not any("200_epoch" in key for key in report["comparison"])


@pytest.mark.parametrize("target_epochs", [0, -1, True, 80.5, 81])
def test_projection_requires_positive_integer_epochs_matching_its_step_horizon(pair, target_epochs):
    for factor in (1, 2):
        write_run(pair / f"prefetch-{factor}", factor, epochs=80)
    mutate(pair / "prefetch-2" / "benchmark.json",
           lambda report: report["projection"].update(target_epochs=target_epochs))
    report = analyze_comparison(pair)
    assert not report["controlled_comparison"]
    assert any("projection epoch count" in failure for failure in report["control_failures"])


def test_configured_epoch_count_must_match_the_projection(pair):
    for factor in (1, 2):
        write_run(pair / f"prefetch-{factor}", factor, epochs=80)
    mutate(pair / "prefetch-2" / "config.json", lambda config: config.update(epochs=79))
    report = analyze_comparison(pair)
    assert not report["controlled_comparison"]
    assert not report["controls"]["matching_training_and_logging_configuration"]
    assert any("configured epoch count differs" in failure for failure in report["control_failures"])


def test_large_gain_remains_explicitly_order_confounded(pair):
    write_run(pair / "prefetch-2", 2, batch_seconds=1.8)
    report = analyze_comparison(pair)
    assert report["controlled_comparison"]
    assert report["comparison"]["checkpoint_adjusted_throughput_improvement_percent"] > 3
    assert report["verdict"]["prefetch_benefit"] == "observed_speedup_requires_counterbalanced_confirmation"


def test_wait_classification_uses_both_cpu_and_cuda_shares(pair):
    write_run(pair / "prefetch-1", 1, cpu_wait=.2, stream_gap=.1)
    report = analyze_comparison(pair)
    assert report["controlled_comparison"]
    assert report["verdict"]["loader_diagnosis"] == "data_wait_requires_inspection"


@pytest.mark.parametrize("problem", [
    "learning_rate", "logging_project", "gpu_uuid", "sample_token", "point_count", "missing_step",
    "overflow", "skipped_update", "missing_tokens", "nonfinite_timing", "incorrect_p95", "incorrect_wait_share",
])
def test_mismatched_or_incomplete_evidence_cannot_claim_controlled_comparison(pair, problem):
    directory = pair / "prefetch-2"
    if problem in ("learning_rate", "logging_project"):
        def change(config):
            config["optimizer"]["lr"] = .1 if problem == "learning_rate" else config["optimizer"]["lr"]
            if problem == "logging_project":
                config["wandb"]["project"] = "different-project"
        mutate(directory / "config.json", change)
    elif problem in ("gpu_uuid", "overflow", "incorrect_p95", "incorrect_wait_share"):
        def change(report):
            if problem == "gpu_uuid":
                report["gpu"]["cuda_visible_devices"] = "MIG-different-uuid"
            elif problem == "overflow":
                report["phases"]["measured"]["amp_overflow_skips"] = 1
            else:
                stats = report["phases"]["measured"]["timing_distributions"]["data_wait_seconds"]
                stats["p95_seconds" if problem == "incorrect_p95" else "fraction_of_phase_wall_time"] = -1
        mutate(directory / "benchmark.json", change)
    else:
        def change(rows):
            if problem == "missing_step":
                rows.pop(50)
            elif problem == "sample_token":
                rows[50]["sample_tokens"][0] = "different-sample"
            elif problem == "point_count":
                rows[50]["packed_point_counts"]["global"] += 1
            elif problem == "skipped_update":
                rows[50]["optimizer_step"] = False
            elif problem == "missing_tokens":
                rows[50]["sample_tokens"] = []
            else:
                rows[50]["data_wait_seconds"] = float("nan")
        mutate(directory / "diagnostics.jsonl", change, lines=True)
    report = analyze_comparison(pair)
    assert not report["controlled_comparison"]
    assert report["control_failures"]
    assert report["verdict"]["prefetch_benefit"] == "inconclusive_uncontrolled"
    if problem in ("nonfinite_timing", "incorrect_wait_share", "incorrect_p95"):
        assert report["runs"]["prefetch_2"]["loader_diagnosis"] != "data_wait_not_major"


def test_allowed_run_identity_changes_do_not_hide_training_config_checks(pair):
    def change(config):
        config["output_dir"] = "/another/benchmark-directory"
        config["wandb"]["name"] = "different-run-name"
        config["wandb"]["id"] = "different-run-id"
        config["benchmark"] = {"different": "run metadata"}
    mutate(pair / "prefetch-2" / "config.json", change)
    assert analyze_comparison(pair)["controlled_comparison"]


def test_cli_writes_comparison_without_modifying_inputs(pair, capsys):
    inputs = {path: path.read_bytes() for path in pair.glob("prefetch-*/*")}
    assert main(["--directory", str(pair)]) == 0
    report = json.loads((pair / "comparison.json").read_text())
    assert report == json.loads(capsys.readouterr().out)
    assert report["controlled_comparison"]
    assert not report["verdict"]["configuration_changed"]
    assert all(path.read_bytes() == original for path, original in inputs.items())


def test_missing_benchmark_artifact_fails_clearly_without_a_comparison(tmp_path):
    with pytest.raises(SystemExit) as error:
        main(["--directory", str(tmp_path)])
    assert error.value.code == 2
    assert not (tmp_path / "comparison.json").exists()
