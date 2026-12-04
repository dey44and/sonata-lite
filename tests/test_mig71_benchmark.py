"""Timing math and production-style benchmark orchestration without a GPU job."""

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.benchmark_mig71 import (run_benchmark, throughput_projection,
                                     timing_distribution, workload_evidence)


def test_projection_accounts_for_frames_job_overhead_and_six_hour_reserve():
    report = throughput_projection(300, 900, 4800, 1758, successful_updates=297,
                                   once_per_job_overhead_seconds=120)
    assert report["seconds_per_consumed_batch"] == 3
    assert report["frames_per_second"] == pytest.approx(16 / 3)
    assert report["successful_optimizer_updates_per_second"] == .33
    assert report["target_consumed_batches"] == 351600
    assert report["projected_training_seconds"] == 1054800
    assert report["projected_job_seconds"] == 1054920
    assert report["available_seconds_after_safety_reserve"] == 583200
    assert not report["fits_seven_days_with_six_hour_reserve"]
    assert report["margin_seconds_after_safety_reserve"] == -471720


def test_budget_boundary_is_inclusive_and_counts_initialization_and_finish():
    available = 7 * 86400 - 6 * 3600
    batches_per_epoch = 100
    exact_seconds = (available - 100) / (200 * batches_per_epoch)
    report = throughput_projection(1, exact_seconds, 16, batches_per_epoch,
                                   successful_updates=1, once_per_job_overhead_seconds=100)
    assert report["fits_seven_days_with_six_hour_reserve"]
    assert report["margin_seconds_after_safety_reserve"] == pytest.approx(0)
    report = throughput_projection(1, exact_seconds + .01, 16, batches_per_epoch,
                                   successful_updates=1, once_per_job_overhead_seconds=100)
    assert not report["fits_seven_days_with_six_hour_reserve"]


def test_projection_adjusts_one_save_per_300_measured_to_production_one_per_250():
    report = throughput_projection(
        300, 630, 4800, 10, successful_updates=300,
        periodic_checkpoint_seconds=30, periodic_checkpoint_count=1,
        checkpoint_interval_batches=250,
    )
    assert report["seconds_per_consumed_batch"] == 2.1
    assert report["seconds_per_batch_excluding_periodic_checkpoints"] == 2
    assert report["projected_periodic_checkpoint_count"] == 8
    assert report["projected_periodic_checkpoint_seconds"] == 240
    assert report["projected_training_seconds_raw_window_extrapolation"] == 4200
    assert report["projected_training_seconds"] == 4240
    assert report["training_estimate_valid"]
    assert report["checkpoint_cadence_adjustment_available"]


def test_projection_uses_eighty_epoch_horizon_and_its_checkpoint_cadence():
    report = throughput_projection(
        300, 630, 4800, 1758, successful_updates=300, target_epochs=80,
        periodic_checkpoint_seconds=30, periodic_checkpoint_count=1,
        checkpoint_interval_batches=250,
    )
    assert report["target_epochs"] == 80
    assert report["target_consumed_batches"] == 140640
    assert report["projected_periodic_checkpoint_count"] == 562
    assert report["projected_periodic_checkpoint_seconds"] == 16860
    assert report["projected_training_seconds"] == 298140
    assert report["projected_training_seconds_raw_window_extrapolation"] == 295344
    assert report["fits_seven_days_with_six_hour_reserve"]
    assert "80-epoch" in report["projection_method"]


@pytest.mark.parametrize("epochs", [0, -1, True, 80.0, "80", None])
def test_projection_rejects_epoch_targets_that_are_not_positive_integers(epochs):
    with pytest.raises(ValueError, match="target_epochs must be a positive integer"):
        throughput_projection(1, 1, 16, 1758, successful_updates=1, target_epochs=epochs)


def test_overflow_biased_timing_is_explicitly_invalid():
    report = throughput_projection(300, 600, 4800, 10, successful_updates=296)
    assert report["successful_optimizer_update_fraction"] == pytest.approx(296 / 300)
    assert not report["training_estimate_valid"]
    assert not report["checkpoint_cadence_adjustment_available"]


@pytest.mark.parametrize("batches,seconds,samples,epoch", [
    (0, 1, 1, 1), (1, 0, 1, 1), (1, 1, 0, 1), (1, 1, 1, 0),
])
def test_projection_rejects_invalid_measurements(batches, seconds, samples, epoch):
    with pytest.raises(ValueError, match="positive"):
        throughput_projection(batches, seconds, samples, epoch, successful_updates=0)


class FakeClock:
    seconds = 0.0

    def __call__(self):
        return self.seconds

    def advance(self, seconds):
        self.seconds += seconds


class FakeTrainer:
    def __init__(self, config, clock, events):
        self.config, self.clock, self.events = config, clock, events
        self.output_dir = Path(config["output_dir"])
        self.device = SimpleNamespace(type="cpu")
        self.dataset = range(12)
        self.global_step = self.optimizer_steps = 0
        self.wandb_run_id = None
        clock.advance(5)

    def make_loader(self):
        self.clock.advance(2)

        def batches():
            for step in range(self.config["total_steps"]):
                self.clock.advance(1)  # Actual next(loader), not train-step-only timing.
                yield {"step": step, "batch_size": self.config["batch_size"]}

        return batches()

    def train_step(self, batch):
        self.clock.advance(2)
        assert batch["step"] == self.global_step
        self.events.append(("train", self.global_step))
        stepped = self.global_step not in (1, 3)
        self.global_step += 1
        self.optimizer_steps += int(stepped)
        return {"step": batch["step"], "optimizer_step": stepped,
                "optimizer_steps": self.optimizer_steps, "test_matched": 1,
                "loss": 1.0}

    def save_checkpoint(self):
        self.clock.advance(4)
        self.events.append(("checkpoint", self.global_step))
        (self.output_dir / "last.pt").write_text(json.dumps({
            "config": self.config, "global_step": self.global_step,
            "wandb": {"run_id": self.wandb_run_id},
        }))


class FakeLogger:
    def __init__(self, config, output_dir, *, run_id, clock, events):
        self.config, self.clock, self.events = config, clock, events
        self.run_id = run_id

    def start(self):
        self.clock.advance(3)
        self.run_id = "separate-benchmark-id"
        self.run = SimpleNamespace(url="https://wandb.ai/test-team/sonata-lite/runs/separate-benchmark-id")

    def log(self, metrics, *, final):
        self.events.append(("log", metrics["step"], final))
        if metrics["step"] % self.config["wandb"]["log_every"] == 0 or final:
            self.clock.advance(.5)

    def finish(self, *, exit_code):
        self.clock.advance(2)
        self.events.append(("finish", exit_code))


def config_for_test(tmp_path):
    return {
        "device": "cuda", "total_steps": 1200, "batch_size": 2,
        "num_workers": 8, "prefetch_factor": 1, "drop_last": True,
        "dataset": {"augmentation": {"max_size": 16384,
                                    "mask_schedule": {"total_steps": 1200}}},
        "lr_schedule": {"type": "OneCycleLR", "pct_start": .05},
        "output_dir": str(tmp_path / "production"), "log_every": 2, "save_every": 3,
        "wandb": {"enabled": False, "project": "sonata-lite", "entity": "test-team",
                  "name": "production", "id": "production-id", "log_every": 2},
    }


def test_window_includes_loader_logging_and_periodic_saves_preserves_schedule_and_identity(tmp_path):
    clock, events, sync_times = FakeClock(), [], []
    config = config_for_test(tmp_path)
    before = copy.deepcopy(config)

    def synchronize():
        sync_times.append(clock())
        clock.advance(.1)

    def emit(text, **kwargs):
        if "step" in json.loads(text):
            clock.advance(.25)

    report = run_benchmark(
        config, tmp_path / "benchmark", warmup_batches=2, measure_batches=4,
        trainer_factory=lambda config: FakeTrainer(config, clock, events),
        logger_factory=lambda config, output_dir, run_id: FakeLogger(
            config, output_dir, run_id=run_id, clock=clock, events=events),
        synchronize=synchronize, clock=clock, emit=emit,
        device_information={"name": "injected CPU test"},
    )
    assert config == before
    assert len(sync_times) == 2
    timing = report["timing_seconds"]
    assert timing["initialization_including_wandb_and_loader_start"] == 10
    assert timing["runtime_warmup"] == pytest.approx(6.85)
    # Four loader reads + updates, three W&B/console writes, two scheduled
    # checkpoints, and the ending CUDA boundary synchronization are all timed.
    assert timing["measured_window_including_periodic_checkpoints_and_logging"] == pytest.approx(22.35)
    assert timing["completion_checkpoint_outside_measured_window"] == 4
    assert timing["wandb_finish_outside_measured_window"] == 2
    assert timing["invocation_before_report_write"] == pytest.approx(45.2)
    assert report["measured_periodic_checkpoints"] == 2
    assert report["measured_periodic_checkpoint_seconds"] == 8
    assert report["projection"]["projected_training_seconds"] == pytest.approx(5905)
    assert not report["projection"]["training_estimate_valid"]
    assert report["phases"]["measured"]["successful_optimizer_updates"] == 3
    assert report["phases"]["measured"]["amp_overflow_skips"] == 1
    assert report["phases"]["measured"]["consumed_frames"] == 8
    assert report["final_global_step"] == 6
    assert report["final_successful_optimizer_updates"] == 4
    assert report["wandb_run_url"] == "https://wandb.ai/test-team/sonata-lite/runs/separate-benchmark-id"
    assert report["preserved_total_schedule_steps"] == 1200
    assert report["target_epochs"] == report["projection"]["target_epochs"] == 200
    assert report["schedule_lr_warmup_batches"] == 60
    assert report["num_workers"] == 8
    assert report["crop_max_size"] == 16384
    cpu_timing = report["phases"]["measured"]["timing_distributions"]
    assert cpu_timing["data_wait_seconds"]["total_seconds"] == 4
    assert cpu_timing["data_wait_seconds"]["mean_seconds"] == 1
    assert cpu_timing["train_step_seconds"]["total_seconds"] == 8
    assert cpu_timing["logging_seconds"]["total_seconds"] == pytest.approx(2.25)
    assert cpu_timing["checkpoint_seconds"]["total_seconds"] == 8
    assert cpu_timing["default_stream_data_wait_seconds"]["count"] == 0
    assert not report["instrumentation"]["cuda_wait_events_enabled"]
    saved = json.loads((tmp_path / "benchmark" / "last.pt").read_text())
    assert saved["config"]["total_steps"] == 1200
    assert saved["config"]["dataset"] == before["dataset"]
    assert saved["config"]["wandb"]["enabled"]
    assert saved["config"]["wandb"]["mode"] == "online"
    assert saved["config"]["wandb"]["entity"] == "test-team"
    assert saved["config"]["wandb"]["name"].startswith("mig71-benchmark-")
    assert "id" not in saved["config"]["wandb"]
    assert saved["wandb"]["run_id"] == "separate-benchmark-id"
    assert events.index(("log", 2, False)) < events.index(("checkpoint", 3))
    assert events[-1] == ("finish", 0)
    assert (tmp_path / "benchmark" / "BENCHMARK_ONLY.txt").is_file()
    assert json.loads((tmp_path / "benchmark" / "benchmark.json").read_text()) == report
    assert len((tmp_path / "benchmark" / "metrics.jsonl").read_text().splitlines()) == 6
    diagnostics = [json.loads(row) for row in (tmp_path / "benchmark" / "diagnostics.jsonl").read_text().splitlines()]
    assert [row["step"] for row in diagnostics] == list(range(6))
    assert all(row["default_stream_data_wait_seconds"] is None for row in diagnostics)


def test_refuses_reusing_output_reduced_dataset_and_shortened_schedule(tmp_path):
    config = config_for_test(tmp_path)
    production = Path(config["output_dir"])
    with pytest.raises(ValueError, match="separate"):
        run_benchmark(config, production)
    existing = tmp_path / "existing"
    existing.mkdir()
    with pytest.raises(FileExistsError):
        run_benchmark(config, existing)
    limited = copy.deepcopy(config)
    limited["dataset"]["max_samples"] = 2
    with pytest.raises(ValueError, match="full training split"):
        run_benchmark(limited, tmp_path / "limited")
    with pytest.raises(ValueError, match="preserved full training horizon"):
        run_benchmark(config, tmp_path / "too-long", measure_batches=1200)


def test_timing_percentiles_and_wall_fraction_are_explicit():
    summary = timing_distribution([.1, .4, 2, .05, .7, 1.5], 10)
    assert summary["count"] == 6
    assert summary["total_seconds"] == pytest.approx(4.75)
    assert summary["mean_seconds"] == pytest.approx(4.75 / 6)
    assert summary["p50_seconds"] == pytest.approx(.55)
    assert summary["p95_seconds"] == pytest.approx(1.875)
    assert summary["max_seconds"] == 2
    assert summary["fraction_of_phase_wall_time"] == pytest.approx(.475)
    assert timing_distribution([], 0)["p95_seconds"] is None


class QueueDelayTrainer(FakeTrainer):
    waits = {1: (.1, .4, 2, .05, .7, 1.5), 2: (.1, .2, .4, .02, .2, .3)}

    def make_loader(self):
        self.clock.advance(2)

        def batches():
            for step, wait in enumerate(self.waits[self.config["prefetch_factor"]]):
                self.clock.advance(wait)
                yield {
                    "step": step, "batch_size": self.config["batch_size"],
                    "meta": [{"sample_token": f"sample-{step}-{index}"} for index in range(2)],
                    "global": {"offset": [2, 5]}, "masked_global": {"offset": [3, 7]},
                    "local": {"offset": [5, 13]},
                }

        return batches()


def test_queue_diagnostics_distinguish_cpu_wait_from_overlap_and_preserve_ab_workload(tmp_path):
    results, all_rows = {}, {}
    config = config_for_test(tmp_path)
    for factor in (1, 2):
        clock, events, synchronizations = FakeClock(), [], []
        queued_gpu_seconds = iter((0, 1, .5, 1, 1, 0))
        recorded_events = []

        class DeferredWaitEvent:
            def record_before_wait(self):
                self.stream_start = clock() + next(queued_gpu_seconds)
                self.start_recorded = True

            def record_after_wait(self):
                assert self.start_recorded
                self.stream_end = max(self.stream_start, clock())
                self.phase_sync_required = 1 if len(recorded_events) <= 2 else 2

            def elapsed_seconds(self):
                # Event timestamps must not be resolved inside the batch loop.
                assert len(synchronizations) >= self.phase_sync_required
                return self.stream_end - self.stream_start

        def event_factory():
            event = DeferredWaitEvent()
            recorded_events.append(event)
            return event

        def synchronize():
            synchronizations.append(clock())

        class CheckPayloadLogger(FakeLogger):
            def log(self, metrics, *, final):
                assert set(metrics) == {"step", "optimizer_step", "optimizer_steps", "test_matched", "loss"}
                super().log(metrics, final=final)

        output = tmp_path / f"prefetch-{factor}"
        results[factor] = run_benchmark(
            config, output, warmup_batches=2, measure_batches=4, prefetch_factor=factor,
            trainer_factory=lambda cfg: QueueDelayTrainer(cfg, clock, events),
            logger_factory=lambda cfg, directory, run_id: CheckPayloadLogger(
                cfg, directory, run_id=run_id, clock=clock, events=events),
            synchronize=synchronize, clock=clock, emit=lambda *args, **kwargs: None,
            device_information={"name": "injected CPU queue test"},
            data_wait_event_factory=event_factory,
        )
        assert len(synchronizations) == 2
        assert len(recorded_events) == 6
        rows = [json.loads(row) for row in (output / "diagnostics.jsonl").read_text().splitlines()]
        all_rows[factor] = rows
        saved_config = json.loads((output / "config.json").read_text())
        assert saved_config["prefetch_factor"] == factor
        assert saved_config["num_workers"] == 8
        assert saved_config["dataset"] == config["dataset"]
        assert results[factor]["instrumentation"]["cuda_wait_events_enabled"]
    timing1 = results[1]["phases"]["measured"]["timing_distributions"]
    timing2 = results[2]["phases"]["measured"]["timing_distributions"]
    assert timing1["data_wait_seconds"]["total_seconds"] == pytest.approx(4.25)
    assert timing1["data_wait_seconds"]["p50_seconds"] == pytest.approx(1.1)
    assert timing1["data_wait_seconds"]["p95_seconds"] == pytest.approx(1.925)
    assert timing1["default_stream_data_wait_seconds"]["total_seconds"] == pytest.approx(3)
    assert timing2["default_stream_data_wait_seconds"]["total_seconds"] == pytest.approx(.3)
    assert timing2["data_wait_seconds"]["total_seconds"] < timing1["data_wait_seconds"]["total_seconds"]
    # A CPU wait of .4 seconds overlaps one second already queued on the GPU.
    assert all_rows[1][1]["data_wait_seconds"] == pytest.approx(.4)
    assert all_rows[1][1]["default_stream_data_wait_seconds"] == 0
    for left, right in zip(all_rows[1], all_rows[2]):
        assert left["sample_tokens"] == right["sample_tokens"]
        assert left["packed_point_counts"] == right["packed_point_counts"] == {
            "global": 5, "masked_global": 7, "local": 13}
    assert config["prefetch_factor"] == 1


def test_workload_evidence_never_reads_a_cuda_offset():
    class UnreadableCudaOffset:
        is_cuda = True

        def __len__(self):
            raise AssertionError("must not touch CUDA offsets")

    evidence = workload_evidence({"global": {"offset": UnreadableCudaOffset()}})
    assert evidence == {"sample_tokens": [], "packed_point_counts": {}}


@pytest.mark.parametrize("workers,factor", [(8, 0), (8, -1), (4, 2)])
def test_prefetch_override_requires_positive_factor_and_eight_workers(tmp_path, workers, factor):
    config = config_for_test(tmp_path)
    config["num_workers"] = workers
    with pytest.raises(ValueError, match="prefetch-factor"):
        run_benchmark(config, tmp_path / "bad-prefetch", prefetch_factor=factor)


def test_run_preserves_resolved_eighty_epoch_nuscenes_horizon_and_projects_saves(tmp_path):
    clock, events = FakeClock(), []
    config = config_for_test(tmp_path)
    config.update(epochs=80, total_steps=140640, batch_size=16, save_every=250)
    config["dataset"]["augmentation"]["mask_schedule"]["total_steps"] = 140640

    class NuScenesSizeTrainer(FakeTrainer):
        def __init__(self, config, clock, events):
            super().__init__(config, clock, events)
            self.dataset = range(28130)

    report = run_benchmark(
        config, tmp_path / "eighty-epochs",
        trainer_factory=lambda cfg: NuScenesSizeTrainer(cfg, clock, events),
        logger_factory=lambda cfg, directory, run_id: FakeLogger(
            cfg, directory, run_id=run_id, clock=clock, events=events),
        synchronize=lambda: None, clock=clock, emit=lambda *args, **kwargs: None,
        device_information={"name": "injected CPU eighty-epoch test"},
    )
    assert report["batches_per_epoch"] == 1758
    assert report["preserved_total_schedule_steps"] == 140640
    assert report["target_epochs"] == 80
    assert report["projection"]["target_epochs"] == 80
    assert report["projection"]["target_consumed_batches"] == 140640
    assert report["projection"]["projected_periodic_checkpoint_count"] == 562
    assert report["projection"]["projected_periodic_checkpoint_seconds"] == 562 * 4
    assert report["measured_periodic_checkpoints"] == 1
    assert report["final_global_step"] == 330
    saved = json.loads((tmp_path / "eighty-epochs" / "last.pt").read_text())
    assert saved["config"]["epochs"] == 80
    assert saved["config"]["total_steps"] == 140640


@pytest.mark.parametrize("epochs,total_steps,message", [
    (80, 1200, "disagree with total_steps"),
    (None, 1201, "not divisible by batches_per_epoch"),
    (80.0, 480, "configured epochs must be a positive integer"),
])
def test_run_rejects_inconsistent_or_ambiguous_epoch_horizons(tmp_path, epochs, total_steps, message):
    clock, events = FakeClock(), []
    config = config_for_test(tmp_path)
    config["total_steps"] = total_steps
    if epochs is not None:
        config["epochs"] = epochs
    with pytest.raises(ValueError, match=message):
        run_benchmark(
            config, tmp_path / "wrong-horizon", warmup_batches=1, measure_batches=1,
            trainer_factory=lambda cfg: FakeTrainer(cfg, clock, events),
            synchronize=lambda: None, clock=clock,
            device_information={"name": "injected CPU horizon-validation test"},
        )
