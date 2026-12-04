"""Full SSL snapshots follow consumed data epochs and resume the exact next batch."""

import errno

import pytest

torch = pytest.importorskip("torch")

from test_training_engine import TinyDataset, make_trainer


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def epoch_paths(trainer):
    return sorted((trainer.output_dir / "checkpoints").glob("epoch_*.pt"))


@pytest.mark.parametrize(
    "drop_last,total_steps,batches_per_epoch,expected",
    [
        (False, 5, 2, ["epoch_0001.pt", "epoch_0002.pt"]),
        (True, 3, 1, ["epoch_0001.pt", "epoch_0002.pt", "epoch_0003.pt"]),
    ],
)
def test_epoch_boundaries_use_actual_sampler_batches(
    tmp_path, drop_last, total_steps, batches_per_epoch, expected
):
    trainer = make_trainer(tmp_path, batch_size=2, drop_last=drop_last,
                           total_steps=total_steps, save_every=100)
    trainer.run()
    paths = epoch_paths(trainer)
    assert [path.name for path in paths] == expected
    for epoch, path in enumerate(paths, 1):
        state = load(path)
        assert state["global_step"] == epoch * batches_per_epoch
        progress = state["data_progress"]
        assert progress["dataset_size"] == 3
        assert progress["batches_per_epoch"] == batches_per_epoch
        assert progress["completed_epochs"] == epoch
        assert progress["batches_into_epoch"] == 0
    assert load(trainer.output_dir / "last.pt")["global_step"] == total_steps


def test_epoch_checkpoint_contains_teacher_student_and_full_resume_state(tmp_path):
    trainer = make_trainer(
        tmp_path, total_steps=6, save_every=100,
        lr_schedule={"type": "OneCycleLR", "pct_start": .5},
    )
    trainer.run(stop_after=3)
    state = load(trainer.output_dir / "checkpoints" / "epoch_0001.pt")
    assert any(key.startswith("student.backbone.") for key in state["model"])
    assert any(key.startswith("teacher.backbone.") for key in state["model"])
    assert any(key.startswith("student.mask_head.") for key in state["model"])
    assert any(key.startswith("teacher.mask_head.") for key in state["model"])
    for key, tensor in trainer.model.state_dict().items():
        torch.testing.assert_close(state["model"][key], tensor.cpu(), rtol=0, atol=0)
    assert state["global_step"] == state["optimizer_steps"] == state["lr_scheduler_steps"] == 3
    assert state["optimizer"]["state"]
    assert state["optimizer"]["param_groups"]
    assert state["lr_scheduler"]["last_epoch"] == 3
    assert state["scaler"] == trainer.scaler.state_dict()
    assert state["config"] == trainer.config
    assert {"python", "numpy", "torch", "cuda"} <= set(state["rng"])
    assert state["wandb"] == {"run_id": trainer.wandb_run_id}


def test_partial_stop_does_not_label_incomplete_epoch_as_completed(tmp_path):
    trainer = make_trainer(tmp_path, total_steps=6, save_every=100)
    trainer.run(stop_after=2)
    assert epoch_paths(trainer) == []
    partial = load(trainer.output_dir / "last.pt")
    assert partial["global_step"] == 2
    assert partial["data_progress"]["completed_epochs"] == 0
    assert partial["data_progress"]["batches_into_epoch"] == 2
    resumed = make_trainer(tmp_path / "resumed", total_steps=6, save_every=100)
    resumed.load_checkpoint(trainer.output_dir / "last.pt")
    resumed.run(stop_after=1)
    assert [p.name for p in epoch_paths(resumed)] == ["epoch_0001.pt"]
    assert load(epoch_paths(resumed)[0])["global_step"] == 3


def test_epoch_resume_matches_uninterrupted_dropout_and_onecycle(tmp_path):
    options = {"total_steps": 6, "save_every": 100,
               "lr_schedule": {"type": "OneCycleLR", "pct_start": .5}}
    full = make_trainer(tmp_path / "full", **options)
    full_history = full.run()
    full_state = load(full.output_dir / "last.pt")
    part = make_trainer(tmp_path / "part", **options)
    part.run(stop_after=3)
    resumed = make_trainer(tmp_path / "resumed", **options)
    resumed.load_checkpoint(part.output_dir / "checkpoints" / "epoch_0001.pt")
    resumed_history = resumed.run()
    resumed_state = load(resumed.output_dir / "last.pt")
    assert [row["step"] for row in resumed_history] == [3, 4, 5]
    assert [row["lr"] for row in resumed_history] == [row["lr"] for row in full_history[3:]]
    assert [row["loss"] for row in resumed_history] == [row["loss"] for row in full_history[3:]]
    for key in full_state["model"]:
        torch.testing.assert_close(resumed_state["model"][key], full_state["model"][key], rtol=0, atol=0)
    assert resumed_state["lr_scheduler"] == full_state["lr_scheduler"]
    assert resumed_state["data_progress"] == full_state["data_progress"]
    torch.testing.assert_close(resumed_state["rng"]["torch"], full_state["rng"]["torch"], rtol=0, atol=0)
    for index in full_state["optimizer"]["state"]:
        for key, value in full_state["optimizer"]["state"][index].items():
            torch.testing.assert_close(resumed_state["optimizer"]["state"][index][key], value, rtol=0, atol=0)


def test_stop_request_saves_completed_batch_without_waiting_for_epoch(tmp_path):
    trainer = make_trainer(tmp_path, total_steps=6, save_every=100)
    train_step = trainer.train_step

    def request_after_two_batches(batch):
        metrics = train_step(batch)
        if trainer.global_step == 2:
            trainer.request_stop(reason="SIGUSR1")
        return metrics

    trainer.train_step = request_after_two_batches
    history = trainer.run()
    assert len(history) == 2
    assert trainer.global_step == 2
    assert epoch_paths(trainer) == []
    state = load(trainer.output_dir / "last.pt")
    assert state["global_step"] == 2
    assert state["data_progress"]["batches_into_epoch"] == 2
    resumed = make_trainer(tmp_path / "resumed", total_steps=6, save_every=100)
    resumed.load_checkpoint(trainer.output_dir / "last.pt")
    assert resumed.global_step == 2
    assert next(iter(resumed.make_loader()))["step"] == 2
    resumed.run(stop_after=1)
    assert resumed.global_step == 3


def test_epoch_is_counted_even_when_optimizer_updates_are_skipped(tmp_path):
    trainer = make_trainer(tmp_path, total_steps=3, save_every=100)
    train_step = trainer.train_step

    def unmatched_batch(batch):
        batch["masked_global"]["origin_coord"] += 100
        batch["local"]["origin_coord"] += 100
        return train_step(batch)

    trainer.train_step = unmatched_batch
    trainer.run()
    state = load(trainer.output_dir / "checkpoints" / "epoch_0001.pt")
    assert state["global_step"] == 3
    assert state["optimizer_steps"] == 0
    assert state["data_progress"]["completed_epochs"] == 1


def test_epoch_archives_can_be_disabled_without_disabling_last_checkpoint(tmp_path):
    trainer = make_trainer(tmp_path, total_steps=3, save_every_epoch=False)
    trainer.run()
    assert epoch_paths(trainer) == []
    assert load(trainer.output_dir / "last.pt")["global_step"] == 3


def test_legacy_checkpoint_without_data_progress_still_resumes(tmp_path):
    trainer = make_trainer(tmp_path / "original", total_steps=6)
    trainer.run(stop_after=1)
    state = load(trainer.output_dir / "last.pt")
    state.pop("data_progress")
    legacy = tmp_path / "legacy.pt"
    torch.save(state, legacy)
    resumed = make_trainer(tmp_path / "resumed", total_steps=6)
    resumed.load_checkpoint(legacy)
    assert resumed.global_step == 1
    assert next(iter(resumed.make_loader()))["step"] == 1


def test_resume_rejects_changed_actual_dataset_size(tmp_path, monkeypatch):
    trainer = make_trainer(tmp_path / "original", total_steps=6)
    checkpoint = trainer.save_checkpoint()
    monkeypatch.setattr(TinyDataset, "__len__", lambda self: 4)
    changed = make_trainer(tmp_path / "changed", total_steps=6)
    with pytest.raises(ValueError, match="dataset|batches"):
        changed.load_checkpoint(checkpoint)


def test_resume_rejects_reordered_same_size_scan_tokens(tmp_path, monkeypatch):
    monkeypatch.setattr(TinyDataset, "sample_tokens", ("scan-a", "scan-b", "scan-c"), raising=False)
    trainer = make_trainer(tmp_path / "original", total_steps=6)
    checkpoint = trainer.save_checkpoint()
    monkeypatch.setattr(TinyDataset, "sample_tokens", ("scan-b", "scan-a", "scan-c"))
    changed = make_trainer(tmp_path / "changed", total_steps=6)
    with pytest.raises(ValueError, match="dataset|fingerprint|sample"):
        changed.load_checkpoint(checkpoint)


def test_preexisting_stop_file_saves_without_fetching_or_training(tmp_path):
    stop_file = tmp_path / "stop.requested"
    stop_file.touch()
    trainer = make_trainer(tmp_path / "run", total_steps=6)

    def forbidden_loader():
        raise AssertionError("stop request must be checked before fetching input")

    trainer.make_loader = forbidden_loader
    assert trainer.run(stop_file=stop_file) == []
    state = load(trainer.output_dir / "last.pt")
    assert state["global_step"] == state["optimizer_steps"] == 0
    assert state["stop_reason"]
    assert epoch_paths(trainer) == []


def test_stop_file_created_during_step_commits_batch_then_resumes(tmp_path):
    stop_file = tmp_path / "stop.requested"
    trainer = make_trainer(tmp_path / "run", total_steps=6, save_every=100)
    train_step = trainer.train_step

    def request_after_two_batches(batch):
        result = train_step(batch)
        if trainer.global_step == 2:
            stop_file.touch()
        return result

    trainer.train_step = request_after_two_batches
    assert len(trainer.run(stop_file=stop_file)) == 2
    state = load(trainer.output_dir / "last.pt")
    assert state["global_step"] == 2
    assert state["stop_reason"]
    stop_file.unlink()
    resumed = make_trainer(tmp_path / "resumed", total_steps=6, save_every=100)
    resumed.load_checkpoint(trainer.output_dir / "last.pt")
    resumed.run(stop_after=1, stop_file=stop_file)
    assert resumed.global_step == 3


def test_failed_atomic_write_preserves_previous_last_and_epoch(tmp_path, monkeypatch):
    trainer = make_trainer(tmp_path, total_steps=6)
    trainer.run(stop_after=3)
    latest = trainer.output_dir / "last.pt"
    epoch = trainer.output_dir / "checkpoints" / "epoch_0001.pt"
    original = latest.read_bytes()
    assert epoch.read_bytes() == original

    def failing_save(_state, stream):
        stream.write(b"incomplete checkpoint")
        raise OSError("simulated storage write failure")

    monkeypatch.setattr(torch, "save", failing_save)
    with pytest.raises(OSError, match="simulated storage"):
        trainer.save_checkpoint()
    assert latest.read_bytes() == original
    assert epoch.read_bytes() == original
    assert not list(trainer.output_dir.rglob("*.tmp"))


def test_cross_filesystem_epoch_archive_copies_full_state_and_remains_immutable(tmp_path, monkeypatch):
    from trainer import engine

    def cross_filesystem_link(_source, _destination):
        raise OSError(errno.EXDEV, "simulated cross-device link")

    monkeypatch.setattr(engine.os, "link", cross_filesystem_link)
    trainer = make_trainer(tmp_path, total_steps=6, save_every=100)
    trainer.run(stop_after=3)
    latest = trainer.output_dir / "last.pt"
    epoch = trainer.output_dir / "checkpoints" / "epoch_0001.pt"
    archived_bytes = epoch.read_bytes()
    assert latest.read_bytes() == archived_bytes
    state = load(epoch)
    assert state["global_step"] == 3
    assert any(key.startswith("student.") for key in state["model"])
    assert any(key.startswith("teacher.") for key in state["model"])
    assert state["optimizer"]["state"]
    trainer.run(stop_after=1)
    assert load(latest)["global_step"] == 4
    assert epoch.read_bytes() == archived_bytes
    assert not list(trainer.output_dir.rglob("*.tmp"))


def test_archive_permission_failure_keeps_last_and_existing_epoch_intact(tmp_path, monkeypatch):
    from trainer import engine

    trainer = make_trainer(tmp_path, total_steps=6, save_every=100)
    trainer.run(stop_after=3)
    latest = trainer.output_dir / "last.pt"
    epoch = trainer.output_dir / "checkpoints" / "epoch_0001.pt"
    original = latest.read_bytes()

    def denied_link(_source, _destination):
        raise PermissionError(errno.EACCES, "simulated archive permission failure")

    monkeypatch.setattr(engine.os, "link", denied_link)
    with pytest.raises(PermissionError, match="simulated archive permission"):
        trainer._archive_epoch_checkpoint(latest)
    assert latest.read_bytes() == original
    assert epoch.read_bytes() == original
    assert not list(trainer.output_dir.rglob("*.tmp"))
