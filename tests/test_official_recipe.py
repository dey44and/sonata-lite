"""Official optimizer schedules, block grouping, skipped batches, and resume."""

import copy
import warnings

import pytest

torch = pytest.importorskip("torch")
from torch import nn

from trainer.engine import SSLTrainer
from trainer.optim import layerwise_parameter_groups


class RecipeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.student = nn.ModuleDict({
            "backbone": nn.ModuleDict({
                "stem": nn.Linear(1, 1),
                "enc": nn.ModuleDict({
                    "enc0": nn.ModuleDict({"block0": nn.Linear(1, 1),
                                           "block1": nn.Linear(1, 1)}),
                    "enc1": nn.ModuleDict({"down": nn.Linear(1, 1),
                                           "block0": nn.Linear(1, 1)}),
                }),
            }),
            "head": nn.Linear(1, 1),
        })
        self.teacher = copy.deepcopy(self.student).requires_grad_(False)

    def forward(self, batch, teacher_temp):
        # Randomness verifies checkpoint RNG restoration as well as optimizer
        # moments, cycling beta1, block LR scales, and the teacher EMA.
        loss = sum(p.square().sum() for p in self.student.parameters()) * torch.rand(())
        return {"loss": loss, "test_matched": int(batch.get("matches", True))}

    @torch.no_grad()
    def update_teacher(self, momentum):
        for teacher, student in zip(self.teacher.parameters(), self.student.parameters()):
            teacher.mul_(momentum).add_(student, alpha=1 - momentum)


def make_recipe(path, **changes):
    torch.manual_seed(17)
    model = RecipeModel()
    config = {
        "seed": 17, "device": "cpu", "total_steps": 40, "amp": "none",
        "batch_size": 1, "num_workers": 0, "model": {}, "dataset": {},
        "output_dir": str(path),
        "optimizer": {"type": "AdamW", "lr": .004, "weight_decay": .04,
                      "layer_decay": .9},
        "lr_schedule": {"type": "OneCycleLR", "pct_start": .05,
                        "div_factor": 10, "final_div_factor": 1000,
                        "anneal_strategy": "cos"},
        "weight_decay_schedule": {"final_value": .2, "warmup_ratio": 0},
    }
    config.update(changes)
    return SSLTrainer(config, model=model, dataset=range(3))


def test_layer_groups_cover_each_parameter_once_and_keep_other_modules_at_base_lr():
    model = RecipeModel()
    groups = layerwise_parameter_groups(model.student, .004, .9)
    assert [g["lr_scale"] for g in groups] == pytest.approx([1, .81, .9, 1])
    grouped = [id(p) for group in groups for p in group["params"]]
    assert len(grouped) == len(set(grouped))
    assert set(grouped) == {id(p) for p in model.student.parameters()}
    base_ids = {id(p) for p in groups[0]["params"]}
    assert id(model.student["head"].weight) in base_ids
    assert id(model.student["backbone"]["stem"].weight) in base_ids
    assert id(model.student["backbone"]["enc"]["enc1"]["down"].weight) in base_ids
    assert all(group["lr"] == pytest.approx(.004 * group["lr_scale"]) for group in groups)


def test_onecycle_values_and_beta1_match_pytorch_and_wd_matches_cosine(tmp_path):
    trainer = make_recipe(tmp_path)
    params = [nn.Parameter(torch.ones(())) for _ in trainer.optimizer.param_groups]
    reference = torch.optim.AdamW(
        [{"params": [p], "lr": .004 * g["lr_scale"]}
         for p, g in zip(params, trainer.optimizer.param_groups)], lr=.004,
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        reference, max_lr=[g["lr"] for g in reference.param_groups], total_steps=40,
        pct_start=.05, div_factor=10, final_div_factor=1000, anneal_strategy="cos",
    )
    for step in range(40):
        expected_lrs = [group["lr"] for group in reference.param_groups]
        expected_beta = reference.param_groups[0]["betas"][0]
        result = trainer.train_step({"step": step})
        assert result["lr_max"] == pytest.approx(max(expected_lrs))
        assert result["lr_min"] == pytest.approx(min(expected_lrs))
        assert result["adam_beta1"] == pytest.approx(expected_beta)
        expected_wd = .2 + .5 * (.04 - .2) * (1 + torch.cos(torch.tensor(torch.pi * step / 40)).item())
        assert result["weight_decay"] == pytest.approx(expected_wd, abs=1e-8)
        reference.step()
        scheduler.step()
    assert result["lr_max"] == pytest.approx(.004 / 10000)
    assert trainer.lr_scheduler.last_epoch == trainer.global_step == 40


def test_no_match_batch_advances_data_curriculum_but_holds_lr_optimizer_and_teacher(tmp_path):
    trainer = make_recipe(tmp_path)
    before = {name: value.clone() for name, value in trainer.model.state_dict().items()}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = trainer.train_step({"step": 0, "matches": False})
    assert not caught
    assert not result["optimizer_step"]
    assert trainer.optimizer_steps == 0
    assert trainer.global_step == 1
    assert trainer.lr_scheduler.last_epoch == trainer.lr_scheduler_steps == 0
    for name, value in trainer.model.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)
    result = trainer.train_step({"step": 1})
    assert result["lr"] == pytest.approx(.004 / 10)
    assert result["adam_beta1"] == pytest.approx(.95)
    assert result["teacher_temp"] == pytest.approx(.07)
    assert result["weight_decay"] > .04
    assert trainer.lr_scheduler.last_epoch == trainer.lr_scheduler_steps == trainer.optimizer_steps == 1
    assert trainer.global_step == 2


class SequenceScaler:
    """Deterministic overflow, normal update, then loss-scale growth on CPU."""

    scales = (8., 4., 4., 8.)

    def __init__(self):
        self.index = 0

    def scale(self, loss):
        return loss

    def unscale_(self, optimizer):
        pass

    def get_scale(self):
        return self.scales[self.index]

    def is_enabled(self):
        return True

    def step(self, optimizer):
        if self.scales[self.index + 1] >= self.scales[self.index]:
            optimizer.step()

    def update(self):
        self.index += 1


def test_amp_overflow_holds_onecycle_and_growth_counts_as_success_like_official_pytorch(tmp_path):
    trainer = make_recipe(tmp_path)
    trainer.scaler = SequenceScaler()
    # Give the teacher a distinct state so an erroneous EMA on overflow cannot
    # hide behind identical initial student and teacher parameters.
    with torch.no_grad():
        for parameter in trainer.model.teacher.parameters():
            parameter.add_(.25)
    parameters = [nn.Parameter(torch.ones(())) for _ in trainer.optimizer.param_groups]
    reference_optimizer = torch.optim.AdamW([
        {"params": [parameter], "lr": .004 * group["lr_scale"]}
        for parameter, group in zip(parameters, trainer.optimizer.param_groups)
    ], lr=.004)
    reference_scheduler = torch.optim.lr_scheduler.OneCycleLR(
        reference_optimizer,
        max_lr=[group["lr"] for group in reference_optimizer.param_groups],
        total_steps=40, pct_start=.05, div_factor=10, final_div_factor=1000,
        anneal_strategy="cos",
    )
    history = []
    successful_updates = 0
    for step, should_update in enumerate((False, True, True)):
        before = {name: value.clone() for name, value in trainer.model.state_dict().items()}
        expected_lrs = [group["lr"] for group in reference_optimizer.param_groups]
        expected_beta1 = reference_optimizer.param_groups[0]["betas"][0]
        result = trainer.train_step({"step": step})
        history.append(result)
        assert result["optimizer_step"] == should_update
        assert result["lr_max"] == pytest.approx(max(expected_lrs))
        assert result["lr_min"] == pytest.approx(min(expected_lrs))
        assert result["adam_beta1"] == pytest.approx(expected_beta1)
        if should_update:
            successful_updates += 1
            reference_optimizer.step()
            reference_scheduler.step()
            assert any(not torch.equal(value, before[name])
                       for name, value in trainer.model.state_dict().items()
                       if name.startswith("student."))
            assert any(not torch.equal(value, before[name])
                       for name, value in trainer.model.state_dict().items()
                       if name.startswith("teacher."))
        else:
            for name, value in trainer.model.state_dict().items():
                torch.testing.assert_close(value, before[name], rtol=0, atol=0)
        assert trainer.global_step == step + 1
        assert trainer.optimizer_steps == trainer.lr_scheduler_steps == successful_updates
        assert trainer.lr_scheduler.last_epoch == reference_scheduler.last_epoch == successful_updates
        for actual, reference in zip(trainer.optimizer.param_groups, reference_optimizer.param_groups):
            assert actual["lr"] == reference["lr"]
            assert actual["betas"] == reference["betas"]
    # A consumed overflow batch still advances the WD/temperature curricula.
    assert history[0]["lr"] == history[1]["lr"] == pytest.approx(.0004)
    assert history[0]["adam_beta1"] == history[1]["adam_beta1"] == pytest.approx(.95)
    assert history[0]["teacher_temp"] == pytest.approx(.04)
    assert history[1]["teacher_temp"] == history[2]["teacher_temp"] == pytest.approx(.07)
    assert history[0]["weight_decay"] < history[1]["weight_decay"] < history[2]["weight_decay"]
    assert trainer.scaler.get_scale() == 8


def test_real_cpu_gradscaler_skips_infinite_gradient_and_then_grows_on_finite_update(tmp_path):
    trainer = make_recipe(tmp_path)
    trainer.scaler = torch.amp.GradScaler("cpu", init_scale=8, growth_interval=1)
    with torch.no_grad():
        for parameter in trainer.model.teacher.parameters():
            parameter.add_(.25)
    before = {name: value.clone() for name, value in trainer.model.state_dict().items()}
    initial_lrs = [group["lr"] for group in trainer.optimizer.param_groups]
    initial_betas = [group["betas"] for group in trainer.optimizer.param_groups]
    parameter = next(trainer.model.student.parameters())
    hook = parameter.register_hook(lambda gradient: torch.full_like(gradient, float("inf")))
    try:
        overflow = trainer.train_step({"step": 0})
    finally:
        hook.remove()
    assert not overflow["optimizer_step"]
    assert trainer.scaler.get_scale() == 4
    assert trainer.global_step == 1
    assert trainer.optimizer_steps == trainer.lr_scheduler_steps == trainer.lr_scheduler.last_epoch == 0
    assert not trainer.optimizer.state
    assert [group["lr"] for group in trainer.optimizer.param_groups] == initial_lrs
    assert [group["betas"] for group in trainer.optimizer.param_groups] == initial_betas
    for name, value in trainer.model.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)
    finite = trainer.train_step({"step": 1})
    assert finite["optimizer_step"]
    assert trainer.scaler.get_scale() == 8
    assert trainer.global_step == 2
    assert trainer.optimizer_steps == trainer.lr_scheduler_steps == trainer.lr_scheduler.last_epoch == 1
    assert trainer.optimizer.state
    assert finite["lr"] == overflow["lr"] == pytest.approx(initial_lrs[0])
    assert finite["adam_beta1"] == overflow["adam_beta1"] == pytest.approx(initial_betas[0][0])
    assert finite["weight_decay"] > overflow["weight_decay"]
    assert finite["teacher_temp"] > overflow["teacher_temp"]
    assert any(not torch.equal(value, before[name])
               for name, value in trainer.model.state_dict().items()
               if name.startswith("student."))
    assert any(not torch.equal(value, before[name])
               for name, value in trainer.model.state_dict().items()
               if name.startswith("teacher."))


def test_onecycle_resume_matches_uninterrupted_training_after_a_skipped_batch(tmp_path):
    full = make_recipe(tmp_path / "full")
    for step in range(12):
        full.train_step({"step": step, "matches": step != 2})
    expected = {name: value.clone() for name, value in full.model.state_dict().items()}
    partial = make_recipe(tmp_path / "partial")
    for step in range(5):
        partial.train_step({"step": step, "matches": step != 2})
    checkpoint = partial.save_checkpoint()
    resumed = make_recipe(tmp_path / "resume")
    resumed.load_checkpoint(checkpoint)
    for step in range(5, 12):
        resumed.train_step({"step": step})
    assert resumed.global_step == 12
    assert resumed.optimizer_steps == 11
    assert resumed.lr_scheduler_steps == resumed.lr_scheduler.last_epoch == 11
    assert resumed.lr_scheduler.state_dict() == full.lr_scheduler.state_dict()
    for actual, reference in zip(resumed.optimizer.param_groups, full.optimizer.param_groups):
        assert actual["lr"] == reference["lr"]
        assert actual["betas"] == reference["betas"]
        assert actual["weight_decay"] == reference["weight_decay"]
    for name, value in resumed.model.state_dict().items():
        torch.testing.assert_close(value, expected[name], rtol=0, atol=0)


def test_resume_rejects_changed_weight_decay_schedule(tmp_path):
    trainer = make_recipe(tmp_path / "before")
    checkpoint = trainer.save_checkpoint()
    changed = make_recipe(tmp_path / "changed", weight_decay_schedule={"final_value": .1})
    with pytest.raises(ValueError, match="weight_decay_schedule"):
        changed.load_checkpoint(checkpoint)


def test_legacy_baseline_checkpoint_without_scheduler_still_loads(tmp_path):
    changes = {"optimizer": {"lr": .001}, "lr_schedule": {},
               "weight_decay_schedule": None}
    trainer = make_recipe(tmp_path / "before", **changes)
    trainer.train_step({"step": 0})
    checkpoint = trainer.save_checkpoint()
    state = torch.load(checkpoint, weights_only=False)
    state.pop("lr_scheduler")
    state["config"].pop("weight_decay_schedule")
    state["format_version"] = 1
    torch.save(state, checkpoint)
    resumed = make_recipe(tmp_path / "after", **changes)
    resumed.load_checkpoint(checkpoint)
    assert resumed.global_step == resumed.optimizer_steps == 1
    assert resumed.lr_scheduler is None
    assert resumed.train_step({"step": 1})["optimizer_step"]


def test_format2_skipped_batch_offset_is_warned_preserved_and_resaved_explicitly(tmp_path):
    legacy = make_recipe(tmp_path / "legacy")
    for step in range(3):
        legacy.train_step({"step": step, "matches": step != 1})
    # Format2 advanced OneCycle on the skipped batch as well. Preserve that
    # historical schedule position and its optimizer LR/beta1 for migration.
    legacy.lr_scheduler.step()
    legacy.lr_scheduler_steps += 1
    checkpoint = legacy.save_checkpoint()
    state = torch.load(checkpoint, weights_only=False)
    state["format_version"] = 2
    state.pop("lr_scheduler_steps")
    torch.save(state, checkpoint)
    expected_lrs = [group["lr"] for group in state["optimizer"]["param_groups"]]
    expected_betas = [group["betas"] for group in state["optimizer"]["param_groups"]]
    resumed = make_recipe(tmp_path / "migrated")
    with pytest.warns(Warning, match="[Ll]egacy"):
        resumed.load_checkpoint(checkpoint)
    assert resumed.global_step == 3
    assert resumed.optimizer_steps == 2
    assert resumed.lr_scheduler_steps == resumed.lr_scheduler.last_epoch == 3
    assert [group["lr"] for group in resumed.optimizer.param_groups] == expected_lrs
    assert [group["betas"] for group in resumed.optimizer.param_groups] == expected_betas
    skipped = resumed.train_step({"step": 3, "matches": False})
    assert not skipped["optimizer_step"]
    assert resumed.global_step == 4
    assert resumed.optimizer_steps == 2
    assert resumed.lr_scheduler_steps == resumed.lr_scheduler.last_epoch == 3
    assert [group["lr"] for group in resumed.optimizer.param_groups] == expected_lrs
    assert [group["betas"] for group in resumed.optimizer.param_groups] == expected_betas
    resumed.train_step({"step": 4})
    assert resumed.global_step == 5
    assert resumed.optimizer_steps == 3
    assert resumed.lr_scheduler_steps == resumed.lr_scheduler.last_epoch == 4
    migrated_checkpoint = resumed.save_checkpoint()
    migrated_state = torch.load(migrated_checkpoint, weights_only=False)
    assert migrated_state["format_version"] == 3
    assert migrated_state["lr_scheduler_steps"] == 4
    expected_metrics = resumed.train_step({"step": 5})
    expected_model = {name: value.clone() for name, value in resumed.model.state_dict().items()}
    roundtrip = make_recipe(tmp_path / "roundtrip")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        roundtrip.load_checkpoint(migrated_checkpoint)
    assert not caught
    assert roundtrip.global_step == 5
    assert roundtrip.optimizer_steps == 3
    assert roundtrip.lr_scheduler_steps == roundtrip.lr_scheduler.last_epoch == 4
    actual_metrics = roundtrip.train_step({"step": 5})
    assert actual_metrics == expected_metrics
    for name, value in roundtrip.model.state_dict().items():
        torch.testing.assert_close(value, expected_model[name], rtol=0, atol=0)


@pytest.mark.parametrize("corruption", ["missing", "negative", "ahead", "behind", "last_epoch"])
def test_format3_rejects_missing_or_inconsistent_scheduler_counter(tmp_path, corruption):
    trainer = make_recipe(tmp_path / "before")
    trainer.train_step({"step": 0})
    trainer.train_step({"step": 1})
    checkpoint = trainer.save_checkpoint()
    state = torch.load(checkpoint, weights_only=False)
    assert state["format_version"] == 3
    if corruption == "missing":
        state.pop("lr_scheduler_steps")
    elif corruption == "negative":
        state["lr_scheduler_steps"] = -1
    elif corruption == "ahead":
        state["lr_scheduler_steps"] = state["global_step"] + 1
    elif corruption == "behind":
        state["lr_scheduler_steps"] = state["optimizer_steps"] - 1
    else:
        state["lr_scheduler"]["last_epoch"] -= 1
    torch.save(state, checkpoint)
    resumed = make_recipe(tmp_path / "after")
    with pytest.raises(ValueError):
        resumed.load_checkpoint(checkpoint)
