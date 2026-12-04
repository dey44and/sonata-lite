"""Mixed-source frame selection, augmentation seeds and checkpoint data plans."""

from copy import deepcopy
import json
import random

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from augmentation import NuScenesSSLViews, build_input_features
from builder import build_dataset
from trainer.data import StepBatchSampler, collate_ssl_views
from trainer.engine import SSLTrainer
from trainer.mixed_data import MixedSSLDataset, MixtureStepBatchSampler, OutdoorSSLDataset


class FakeReader:
    split = "train"

    def __init__(self, size=6, *, rgb=True):
        self.sample_tokens = tuple(str(index) for index in range(size))
        self.feature_dim = 7 if rgb else 4
        self.rgb = rgb

    def read(self, token):
        index = int(token)
        point_index = np.arange(64)
        xyz = np.column_stack((point_index * .12, (point_index % 7) * .2,
                               (point_index % 5) * .17)).astype(np.float32)
        point = {"coord": xyz, "origin_coord": xyz.copy(),
                 "strength": np.full((len(xyz), 1), .2 + index * .01, dtype=np.float32),
                 "point_id": point_index, "frame_id": np.zeros(len(xyz), dtype=np.int64)}
        if self.rgb:
            point["color"] = np.tile([60, 120, 180], (len(xyz), 1)).astype(np.float32)
            point["color_valid"] = np.ones(len(xyz), dtype=bool)
        point["feat"] = build_input_features(xyz, point["strength"], point.get("color"))
        return {"point": point, "meta": {"sample_token": token}}


def outdoor(size=6, *, rgb=True, split="train", seed=42, **augmentation):
    reader = FakeReader(size, rgb=rgb)
    reader.split = split
    return OutdoorSSLDataset(reader, split=split, seed=seed,
                             augmentation=NuScenesSSLViews(max_size=16, **augmentation))


def mixture(*, second_cap=4, rgb=True):
    return MixedSSLDataset([
        {"name": "nuscenes", "dataset": outdoor(4, rgb=rgb)},
        {"name": "av2", "dataset": outdoor(12, rgb=rgb), "samples_per_epoch": second_cap},
    ])


def assert_nested_equal(left, right):
    if isinstance(right, dict):
        assert left.keys() == right.keys()
        for key in right:
            assert_nested_equal(left[key], right[key])
    elif isinstance(right, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            assert_nested_equal(a, b)
    elif isinstance(right, np.ndarray):
        np.testing.assert_array_equal(left, right)
    elif isinstance(right, torch.Tensor):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    else:
        assert left == right


def test_official_proposed_mixture_size_and_epoch_counts():
    sampler = MixtureStepBatchSampler([28130, 110071], [None, 35000], 64, 78880,
                                      source_names=["nuscenes", "av2"], drop_last=True)
    assert sampler.universe_size == 138201
    assert sampler.effective_epoch_size == 63130
    assert sampler.batches_per_epoch == 986
    order = sampler.epoch_indices(0)
    assert len(order) == len(np.unique(order)) == 63130
    assert (order < 28130).sum() == 28130
    assert (order >= 28130).sum() == 35000
    assert all(0 <= index < 138201 for index in order)


def test_av2_subsets_rotate_but_reconstruct_exactly_and_leave_rng_untouched():
    sampler = MixtureStepBatchSampler([10, 100], [None, 20], 2, 60, seed=7)
    before = np.random.get_state()
    first, second = sampler.epoch_indices(0), sampler.epoch_indices(1)
    assert set(first[first >= 10]) != set(second[second >= 10])
    np.testing.assert_array_equal(first, sampler.epoch_indices(0))
    assert_nested_equal(np.random.get_state(), before)
    assert set(first[first < 10]) == set(range(10))


@pytest.mark.parametrize("world_size", [1, 2, 4])
@pytest.mark.parametrize("drop_last", [False, True])
def test_rank_shards_reconstruct_global_mixture_and_resume(world_size, drop_last):
    options = dict(source_sizes=[8, 50], source_limits=[None, 12], batch_size=8,
                   total_steps=9, seed=19, drop_last=drop_last)
    expected = list(MixtureStepBatchSampler(**options))
    ranks = [list(MixtureStepBatchSampler(**options, rank=rank, world_size=world_size))
             for rank in range(world_size)]
    for step, batch in enumerate(expected):
        assert [request for shard in ranks for request in shard[step]] == batch
        indices = [index for index, _ in batch]
        assert len(indices) == len(set(indices))
        assert all(planned_step == step for _, planned_step in batch)
    for rank in range(world_size):
        resumed = list(MixtureStepBatchSampler(**options, rank=rank, world_size=world_size,
                                              start_step=4))
        assert resumed == ranks[rank][4:]


def test_union_is_shuffled_before_rank_sharding_and_default_uncapped_matches_legacy():
    options = dict(batch_size=8, total_steps=12, seed=23, drop_last=True)
    custom = list(MixtureStepBatchSampler([16, 16], [None, None], **options))
    ordinary = list(StepBatchSampler(32, **options))
    assert custom == ordinary
    # A globally mixed shuffle does not permanently bind a rank to one source.
    for rank in range(2):
        requests = [index for batch in MixtureStepBatchSampler(
            [16, 16], [None, None], **options, rank=rank, world_size=2) for index, _ in batch]
        assert any(index < 16 for index in requests) and any(index >= 16 for index in requests)


@pytest.mark.parametrize("sizes,limits", [([], []), ([5], []), ([5], [6]), ([5], [0]), ([5], [True])])
def test_invalid_caps_are_rejected(sizes, limits):
    with pytest.raises(ValueError):
        MixtureStepBatchSampler(sizes, limits, 2, 4)


def test_policy_fingerprint_tracks_caps_and_seed_but_not_rank_count():
    one = MixtureStepBatchSampler([8, 30], [None, 12], 8, 4, seed=3, drop_last=True)
    four = MixtureStepBatchSampler([8, 30], [None, 12], 8, 4, seed=3, drop_last=True, world_size=4)
    changed = MixtureStepBatchSampler([8, 30], [None, 13], 8, 4, seed=3, drop_last=True)
    reseeded = MixtureStepBatchSampler([8, 30], [None, 12], 8, 4, seed=4, drop_last=True)
    assert one.policy_fingerprint == four.policy_fingerprint
    assert one.policy_fingerprint != changed.policy_fingerprint != reseeded.policy_fingerprint
    json.dumps(one.progress_config)


def test_composite_namespaces_identities_and_augmentation_rng():
    dataset = mixture()
    assert len(dataset) == 16 and dataset.effective_epoch_size == 8
    assert dataset.sample_tokens[0] == "nuscenes:0"
    assert dataset.sample_tokens[4] == "av2:0"
    first, other = dataset[(0, 7)], dataset[(4, 7)]
    assert first["meta"]["dataset"] == "nuscenes"
    assert other["meta"]["dataset"] == "av2"
    assert first["meta"]["global_sample_index"] == 0
    assert other["meta"]["global_sample_index"] == 4
    assert first["meta"]["mixture_sample_token"] == "nuscenes:0"
    assert not np.array_equal(first["global_views"][0]["coord"], other["global_views"][0]["coord"])
    assert_nested_equal(dataset[(0, 7)], first)


def test_outdoor_augmentation_preserves_callers_rng():
    dataset = outdoor()
    np_before, py_before, torch_before = np.random.get_state(), random.getstate(), torch.get_rng_state()
    dataset[(0, 5)]
    assert_nested_equal(np.random.get_state(), np_before)
    assert random.getstate() == py_before
    torch.testing.assert_close(torch.get_rng_state(), torch_before, rtol=0, atol=0)


def test_mixed_sources_require_train_splits_and_compatible_packed_contracts():
    train = outdoor()
    with pytest.raises(ValueError, match="training split"):
        MixedSSLDataset([{"name": "heldout", "dataset": outdoor(split="val")}])
    with pytest.raises(ValueError, match="feature channels"):
        MixedSSLDataset([{"name": "a", "dataset": train}, {"name": "b", "dataset": outdoor(rgb=False)}])
    with pytest.raises(ValueError, match="voxel size"):
        MixedSSLDataset([{"name": "a", "dataset": train}, {"name": "b", "dataset": outdoor(grid_size=.2)}])
    with pytest.raises(ValueError, match="cap exceeds"):
        MixedSSLDataset([{"name": "a", "dataset": train, "samples_per_epoch": 7}])


def test_reader_object_cannot_relabel_validation_data_as_training():
    reader = FakeReader()
    reader.split = "val"
    with pytest.raises(ValueError, match="reader and dataset splits differ"):
        OutdoorSSLDataset(reader, split="train")
    heldout = OutdoorSSLDataset(reader)
    assert heldout.split == "val"
    with pytest.raises(ValueError, match="training split"):
        MixedSSLDataset([{"name": "heldout", "dataset": heldout}])


def test_mixed_sources_reject_native_lidar_and_ego_frame_mismatch():
    lidar, ego = FakeReader(), FakeReader()
    lidar.coordinate_frame, ego.coordinate_frame = "lidar", "ego"
    lidar_dataset = OutdoorSSLDataset(lidar)
    ego_dataset = OutdoorSSLDataset(ego)
    with pytest.raises(ValueError, match="coordinate frame"):
        MixedSSLDataset([{"name": "nuscenes", "dataset": lidar_dataset},
                         {"name": "av2", "dataset": ego_dataset}])
    with pytest.raises(ValueError, match="coordinate frame"):
        MixedSSLDataset([{"name": "known", "dataset": ego_dataset},
                         {"name": "unknown", "dataset": OutdoorSSLDataset(FakeReader())}])


def test_matching_known_frames_and_all_unspecified_test_readers_are_supported():
    left, right = FakeReader(), FakeReader()
    left.coordinate_frame = right.coordinate_frame = "ego"
    dataset = MixedSSLDataset([{"name": "a", "dataset": OutdoorSSLDataset(left)},
                               {"name": "b", "dataset": OutdoorSSLDataset(right)}])
    assert dataset.coordinate_frame == "ego"
    assert mixture().coordinate_frame is None


def test_builder_accepts_recursive_mixture_without_cuda_dependencies():
    # Reader construction is mocked; registry/transform recursion is real.
    from registry import DATASETS
    class ReaderDataset(OutdoorSSLDataset):
        def __init__(self, size=4, augmentation=None):
            super().__init__(FakeReader(size), augmentation=augmentation)
    DATASETS.register_module(name="MixedTestReaderDataset", module=ReaderDataset, force=True)
    config = {"type": "MixedSSLDataset", "sources": [
        {"name": "a", "dataset": {"type": "MixedTestReaderDataset", "size": 4,
                                   "augmentation": {"type": "NuScenesSSLViews", "max_size": 16}}},
        {"name": "b", "dataset": {"type": "MixedTestReaderDataset", "size": 8,
                                   "augmentation": {"type": "NuScenesSSLViews", "max_size": 16}},
         "samples_per_epoch": 4},
    ]}
    before = deepcopy(config)
    dataset = build_dataset(config)
    assert config == before
    assert dataset.feature_dim == 7 and len(dataset) == 12
    assert dataset.make_batch_sampler(2, 4).batches_per_epoch == 4


def test_spawned_mixture_workers_produce_identical_planned_views():
    dataset = mixture()
    options = dict(batch_size=4, total_steps=2, seed=42, drop_last=True, rank=1, world_size=2)
    expected = list(DataLoader(dataset, batch_sampler=dataset.make_batch_sampler(**options),
                               num_workers=0, collate_fn=collate_ssl_views))
    actual = list(DataLoader(dataset, batch_sampler=dataset.make_batch_sampler(**options),
                             num_workers=1, multiprocessing_context="spawn", collate_fn=collate_ssl_views))
    assert_nested_equal(actual, expected)


def test_engine_uses_effective_mixture_epochs_and_exact_resume(tmp_path):
    from test_training_engine import make_trainer
    original = make_trainer(tmp_path / "template", total_steps=8, batch_size=2, drop_last=True)
    options = dict(original.config, save_every=1, save_every_epoch=True)
    def make(path, cap=4):
        return SSLTrainer(dict(options, output_dir=str(path)), model=deepcopy(original.model),
                          dataset=mixture(second_cap=cap, rgb=False))
    full = make(tmp_path / "full")
    assert full.dataset_size == 16 and full.batches_per_epoch == 4
    assert full.data_progress()["sampling_plan"]["effective_epoch_size"] == 8
    expected_history = full.run()
    partial = make(tmp_path / "partial")
    partial.run(stop_after=3)
    state = torch.load(partial.output_dir / "last.pt", map_location="cpu", weights_only=False)
    assert state["data_progress"]["batches_into_epoch"] == 3
    resumed = make(tmp_path / "resumed")
    resumed.load_checkpoint(partial.output_dir / "last.pt")
    history = resumed.run()
    assert history == expected_history[3:]
    assert_nested_equal(resumed.model.state_dict(), full.model.state_dict())
    assert (resumed.output_dir / "checkpoints/epoch_0002.pt").exists()
    changed = make(tmp_path / "changed", cap=5)
    assert changed.batches_per_epoch == full.batches_per_epoch
    with pytest.raises(ValueError, match="sampling_plan"):
        changed.load_checkpoint(partial.output_dir / "last.pt")


def _mixed_ddp_worker(rank, directory):
    from datetime import timedelta
    from pathlib import Path
    import torch.distributed as dist
    from trainer.ssl import SSLModel
    from test_distributed_training import DistributedTinyBackbone
    directory = Path(directory)
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method="file://" + str(directory / "store"),
                            rank=rank, world_size=2, timeout=timedelta(seconds=40))
    try:
        def make(path):
            torch.manual_seed(17)
            model = SSLModel(DistributedTinyBackbone(.1), head_in_channels=6,
                             up_cast_level=0, head_hidden_channels=10,
                             head_embed_channels=5, head_num_prototypes=5,
                             num_local_view=4)
            config = {"seed": 17, "device": "cpu", "total_steps": 4,
                      "batch_size": 4, "drop_last": True, "num_workers": 0,
                      "amp": "none", "output_dir": str(path),
                      "model": {}, "dataset": {}, "save_every": 1,
                      "optimizer": {"lr": .0002}}
            return SSLTrainer(config, model=model, dataset=mixture(rgb=False))

        first = make(directory / "partial")
        assert first.batches_per_epoch == 2
        shard = next(iter(first.make_loader()))
        gathered = [None, None]
        dist.all_gather_object(gathered, [meta["global_sample_index"] for meta in shard["meta"]])
        assert len(set(gathered[0] + gathered[1])) == 4
        first.run(stop_after=2)
        resumed = make(directory / "resumed")
        resumed.load_checkpoint(first.output_dir / "last.pt")
        assert resumed.data_progress()["completed_epochs"] == 1
        assert resumed.data_progress()["sampling_plan"]["effective_epoch_size"] == 8
        resumed.run()
        state = torch.load(resumed.output_dir / "last.pt", map_location="cpu", weights_only=False)
        assert state["format_version"] == 4
        assert state["data_progress"]["completed_epochs"] == 2
        assert state["global_step"] == state["optimizer_steps"] == 4
        replicas = [None, None]
        dist.all_gather_object(replicas, {name: value.detach().clone()
                                        for name, value in resumed.model.state_dict().items()})
        assert_nested_equal(replicas[0], replicas[1])
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="requires Gloo")
def test_real_ddp_mixture_factory_checkpoint_and_source_shards(tmp_path):
    torch.multiprocessing.spawn(_mixed_ddp_worker, args=(str(tmp_path),), nprocs=2, join=True)
