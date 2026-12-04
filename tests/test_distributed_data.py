"""Global SSL batch sharding retains the existing experiment and data clock."""

import json

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from augmentation import MaskSchedule, NuScenesSSLViews
from trainer.data import NuScenesSSLDataset, StepBatchSampler, collate_ssl_views, seed_worker


@pytest.mark.parametrize("world_size", [1, 2, 4])
@pytest.mark.parametrize("drop_last", [False, True])
def test_rank_shards_reconstruct_the_single_process_global_batches(world_size, drop_last):
    # 28 scans gives a shorter retained tail of four scans on every world size.
    options = dict(dataset_size=28, batch_size=8, total_steps=13, seed=19,
                   drop_last=drop_last)
    global_batches = list(StepBatchSampler(**options))
    samplers = [StepBatchSampler(**options, rank=rank, world_size=world_size)
                for rank in range(world_size)]
    shards = [list(sampler) for sampler in samplers]
    for sampler in samplers:
        assert sampler.batches_per_epoch == (3 if drop_last else 4)
        assert sampler.local_batch_size == 8 // world_size
        assert len(sampler) == len(global_batches)
    for step, expected in enumerate(global_batches):
        reconstructed = [request for rank_batches in shards for request in rank_batches[step]]
        assert reconstructed == expected
        local_lengths = [len(rank_batches[step]) for rank_batches in shards]
        assert len(set(local_lengths)) == 1 and local_lengths[0] > 0
        indices = [index for index, _ in reconstructed]
        assert len(indices) == len(set(indices))
        assert all(planned_step == step for _, planned_step in reconstructed)


@pytest.mark.parametrize("world_size", [1, 2, 4])
@pytest.mark.parametrize("start_step", [0, 1, 3, 4, 7, 12, 13])
def test_each_rank_resumes_at_exact_next_planned_batch(world_size, start_step):
    options = dict(dataset_size=28, batch_size=8, total_steps=13, seed=42)
    for rank in range(world_size):
        complete = list(StepBatchSampler(**options, rank=rank, world_size=world_size))
        resumed = StepBatchSampler(**options, start_step=start_step,
                                   rank=rank, world_size=world_size)
        assert len(resumed) == 13 - start_step
        assert list(resumed) == complete[start_step:]


def test_sharding_does_not_consume_numpy_global_rng():
    before = np.random.get_state()
    list(StepBatchSampler(28, 8, 13, rank=2, world_size=4))
    after = np.random.get_state()
    assert before[0] == after[0] and before[2:] == after[2:]
    np.testing.assert_array_equal(before[1], after[1])


def test_smaller_than_global_batch_is_supported_when_ranks_remain_nonempty():
    global_batches = list(StepBatchSampler(4, 8, 3))
    ranks = [list(StepBatchSampler(4, 8, 3, rank=rank, world_size=4))
             for rank in range(4)]
    assert all(len(batch) == 1 for batches in ranks for batch in batches)
    for step in range(3):
        assert [request for batches in ranks for request in batches[step]] == global_batches[step]


@pytest.mark.parametrize("dataset_size,batch_size,world_size", [(27, 8, 4), (29, 8, 2), (3, 8, 4)])
def test_incompatible_retained_tail_is_rejected_without_padding(dataset_size, batch_size, world_size):
    with pytest.raises(ValueError, match="final global batch.*divisible"):
        StepBatchSampler(dataset_size, batch_size, 10, world_size=world_size)


def test_drop_last_discards_only_the_same_global_tail_as_single_process():
    options = dict(dataset_size=27, batch_size=8, total_steps=3, drop_last=True)
    expected = list(StepBatchSampler(**options))
    actual = [list(StepBatchSampler(**options, rank=rank, world_size=4)) for rank in range(4)]
    for step in range(3):
        assert [request for batches in actual for request in batches[step]] == expected[step]
    assert len({index for batch in expected for index, _ in batch}) == 24


@pytest.mark.parametrize("kwargs,message", [
    ({"world_size": 0}, "world_size"),
    ({"world_size": -1}, "world_size"),
    ({"world_size": 2.0}, "world_size"),
    ({"world_size": True}, "world_size"),
    ({"rank": -1}, "rank"),
    ({"rank": 1}, "rank"),
    ({"rank": .5}, "rank"),
    ({"rank": True}, "rank"),
    ({"rank": 2, "world_size": 2}, "rank"),
    ({"world_size": 3}, "global batch_size"),
])
def test_invalid_rank_topologies_are_rejected(kwargs, message):
    with pytest.raises(ValueError, match=message):
        StepBatchSampler(24, 8, 3, **kwargs)


def test_numpy_integer_rank_topology_is_accepted():
    sampler = StepBatchSampler(24, 8, 3, rank=np.int64(1), world_size=np.int64(2))
    assert len(next(iter(sampler))) == 4


def _write_rgb_keyframes(root):
    """Six actual scans/camera files, enough for full and short global batches."""
    from PIL import Image

    metadata = root / "v1.0-mini"
    metadata.mkdir(parents=True)
    (root / "samples/LIDAR_TOP").mkdir(parents=True)
    (root / "samples/CAM_FRONT").mkdir(parents=True)
    identity = {"translation": [0, 0, 0], "rotation": [1, 0, 0, 0]}
    tables = {
        "sensor": [{"token": "lidar", "channel": "LIDAR_TOP", "modality": "lidar"},
                   {"token": "camera", "channel": "CAM_FRONT", "modality": "camera"}],
        "calibrated_sensor": [
            {"token": "lc", "sensor_token": "lidar", **identity},
            {"token": "cc", "sensor_token": "camera", **identity,
             "camera_intrinsic": [[2, 0, 8], [0, 2, 8], [0, 0, 1]]},
        ],
        "sample": [], "ego_pose": [], "sample_data": [],
    }
    for index in range(6):
        count = 64 + 32 * (index % 2)
        point_index = np.arange(count)
        raw = np.column_stack((point_index * .12, (point_index % 9) * .31,
                               3 + (point_index % 5) * .23,
                               point_index % 256, point_index % 32)).astype(np.float32)
        lidar_filename = f"samples/LIDAR_TOP/{index}.bin"
        image_filename = f"samples/CAM_FRONT/{index}.png"
        raw.tofile(root / lidar_filename)
        color = np.tile(np.array([40 + index * 20, 100, 200], dtype=np.uint8), (16, 16, 1))
        Image.fromarray(color).save(root / image_filename)
        timestamp = 1_000_000 + index * 50_000
        tables["sample"].append({"token": f"sample-{index}", "scene_token": "scene"})
        tables["ego_pose"].append({"token": f"pose-{index}", "timestamp": timestamp, **identity})
        shared = {"sample_token": f"sample-{index}", "ego_pose_token": f"pose-{index}",
                  "timestamp": timestamp, "is_key_frame": True}
        tables["sample_data"].extend([
            {**shared, "token": f"lidar-{index}", "calibrated_sensor_token": "lc",
             "filename": lidar_filename,
             "prev": f"lidar-{index - 1}" if index else "",
             "next": f"lidar-{index + 1}" if index < 5 else ""},
            {**shared, "token": f"camera-{index}", "calibrated_sensor_token": "cc",
             "filename": image_filename, "width": 16, "height": 16},
        ])
    for table, rows in tables.items():
        (metadata / f"{table}.json").write_text(json.dumps(rows))


def _assert_packed_batch_equal(expected, actual):
    assert expected["step"] == actual["step"]
    assert expected["batch_size"] == actual["batch_size"]
    assert expected["view_counts"] == actual["view_counts"]
    # RGB cache_hit is operational metadata and differs between first read
    # and reuse. Sample identities and every model input must remain equal.
    assert [row["sample_token"] for row in expected["meta"]] == [
        row["sample_token"] for row in actual["meta"]
    ]
    for group in ("global", "masked_global", "local"):
        assert expected[group].keys() == actual[group].keys()
        for key, value in expected[group].items():
            if isinstance(value, torch.Tensor):
                torch.testing.assert_close(value, actual[group][key], rtol=0, atol=0)
            else:
                assert value == actual[group][key]


def test_spawned_rgb_workers_preserve_shards_and_exact_resume(tmp_path):
    """Spawn safely pickles an opened RGB reader and keeps all planned inputs."""
    root = tmp_path / "dataset"
    _write_rgb_keyframes(root)
    dataset = NuScenesSSLDataset(
        root, seed=17,
        rgb={"cache_dir": str(tmp_path / "rgb-cache"),
             "metadata_cache_dir": str(tmp_path / "metadata-cache")},
        augmentation=NuScenesSSLViews(
            global_view_num=2, local_view_num=2, max_size=64, min_points=4,
            global_view_scale=(.7, .9), local_view_scale=(.2, .4),
            mask_schedule=MaskSchedule(total_steps=5), mask_jitter=.05,
            rgb_drop_probability=.2, rgb_point_drop_probability=.5,
        ),
    )
    assert dataset.feature_dim == 7
    # Exercise __getstate__ with a live SQLite connection and populated image
    # caches, rather than only testing the trivial not-yet-opened reader case.
    dataset[(0, 0)]
    assert dataset.reader._rgb_projector._connection is not None

    def batches(rank, *, workers, start_step=0):
        options = {"multiprocessing_context": "spawn"} if workers else {}
        return list(DataLoader(
            dataset,
            batch_sampler=StepBatchSampler(6, 4, 5, seed=13, start_step=start_step,
                                           rank=rank, world_size=2),
            collate_fn=collate_ssl_views, worker_init_fn=seed_worker,
            num_workers=workers, generator=torch.Generator().manual_seed(7),
            **options,
        ))

    references = [batches(rank, workers=0) for rank in range(2)]
    for step in range(5):
        left, right = ({row["sample_token"] for row in references[rank][step]["meta"]}
                       for rank in range(2))
        assert not left & right
    # Odd steps retain the two-scan global tail, one scan on each rank.
    assert [batch["batch_size"] for batch in references[0]] == [2, 1, 2, 1, 2]
    for rank in range(2):
        spawned = batches(rank, workers=1)
        resumed = batches(rank, workers=1, start_step=2)
        for expected, actual in zip(references[rank], spawned):
            _assert_packed_batch_equal(expected, actual)
        for expected, actual in zip(references[rank][2:], resumed):
            _assert_packed_batch_equal(expected, actual)
