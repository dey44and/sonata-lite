"""Outdoor SSL readers and deterministic, partially sampled dataset mixtures.

The subset-cap mechanism follows Utonia's shuffled union: retain each source's
chosen number of examples, then shuffle the complete union before DDP sharding.
The 35k AV2 cap is an experiment setting, not an upstream published AV2 recipe.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Mapping, Sequence
from copy import deepcopy
import hashlib
import json
from numbers import Integral
import random
import re

import numpy as np
from torch.utils.data import Dataset

from augmentation import NuScenesSSLViews
from datasets._json import iter_json_records
from .data import StepBatchSampler


def _integer(value, name, *, minimum=0):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _augmentation_contract(augmentation):
    """The packed-input properties that must agree across mixed sources."""
    generator = augmentation.generator
    grid_sizes = {
        float(transform.sampler.grid_size)
        for transform in generator.view_transform.transforms
        if hasattr(transform, "sampler") and hasattr(transform.sampler, "grid_size")
    }
    if not grid_sizes and augmentation.presampler is not None:
        grid_sizes.add(float(augmentation.presampler.grid_size))
    if len(grid_sizes) != 1:
        raise ValueError("Outdoor SSL views require one unambiguous final grid size")
    return {"grid_size": grid_sizes.pop(),
            "global_view_num": int(generator.global_view_num),
            "local_view_num": int(generator.local_view_num),
            "max_size": int(generator.max_size),
            "global_view_scale": list(generator.global_view_scale),
            "local_view_scale": list(generator.local_view_scale)}


class OutdoorSSLDataset(Dataset):
    """Generate common SSL views from one native outdoor dataset reader.

    ``reader`` is either a raw reader object or a configuration for AV2Reader
    or NuScenesTemporalReader. AV2 selects its split in the reader; nuScenes
    selects official keyframe scenes here, after indexing the native metadata.
    ``get_sample(..., seed_index=...)`` lets a mixture namespace augmentation
    randomness by its stable full-universe index rather than child-local index.
    """

    def __init__(self, reader, *, augmentation=None, split=None, seed=42,
                 scene_names: Sequence[str] | None = None, max_samples=None):
        self.seed = _integer(seed, "seed")
        self.reader_config = deepcopy(dict(reader)) if isinstance(reader, Mapping) else None
        reader_type = self.reader_config.get("type") if self.reader_config is not None else type(reader).__name__
        if self.reader_config is None:
            # Reader subclasses inherit their native data/frame contract.
            reader_type = next((base.__name__ for base in type(reader).__mro__
                                if base.__name__ in ("AV2Reader", "NuScenesTemporalReader")), reader_type)
        if self.reader_config is not None:
            options = dict(self.reader_config)
            kind = options.pop("type", None)
            if kind == "AV2Reader":
                from datasets.av2 import AV2Reader
                configured_split = options.get("split", split or "train")
                if split is not None and configured_split != split:
                    raise ValueError("AV2 reader and dataset splits differ")
                self.split = configured_split
                options["split"] = configured_split
                reader = AV2Reader(**options)
            elif kind == "NuScenesTemporalReader":
                from datasets.nuscenes_temporal import NuScenesTemporalReader
                self.split = split or (None if scene_names is not None else "train")
                reader = NuScenesTemporalReader(**options)
            else:
                raise ValueError("OutdoorSSLDataset reader.type must be AV2Reader or NuScenesTemporalReader")
        else:
            actual_split = getattr(reader, "split", None)
            if split is not None and actual_split is not None and split != actual_split:
                raise ValueError("Outdoor reader and dataset splits differ")
            self.split = split if split is not None else actual_split or "train"
        self.reader = reader
        frame = "ego" if reader_type == "AV2Reader" else getattr(reader, "coordinate_frame", None)
        self.coordinate_frame = None if frame is None else str(frame).lower()
        if self.coordinate_frame == "lidar_top":
            self.coordinate_frame = "lidar"
        if not hasattr(reader, "read") or not hasattr(reader, "sample_tokens"):
            raise TypeError("Outdoor SSL reader requires read(), sample_tokens and feature_dim")
        if augmentation is None:
            augmentation = NuScenesSSLViews()
        elif isinstance(augmentation, Mapping):
            if "type" in augmentation:
                from builder import build_transform
                augmentation = build_transform(augmentation)
            else:
                augmentation = NuScenesSSLViews(**augmentation)
        self.augmentation = augmentation
        self.view_contract = _augmentation_contract(augmentation)

        tokens = tuple(reader.sample_tokens)
        if reader_type == "NuScenesTemporalReader":
            tokens = self._nuscenes_tokens(tokens, scene_names)
        elif scene_names is not None:
            raise ValueError("scene_names selection is supported only for nuScenes")
        if max_samples is not None:
            tokens = tokens[:_integer(max_samples, "max_samples", minimum=1)]
        if not tokens:
            raise ValueError("No outdoor SSL anchors remain after split/sample selection")
        if len(set(tokens)) != len(tokens):
            raise ValueError("Outdoor reader sample identities must be unique")
        self.sample_tokens = tokens

    def _nuscenes_tokens(self, tokens, scene_names):
        if scene_names is not None and self.split is not None:
            raise ValueError("Select either scene_names or an official nuScenes split")
        if self.split is not None:
            expected = {"mini_train": "v1.0-mini", "mini_val": "v1.0-mini",
                        "train": "v1.0-trainval", "val": "v1.0-trainval", "test": "v1.0-test"}
            if self.split not in expected or self.reader.version != expected[self.split]:
                raise ValueError("nuScenes split and metadata version are inconsistent")
            from nuscenes.utils.splits import create_splits_scenes
            scene_names = create_splits_scenes(verbose=False)[self.split]
        if scene_names is None:
            return tokens
        requested = set(scene_names)
        scenes = list(iter_json_records(self.reader.dataroot / self.reader.version / "scene.json"))
        available = {scene["name"] for scene in scenes}
        if requested - available:
            raise ValueError(f"Requested nuScenes scenes are absent: {sorted(requested - available)}")
        selected = {scene["token"] for scene in scenes if scene["name"] in requested}
        return tuple(token for token in tokens if self.reader._keyframes[token].scene_token in selected)

    @property
    def feature_dim(self):
        return self.reader.feature_dim

    def __len__(self):
        return len(self.sample_tokens)

    def get_sample(self, index, step=0, *, seed_index=None):
        index, step = _integer(index, "sample index"), _integer(step, "step")
        if index >= len(self):
            raise IndexError(index)
        namespace_index = index if seed_index is None else _integer(seed_index, "seed_index")
        item = self.reader.read(self.sample_tokens[index])
        numpy_state, python_state = np.random.get_state(), random.getstate()
        seeds = np.random.SeedSequence([self.seed, step, namespace_index]).generate_state(3)
        try:
            np.random.seed(int(seeds[0]))
            random.seed((int(seeds[1]) << 32) | int(seeds[2]))
            schedule = self.augmentation.mask_generator.mask_schedule
            views = self.augmentation(item, step=step if schedule is not None else None)
        finally:
            np.random.set_state(numpy_state)
            random.setstate(python_state)
        views["training_step"] = step
        views.setdefault("meta", {})["split"] = self.split
        return views

    def __getitem__(self, request):
        index, step = request if isinstance(request, tuple) else (request, 0)
        return self.get_sample(index, step)


class AV2SSLDataset(OutdoorSSLDataset):
    """Convenience AV2 dataset; the generic OutdoorSSLDataset is also usable."""

    def __init__(self, dataroot, *, split="train", augmentation=None, seed=42,
                 rgb=None, sweeps=1, max_sweep_age_s=0.3, log_ids=None, max_samples=None):
        reader = {"type": "AV2Reader", "dataroot": dataroot, "split": split,
                  "rgb": rgb, "sweeps": sweeps, "max_sweep_age_s": max_sweep_age_s}
        if log_ids is not None:
            reader["log_ids"] = log_ids
        super().__init__(reader, augmentation=augmentation, split=split,
                         seed=seed, max_samples=max_samples)


class MixtureStepBatchSampler(StepBatchSampler):
    """Select source subsets per epoch, shuffle the union, then shard batches.

    Sample indices address the full source universe, not an epoch-local subset.
    Ranks reconstruct the same subset/shuffle directly from seed and epoch;
    neither worker timing nor resume requires serializing a sampler iterator.
    """

    VERSION = 1

    def __init__(self, source_sizes, source_limits, batch_size, total_steps, *,
                 source_names=None, seed=42, start_step=0, drop_last=False,
                 rank=0, world_size=1):
        self.source_sizes = tuple(_integer(size, "source size", minimum=1) for size in source_sizes)
        if not self.source_sizes or len(source_limits) != len(self.source_sizes):
            raise ValueError("One source limit is required for every nonempty source")
        self.source_limits = tuple(size if limit is None else _integer(limit, "source limit", minimum=1)
                                   for size, limit in zip(self.source_sizes, source_limits))
        if any(limit > size for size, limit in zip(self.source_sizes, self.source_limits)):
            raise ValueError("A source subset cap exceeds its available anchors")
        self.source_names = tuple(source_names or [str(index) for index in range(len(self.source_sizes))])
        if len(self.source_names) != len(self.source_sizes) or len(set(self.source_names)) != len(self.source_names):
            raise ValueError("Mixture source names must be distinct and match source sizes")
        self.effective_epoch_size = sum(self.source_limits)
        self.universe_size = sum(self.source_sizes)
        self.source_offsets = np.cumsum([0, *self.source_sizes[:-1]], dtype=np.int64)
        seed = _integer(seed, "seed")
        super().__init__(self.effective_epoch_size, batch_size, total_steps,
                         seed=seed, start_step=start_step, drop_last=drop_last,
                         rank=rank, world_size=world_size)
        policy = {"type": type(self).__name__, "version": self.VERSION,
                  "source_names": list(self.source_names), "source_sizes": list(self.source_sizes),
                  "source_limits": list(self.source_limits), "seed": self.seed,
                  "global_batch_size": self.batch_size, "drop_last": self.drop_last,
                  "effective_epoch_size": self.effective_epoch_size}
        self.policy_fingerprint = hashlib.sha256(json.dumps(
            policy, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        self.progress_config = dict(policy, policy_fingerprint=self.policy_fingerprint)

    def epoch_indices(self, epoch):
        epoch = _integer(epoch, "epoch")
        parts = []
        for source_index, (size, limit, offset) in enumerate(zip(
                self.source_sizes, self.source_limits, self.source_offsets)):
            if limit == size:
                selected = np.arange(size, dtype=np.int64)
            else:
                rng = np.random.default_rng(np.random.SeedSequence(
                    [self.seed, epoch, 0x53554253, source_index]))
                selected = rng.choice(size, size=limit, replace=False)
            parts.append(selected + offset)
        union = np.concatenate(parts)
        order = np.random.default_rng(np.random.SeedSequence([self.seed, epoch])).permutation(len(union))
        return union[order]

    def __iter__(self):
        cached_epoch, order = None, None
        for step in range(self.start_step, self.total_steps):
            epoch, batch_index = divmod(step, self.batches_per_epoch)
            if epoch != cached_epoch:
                order = self.epoch_indices(epoch)
                cached_epoch = epoch
            start = batch_index * self.batch_size
            batch = order[start:start + self.batch_size]
            local_count = len(batch) // self.world_size
            local_start = self.rank * local_count
            yield [(int(index), step) for index in batch[local_start:local_start + local_count]]


class MixedSSLDataset(Dataset):
    """Full-universe composite dataset with optional per-source epoch caps."""

    def __init__(self, sources, *, seed=42, train_only=True):
        self.seed = _integer(seed, "seed")
        if not isinstance(train_only, bool):
            raise ValueError("train_only must be a boolean")
        if not sources:
            raise ValueError("A mixture needs at least one source")
        self.names, self.datasets, self.source_limits = [], [], []
        for source in sources:
            if not isinstance(source, Mapping):
                raise TypeError("Each source must name a dataset and its optional epoch cap")
            name = source.get("name")
            if not isinstance(name, str) or re.fullmatch(r"[A-Za-z0-9_-]+", name) is None:
                raise ValueError("Source names must be nonempty alphanumeric/underscore/hyphen identifiers")
            if name in self.names:
                raise ValueError("Mixture source names must be unique")
            dataset = source["dataset"]
            if isinstance(dataset, Mapping):
                from builder import build_dataset
                dataset = build_dataset(dataset)
            if not hasattr(dataset, "get_sample") or not hasattr(dataset, "sample_tokens"):
                raise TypeError("Mixed sources must implement OutdoorSSLDataset's get_sample/sample_tokens interface")
            if train_only and getattr(dataset, "split", None) not in ("train", "mini_train"):
                raise ValueError(f"Source {name} is not an explicitly selected training split")
            if not len(dataset):
                raise ValueError(f"Source {name} is empty")
            limit = source.get("samples_per_epoch")
            if limit is not None:
                limit = _integer(limit, "samples_per_epoch", minimum=1)
                if limit > len(dataset):
                    raise ValueError(f"Source {name} cap exceeds available anchors")
            self.names.append(name)
            self.datasets.append(dataset)
            self.source_limits.append(limit)
        self.names = tuple(self.names)
        self.datasets = tuple(self.datasets)
        self.source_limits = tuple(self.source_limits)
        self.source_sizes = tuple(len(dataset) for dataset in self.datasets)
        dimensions = {dataset.feature_dim for dataset in self.datasets}
        if len(dimensions) != 1:
            raise ValueError("Mixed sources must have the same feature channels")
        self.feature_dim = dimensions.pop()
        frames = [getattr(dataset, "coordinate_frame", None) for dataset in self.datasets]
        known_frames = {frame for frame in frames if frame is not None}
        if len(known_frames) > 1 or (known_frames and any(frame is None for frame in frames)):
            raise ValueError("Mixed sources must share a known coordinate frame; convert both to reference ego coordinates")
        self.coordinate_frame = next(iter(known_frames)) if known_frames else None
        contracts = [dataset.view_contract for dataset in self.datasets]
        if any(contract != contracts[0] for contract in contracts[1:]):
            raise ValueError("Mixed sources must share voxel size, view counts, crop scales and point cap")
        self.view_contract = deepcopy(contracts[0])
        self.split = "train" if train_only else "mixed"
        self.offsets = tuple(np.cumsum([0, *self.source_sizes], dtype=np.int64).tolist())
        self.sample_tokens = tuple(f"{name}:{token}"
                                   for name, dataset in zip(self.names, self.datasets)
                                   for token in dataset.sample_tokens)
        if len(set(self.sample_tokens)) != len(self.sample_tokens):
            raise ValueError("Full-universe sample identities must be unique")
        self.effective_epoch_size = sum(size if cap is None else cap
                                        for size, cap in zip(self.source_sizes, self.source_limits))

    def __len__(self):
        return self.offsets[-1]

    def __getitem__(self, request):
        index, step = request if isinstance(request, tuple) else (request, 0)
        index, step = _integer(index, "sample index"), _integer(step, "step")
        if index >= len(self):
            raise IndexError(index)
        source = bisect_right(self.offsets, index) - 1
        sample = self.datasets[source].get_sample(index - self.offsets[source], step,
                                                   seed_index=index)
        sample.setdefault("meta", {}).update(dataset=self.names[source],
                                              global_sample_index=index,
                                              mixture_sample_token=self.sample_tokens[index])
        return sample

    def make_batch_sampler(self, batch_size, total_steps, *, seed=None, start_step=0,
                           drop_last=False, rank=0, world_size=1):
        return MixtureStepBatchSampler(
            self.source_sizes, self.source_limits, batch_size, total_steps,
            source_names=self.names, seed=self.seed if seed is None else seed,
            start_step=start_step, drop_last=drop_last, rank=rank, world_size=world_size)
