# Distributed SSL training

The SSL trainer supports one process per GPU through PyTorch
DistributedDataParallel (DDP), while ordinary single-GPU `train.py` remains
supported. The prepared launchers target **one node and one to four devices**.
No training job is submitted by creating these files.

## Model and synchronization

Every rank owns a complete student encoder/head, frozen teacher encoder/head,
optimizer and AMP scaler. GPU memory is independent on each device. The
architecture uses LayerNorm, so this implementation does not add SyncBatchNorm.
The point-cloud dictionaries and view offsets are packed independently on each
rank after scans are partitioned; they are not sliced as dense tensor batches.

```mermaid
flowchart TD
    B["Deterministic global batch: 16 scans"] --> S["Disjoint slices: 4 scans per GPU"]
    S --> R0["Rank 0: local views, student and teacher"]
    S --> R1["Rank 1: local views, student and teacher"]
    S --> R2["Rank 2: local views, student and teacher"]
    S --> R3["Rank 3: local views, student and teacher"]
    R0 --> K["Global Sinkhorn: count and prototype-mass reductions"]
    R1 --> K
    R2 --> K
    R3 --> K
    K --> G["DDP: average student gradients"]
    G --> A["All ranks: coordinated AMP decision, optimizer, scheduler and teacher EMA"]
    A --> W["Rank 0: W&B, JSONL and checkpoint; checkpoint includes every rank's RNG"]
```

The teacher starts from the same state on all ranks and follows the same EMA
updates. Sinkhorn assignment balancing uses the existing global reductions:
prototype masses and row counts are combined, while teacher point logits and
raw scans remain on their owning ranks. Teacher–student spatial matching is
local to each scan and its views; it never matches different scenes on other
GPUs.

The matched distillation loss already scales rank contributions by global
valid-view counts. DDP's gradient averaging therefore yields the intended
valid-view mean even when crops have unequal matched-point/view counts.
Ranks with no local matches must participate through a differentiable zero
when another rank has supervision. Successful update/AMP-skip decisions,
scaler state, optimizer/scheduler counters and teacher EMA stay synchronized.
Allocation-stop requests are propagated to all ranks at batch boundaries.
DataLoader workers use `spawn` in distributed runs so they do not inherit an
active CUDA/NCCL process. The RGB reader's serialized state reopens its SQLite
connection in the owning worker. The single-process loader behavior is retained.

Only rank zero writes JSONL, stdout training metrics, epoch checkpoints and
W&B. One distributed experiment produces **one W&B run**. All ranks participate
in collective checkpoint operations so rank-specific RNG state can be saved.

## Global batch and schedules

`config.batch_size` always means **global batch**, including on one GPU:

| Devices | Scans/device | Global batch | Batches/epoch | Batches for 80 epochs |
| --- | ---: | ---: | ---: | ---: |
| 1 | 16 | 16 | 1,758 | 140,640 |
| 2 | 8 | 16 | 1,758 | 140,640 |
| 4 | 4 | 16 | 1,758 | 140,640 |

These counts use the 28,130-scan nuScenes training split and global
`drop_last=True`. Each epoch has one deterministic permutation; the sampler
forms a global batch and assigns disjoint slices to ranks. Global batch size
must be divisible by the number of ranks. A three-GPU run therefore needs a
separately chosen batch divisible by three. Partial final batches also need
equal nonempty rank-local portions; use `drop_last=True` for the supplied
recipe. No scans are padded/duplicated to make the ranks fit.

Augmentation seeds depend on `(seed, global_step, sample_index)`, so worker
scheduling and prefetching cannot advance masking or change which augmented
sample a planned step receives. Matching still uses the unchanged original
coordinates. Each rank gets eight loader workers by default, with prefetch 1.
Four ranks consequently use 32 loader workers in total. RGB caches remain
shared and the fixed-dataset metadata policy is unchanged.
The completed original RGB job recorded approximately 68.3 GiB peak host RSS
for one training process with eight workers. The new launchers conservatively
request 384 GB for four ranks, or 192 GB in the two-rank examples. Distributed
host-memory use with spawned workers has not yet been measured; it need not
scale linearly with the smaller local scan batch.

The prepared config
`configs/nuscenes_ssl_litept_s_rgb_distributed_b16.json` preserves the original
high-LR RGB recipe: peak LR `0.0006666666666666666`, 80 epochs / 140,640 consumed
batches, seven XYZ+intensity+RGB inputs, 0.1 m voxels and the same augmentations,
heads, three losses, OneCycleLR, masking/temperature/weight-decay schedules and
teacher EMA. Device count does **not** automatically change LR or total steps.
OneCycleLR advances only on a successful optimizer update; the data curricula
continue to use consumed-batch steps.

A larger global batch is a separate optimization experiment. For example,
4 × 16 = 64 scans gives 439 batches/epoch and 35,120 batches for 80 epochs.
Changing global batch requires deliberately revisiting every total-step-based
schedule and LR, rather than only adding GPUs. Global Sinkhorn then also sees
a different assignment pool.

## Launch on full H200 GPUs

Default: four full H200s, 48 CPUs, 384 GB host RAM, seven-day allocation:

```bash
cd /home/andreii/work/sonata-lite
sbatch slurm/train_distributed_h200.sbatch
```

The launcher starts one Slurm task, then `torchrun` starts four GPU processes.
`LOCAL_RANK` selects each process's device within Slurm's visible allocation.
The backend is NCCL. The fresh output directory is:

```text
/projects/nedevschi/andreii/sonata-lite/runs/rgb-ddp-h200-<JOBID>/
```

For two full GPUs, adjust the allocation and process count together:

```bash
sbatch --gres=gpu:nvidia_h200:2 --cpus-per-task=24 --mem=192G \
  --export=ALL,SONATA_NUM_GPUS=2 slurm/train_distributed_h200.sbatch
```

A different JSON may be supplied as `train PATH_TO_CONFIG`. Its global batch
must divide by the rank count. The launcher creates a fresh job-specific output
and W&B name; it refuses an existing output or a configured fresh W&B run ID.

Ordinary single GPU remains:

```bash
.venv/bin/python train.py --config PATH_TO_CONFIG
```

For an already allocated GPU set, the equivalent lower-level command is:

```bash
.venv/bin/python -m torch.distributed.run --standalone --nnodes=1 \
  --nproc-per-node=4 train.py --config PATH_TO_CONFIG --distributed-backend nccl
```

## Several MIG71 devices

The current environment is PyTorch `2.4.1+cu121`, CUDA runtime `12.1`, bundled
NCCL `2.20.5`. NVIDIA currently documents experimental MIG support beginning
with NCCL 2.31 and additional driver requirements. This implementation uses
**Gloo with CUDA-to-pinned-host staging** for MIG. PyTorch 2.4.1 implements the
required CUDA all-reduce/broadcast/all-gather through host buffers. This avoids
assuming GPU peer access between MIG devices, at the cost of more host traffic.
See [NVIDIA's MIG requirements](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/latest/deployment-considerations.html)
and [the installed-version Gloo implementation](https://github.com/pytorch/pytorch/blob/v2.4.1/torch/csrc/distributed/c10d/ProcessGroupGloo.cpp).

The MIG launcher uses **one Slurm task per device**, each bound to one MIG.
Each process sees its own device as `cuda:0`; its global rank comes from Slurm.
This avoids passing several MIG UUIDs to each CUDA 12.1 process. Slurm controls
`CUDA_VISIBLE_DEVICES`; the launcher does not overwrite that binding.

```bash
# Four MIG71 devices, four tasks, 12 CPUs/task and 384 GB total host RAM:
sbatch slurm/train_distributed_mig71.sbatch

# Two MIG71 devices:
sbatch --ntasks=2 --gres=gpu:nvidia_h200_3g.71gb:2 \
  --mem=192G slurm/train_distributed_mig71.sbatch
```

The output is `runs/rgb-ddp-mig71-<JOBID>/` under the project storage root.
The launcher checks that every task has exactly one MIG71. Runtime setup
exercises an actual CUDA collective before model construction. Gloo/MIG
end-to-end performance and this site's task binding still need validation on
an allocated multi-MIG job; CPU tests do not establish GPU execution or a
speedup. No environment libraries were upgraded for this implementation.

Use a homogeneous full-H200 or MIG allocation for these launchers. Although
DDP does not require equal GPU memory, mixed full/MIG topology and multi-node
Slurm launch preparation are outside the prepared jobs. The runtime can accept
standard multi-node torchrun environment variables, but those deployments need
their own allocation and network checks.

## Stop and resume

Both launchers use `B:USR1@300`: five minutes before the allocation limit the
batch shell creates a job-local stop file shared by the ranks. They complete
one consistent batch boundary and save the complete state. The shell waits for
checkpoint completion and preserves the training exit code. Automatic requeue
is not enabled.

Resume with the same launcher and checkpoint, retaining its original output,
W&B run and training recipe:

```bash
sbatch slurm/train_distributed_h200.sbatch resume /PATH/TO/last.pt
```

The format-4 distributed checkpoint records the saved rank count and each
rank's RNG; older single-process checkpoints remain readable.
A same-topology continuation restores the optimizer, scaler, OneCycleLR,
student, teacher, data position and per-rank RNG. CUDA operations are not
promised to be bitwise deterministic.

Changing device count on resume requires explicit opt-in:

```bash
# The allocation above still determines the requested device count.
sbatch slurm/train_distributed_h200.sbatch resume /PATH/TO/last.pt \
  --allow-world-size-change
```

This also applies to moving an older single-GPU checkpoint to DDP. The global
batch, dataset order and all schedule horizons must still match. Additional
ranks need deterministic fresh RNG streams; matching the previous run's exact
stochastic execution across a different topology is not possible. The flag
permits topology migration; it does not permit silently changing global batch
or resetting learning-rate/teacher schedules.

## Validation and scope

For a bounded, allocated functional check, run 20 batches with all configured
training components and online W&B enabled. These commands create separate
job-specific outputs and save the complete state after those batches; they
retain the original 140,640-batch schedules and can subsequently be resumed.

```bash
sbatch --time=00:30:00 --export=ALL,SONATA_STOP_AFTER=20 \
  slurm/train_distributed_h200.sbatch

sbatch --time=00:30:00 --export=ALL,SONATA_STOP_AFTER=20 \
  slurm/train_distributed_mig71.sbatch
```

`SONATA_STOP_AFTER` must be a positive integer. It passes `--stop-after` to
`train.py` and does not change `total_steps`, LR or curricula. These are
functional validation runs, not timing benchmarks. No command above has been
submitted during preparation. Inspect the Slurm output and saved checkpoint's
optimizer/scheduler counters and distributed state before a production run.

The [validation record](reports/distributed-training-validation.json) records
**207 passing tests** across the main suite, bounded-launcher additions and
the original optimizer/registry regression checks;
one CUDA-only memory check was skipped. The
[main-suite JUnit report](reports/distributed-training-tests.xml) records 187
passes and that skip; three later launcher tests and 17 optimizer/registry
checks passed separately.

The CPU/Gloo tests exercise sampler sharding and resume, distributed update
agreement, global losses/empty supervision, checkpoint state and rank-zero
outputs. Runtime tests also cover rank/device validation, group cleanup and
transport preflight. Existing single-process tests are retained. The final
validation report records the commands and results from implementation.

No production training or timing benchmark was submitted. A short allocated
full-H200 or MIG correctness run should verify the site's GPU binding and
transport before a seven-day production allocation. Throughput cannot be
predicted from CPU checks; measure scans/second and epoch time at fixed global
batch before choosing a larger batch experiment.

The experimental linear/decoder probes, full fine-tuning and kNN scripts have
separate execution paths and are not converted to distributed training by
this SSL change. In particular, global Lovasz aggregation in supervised
training requires its own protocol and implementation.

PyTorch references: [DDP](https://docs.pytorch.org/docs/2.4/generated/torch.nn.parallel.DistributedDataParallel.html),
[distributed initialization and backends](https://docs.pytorch.org/docs/2.4/distributed.html),
[torchrun](https://github.com/pytorch/pytorch/blob/v2.4.1/torch/distributed/run.py).
