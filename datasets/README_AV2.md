# Mixed nuScenes / AV2 inputs and temporal sweeps

The input pipeline now supports AV2 Sensor and nuScenes through a shared SSL
dataset adapter. Both produce `[XYZ_ego, intensity/255, RGB/255]`, with metric
coordinates, raw-to-view row alignment and black RGB for unseen points.
Only official training splits enter the supplied mixed configurations.

## Available readers and mixture

- `AV2Reader` reads native Feather sweeps, including recorded `offset_ns`, and
  optionally colors them using nearby camera exposures. `sweeps` includes the
  current scan; previous scans must be in the same log and within the age limit.
- `NuScenesTemporalReader` wraps the existing reader with optional reference-ego
  conversion and previous-sweep alignment. The legacy `NuScenesKeyframeReader`
  and older single-dataset configurations retain their original behavior.
- `OutdoorSSLDataset` generates the existing SSL views from either reader.
- `MixedSSLDataset` retains full, namespaced frame identities and supplies a
  deterministic subset sampler to the trainer.

The supplied mixture includes all 28,130 nuScenes training anchors and a fresh
35,000-frame subset of the 110,071 AV2 training anchors per mixture epoch.
Selection is without replacement within an epoch. The union is shuffled before
DDP sharding; no fixed source-to-GPU assignment or duplicate padding is used.
Checkpoint data progress includes the effective epoch plan and its fingerprint,
so changing the cap cannot silently alter a resumed run.

Install the optional Feather dependency with:

```bash
.venv/bin/python -m pip install -r requirements-av2.txt
```

PyArrow 25.0.1 was added to the cluster environment for this implementation;
the existing PyTorch/CUDA packages were not upgraded.

## RGB and temporal alignment

AV2 supplies deskewed reference-ego XYZ and recorded acquisition offsets. Point
times are `sweep_timestamp_ns + offset_ns`. Those times select camera exposures;
world positions come from the sweep-reference ego pose. This avoids applying
ego compensation twice. The official images are already undistorted, so the
pinhole intrinsics are used without applying radial distortion again.
[Official AV2 sensor format](https://argoverse.github.io/user-guide/datasets/sensor.html).
Native offsets are signed: some returns precede the reference timestamp slightly.
They are retained unchanged; validation checks that the resulting acquisition
timestamps are nonnegative and fit int64 rather than requiring positive offsets.
[Official SDK offset handling](https://github.com/argoverse/av2-api/blob/b7321d1f71f6ce0ecdd151f4f2b648338c191edd/src/av2/structures/sweep.py#L45-L77).

The AV2 projector adapts the existing visualization tool's geometry and uses
the shared timestamp-aware projection kernel: actual exposure poses, frontal
overlap selection, sparse occlusion checks and bilinear sampling. Its default
time threshold is 25 ms; nuScenes retains its own configured threshold. RGB
caches are separate by dataset/source identity and projection options.

AV2 RGB defaults to the **seven ring cameras**. Both mixed training configurations
also list them explicitly in `reader.rgb.cameras`: `ring_front_center`,
`ring_front_left`, `ring_front_right`, `ring_rear_left`, `ring_rear_right`,
`ring_side_left` and `ring_side_right`. Stereo cameras are excluded. The selected
camera list belongs to the cache identity, so results produced with nine cameras
cannot be reused as ring-only RGB. A custom nonempty camera list can be configured
explicitly when another experiment needs it.

Each source sweep is colored in its native reference frame **before** its XYZ
is rigidly aligned to the anchor ego frame. Aggregation retains point intensity,
color, acquisition time and integer `frame_id`; zero denotes the current scan.
`origin_coord` is copied from the aligned, unaugmented XYZ for SSL matching.
Support frames stay inside the anchor's training log/scene. Ego poses align
static geometry; moving objects can leave trails.

## Preparing the AV2 RGB cache

The cache preparation command reads the AV2 source from either mixed configuration
without constructing a model, generating SSL augmentations or starting W&B.
It prepares each native scan once (`sweeps=1`); the same entries can subsequently
be reused by multi-sweep readers. Cache **all 110,071 training scans**, because
the 35,000-scan training subset changes each epoch. Validation and test scans are
excluded from this preparation command.

The configured cache root is
`/projects/nedevschi/andreii/sonata-lite/rgb_cache/av2_ring_v2`.
Each scan stores float32 RGB from bilinear image sampling, a projection-validity
mask and a provenance signature. Unprojectable points are black. RGB is stored
in raw `[0,255]` units and divided by 255 when constructing model features;
RGB dropout is applied later during view generation and is never baked into the
cache. Existing nine-camera entries under `av2_v1` are kept separately.

Inspect the full preparation scope without writing color caches:

```bash
.venv/bin/python scripts/prepare_av2_rgb.py \
  --config configs/nuscenes_av2_ssl_rgb_b64.json --dry-run \
  --report /projects/nedevschi/andreii/sonata-lite/reports/sampling_coverage/raw/av2-rgb-cache/plan.json
```

Submit the CPU-only preparation job manually:

```bash
sbatch slurm/prepare_av2_rgb.sbatch
```

The launcher requests 16 CPUs, 128 GB host RAM and two days, with **no GPU**.
It writes logs under `/projects/nedevschi/andreii/sonata-lite/logs` and a JSON
summary plus per-scan JSONL progress under
`/projects/nedevschi/andreii/sonata-lite/reports/sampling_coverage/raw/av2-rgb-cache/job-<jobid>.*`.
Two days is the requested allocation limit, not a measured runtime estimate.
The initial cache entries suggest roughly 100 GB for all scans; this remains a
rough compression estimate. Reserve approximately 200 GB rather than writing
these data under `/home`.

If preparation is interrupted, rerun the same command. Completed scan caches are
validated and reused; incomplete or stale entries are regenerated using atomic
writes. A file's existence alone does not count as a valid cache hit. The final
summary must report successful completion of the full selected scope before
claiming the entire training cache is ready. `--max-samples` and `--sample-token`
provide bounded input checks and do not prepare the full training split.
Check `full_configured_source_complete`, in addition to the selected-scope
`complete` flag, when preparing the whole configured training source.

Ring-only projection and cache preparation passed **239 focused tests**, including
stereo exclusion, cache separation, corruption recovery, interrupted preparation
and spawned workers. Three real training scans from different logs had
99.27–99.39% RGB coverage and identical validated-cache rereads. The two-worker
preparation check reused all three entries. Both mixed input reports were also
regenerated with the ring-only configuration and retained exact spawned-worker
parity. These bounded checks do not constitute a complete training cache; see
[ring-cache validation](../reports/sampling_coverage/av2-ring-cache-validation.json) for the scope.
The first bulk attempt exposed the earlier nonnegative-offset assumption. The
signed-offset fix also passed a real check on that scan: all 98,669 points,
including 487 negative offsets, were retained and correctly cached.

## Measured RGB coverage versus ego distance

The single-sweep configuration was compared using three randomly selected
frames from **each of the 700 training scenes per dataset**: 2,100 nuScenes
frames and 2,100 AV2 frames, seed 42. The estimates account for scene length so
every training frame has equal expected weight. Validation and test scenes
were excluded. All 4,200 reads used validated RGB caches; job 2479 completed
without errors in approximately 90 seconds.

Coverage is the fraction with `color_valid=True`, including genuinely black
image pixels. It is measured before intentional RGB dropout, masking and crop
selection. Distance bands use horizontal XY range from the reference ego origin.
The shared stage uses the configured initial 0.1 m sampler; the 16,384-point crop
cap is applied later and is not included in this measurement.

| Input | nuScenes mean points/scan | nuScenes point-weighted RGB | AV2 mean points/scan | AV2 point-weighted RGB |
| --- | ---: | ---: | ---: | ---: |
| Raw scan | 34,720 | 54.89% | 96,908 | 99.17% |
| Shared 0.1 m voxelized scan | 16,252 | 87.41% | 66,485 | 99.17% |

For nuScenes, **99.56% of missing RGB in the shared voxelized input lies within
10 m**. Beyond 10 m its per-band coverage is 99.85–99.98%, while AV2 is also
approximately 99% or higher. Thus the overall coverage difference is concentrated
near the ego vehicle. Raw nuScenes points within 5 m account for 45.99% of its
point population, compared with 3.75% for AV2.

The separate complete AV2 cache census confirms 99.1769% mean per-frame coverage
(99.1665% point-weighted) over all 110,071 training scans. Frame-average coverage
and pooled point coverage are different statistics; both are retained in the
reports. Projection availability measures accepted RGB assignments and does not
measure their photometric or geometric alignment accuracy.

See the [comparison tables](../reports/sampling_coverage/nuscenes-av2-rgb-coverage.md),
[per-band CSV](../reports/sampling_coverage/nuscenes-av2-rgb-coverage.csv),
[complete sampled report](../reports/sampling_coverage/nuscenes-av2-rgb-coverage.json), and
[AV2 census](../reports/sampling_coverage/av2-rgb-census.json).

Reproduce the CPU comparison with:

```bash
sbatch slurm/compare_outdoor_rgb_coverage.sbatch
```

The underlying command is `scripts/inspect_rgb_coverage.py --config CONFIG
--frames-per-scene 3 --workers 16 --seed 42 --report REPORT.json`.
`--max-scenes` supports bounded checks. Such checks are explicitly smaller
cohorts and should not be presented as the full 700-scene comparison.

## Point budget and local-frame selection

Both sources use a **0.1 m grid** and **16,384-point cap per global crop**.
Masked globals inherit that budget and can lose rows during collision sampling.
The local fraction is 0.1–0.4, giving at most **6,553 points per local crop**.
The cap is applied to crops after shared voxel sampling, rather than truncating
the raw scan before camera projection. The mixture rejects inconsistent grid,
view-count, crop-scale or cap settings across sources.

Do not increase the cap at the same time as assuming batch 64 fits. More input
points increase activation/head memory. A 32,768 cap is a separate capacity
choice and has not been validated with local batch 32 on full H200s.

`dataset.augmentation.local_frame_policy` supports:

| Policy | Local input |
| --- | --- |
| `all` | Every retained constituent frame; legacy default |
| `reference` | Current frame only (`frame_id=0`) |
| `random` | One randomly selected retained constituent frame per local crop |

Globals use the aggregate. With `reference`, the initial shared voxel sampler
prefers a current-frame representative whenever that voxel contains one; it
samples historical-only voxels normally. This preserves current-frame voxel
coverage for the local crops. It is an explicit adaptation, not a claim of exact
upstream temporal sampling. The later masked-jitter collision sampler retains
its uniform representative policy without preferring masked or visible points.

## Spatial coverage of the actual training views

`scripts/inspect_view_spatial_coverage.py` measures the real global and local
views generated by the selected training configuration. It uses three frames
from every training scene in each dataset, with scene-length weights, and one
normal augmentation draw per frame. The default inspected step is
`total_steps // 10`, after masking warmup. The basic single-sweep configuration
uses a 0.1 m grid, a 16,384-point global crop cap, two globals and four locals.

All configured augmentations run. The analysis reproduces the dataset's exact
mixed-source seed namespace and temporarily records the centers passed into
crop generation. It restores RNG and method state afterward. It does not
modify training behavior, load a model or allocate a GPU.

Distance and extent use `origin_coord` in the reference ego frame, preserving
physical scene locations despite the independent rotations, scales and jitter
of each view. The following measurements answer different spatial questions:

- Point fractions within 5, 10 and 20 m describe how much of each view is near
  ego. Pooled global/local fractions count repeated points when the network sees
  them in multiple views.
- The chosen center's ego distance describes where the crop is located.
- Crop R90 is the horizontal radius about that chosen crop center containing
  90% of the retained points. It is not a distance from ego. Reported mean R90
  averages this quantity over views.
- XY bounding spans describe the crop's physical extent. They do not imply that
  the entire enclosed area is filled with observed surfaces.
- Unique union retention deduplicates original `point_id` across two globals,
  four locals or all six, and divides by the actual shared input's voxel
  representatives. Per-distance retention compares against that same input
  within each ego-distance band.

Global 0 is the principal crop. Global 1 and the four local centers are selected
from principal-crop points; their crop queries use the full shared input, with
the configured frame restriction applied to locals. The masked student globals
inherit their corresponding global centers and are reported separately.

Run the CPU study with:

```bash
sbatch slurm/compare_view_spatial_coverage.sbatch
```

The underlying CLI accepts `--config`, `--report`, `--workers`,
`--frames-per-scene`, `--seed`, optional `--step`, `--max-scenes` and `--dry-run`.
Exact training-view parity, original-coordinate measurements, union identity
alignment, weighted statistics and RNG restoration passed 20 focused tests.

Job 2480 completed all 4,200 frames without errors. The near-ego distributions
and physical extents were:

| Points within 10 m of ego | nuScenes | AV2 |
| --- | ---: | ---: |
| Shared voxelized input | 42.63% | 8.49% |
| Two global views, pooled | 54.99% | 10.95% |
| Four local views, pooled | 61.79% | 9.99% |

Mean crop R90 was 25.96/21.38 m for the nuScenes principal/second globals and
12.22 m per local view. AV2 values were 25.18/19.47 m and 11.38 m. The crop
footprints are therefore similar across these two configured inputs, while
their ego-relative locations and point distributions differ substantially.
The principal centers average 16.87 m from ego in nuScenes and 34.52 m in AV2;
the second-global centers average 11.20 m and 26.62 m.

The unique union of all six unmasked crops retained 81.31% of the nuScenes
shared input and 25.30% of AV2's per augmentation draw. In nuScenes it retained
98.42% of available voxels at 0–5 m but 12.09% at 60–80 m; AV2 retained 35.86%
and 11.31%, respectively. Later draws resample crop choices; these are per-draw
retention probabilities averaged over the measured cohort, not permanently
excluded scene regions.

See the [spatial tables](../reports/sampling_coverage/nuscenes-av2-view-spatial-coverage.md),
[CSV](../reports/sampling_coverage/nuscenes-av2-view-spatial-coverage.csv),
[plot](../reports/sampling_coverage/nuscenes-av2-view-spatial-coverage.png), and
[sampled report](../reports/sampling_coverage/nuscenes-av2-view-spatial-coverage.json).

The follow-up [global-fraction comparison](../experiments/nuscenes_av2_mixture/global_crop_fraction_sweep/README.md)
uses ego bins 0–20, 20–40, 40–60 and >=60 m with fractions 0.4–1.0, 0.6–1.0 and
0.8–1.0. Its [tables](../reports/sampling_coverage/nuscenes-av2-global-crop-fractions.md) report both
selected-point distributions and unique per-band scene coverage for globals,
locals and their unions.

The [paired two-sweep study](../experiments/nuscenes_av2_mixture/two_sweep_density/README.md)
adds the preceding approximately 50 ms nuScenes sweep while keeping locals
current-frame-only. It uses 2,037 eligible matched nuScenes anchors and the same
2,100 AV2 scans across all three global-fraction settings. Two nuScenes sweeps
produce about 26,546 occupied cells at 0.1 m, compared with 16,254 for one sweep
and 66,485 for AV2. The [tables](../reports/sampling_coverage/nuscenes-two-sweep-av2-spatial.md)
separate density, selected-point distributions, aggregate retention and exact
overall current-only local retention.

## Density observations

The [geometry report](../reports/sampling_coverage/nuscenes-av2-density.json) samples six training
anchors per dataset. nuScenes one/four-sweep modes use the same anchors. Values
below are medians, with occupancy measured within an 80 m XY radius on a 0.1 m
grid. RGB was disabled for this geometry-only inspection.

| Input | Raw points | Occupied voxels | Diagnostic capped-crop radius, p90 |
| --- | ---: | ---: | ---: |
| nuScenes, one sweep | 34,704 | 16,626 | 35.54 m |
| nuScenes, four sweeps | 138,832 | 49,134 | 15.23 m |
| AV2, one sweep | 99,127 | 70,179 | 18.11 m |

The diagnostic crop keeps up to 16,384 occupied cells nearest the fixed ego
location `[15,0,0]`; its radius is not the random training crop's radius. The
report also includes nearest-neighbor spacing and range-bin occupancy.

Four nuScenes sweeps make capped spatial coverage closer to AV2's in this small
cohort. They do not establish equal density: raw counts, repeated observations,
range coverage and local spacing describe different properties. The sources
also contain different scenes. Treat the four-sweep setting as an experiment,
with moving-object trails and crop extent checked during evaluation.

Reproduce the geometry inspection without training:

```bash
.venv/bin/python scripts/inspect_outdoor_density.py \
  --samples 6 --report reports/sampling_coverage/nuscenes-av2-density.json
```

## Prepared input configurations

- `configs/nuscenes_av2_ssl_rgb_b64.json`: one scan from each dataset.
- `configs/nuscenes_av2_ssl_rgb_b64_nusc4_av21.json`: up to four nuScenes scans
  within 0.16 s, one AV2 scan, reference-frame-only local crops for both.

Four nuScenes scans mean current plus up to three preceding raw sweeps. The
0.16 s allowance accommodates normal jitter around 0.15 s; scene beginnings
can contain fewer frames. AV2 already combines its two LiDAR sensors within
each supplied scan; that is separate from temporal aggregation.

Both configurations use global batch 64 and 80 mixture epochs: 986 batches per
epoch and 78,880 total, dropping 26 shuffled anchors per epoch. They retain the
previous high-LR RGB peak `0.0006666666666666666` as an explicit conservative
candidate, rather than automatically multiplying it for batch size. Masking and
all total-step schedules use the new horizon. W&B remains online in project
`sonata-lite`, with separate names/outputs for the two variants.

These are new mixed-data experiments. Ordinary exact resume from a nuScenes-only
checkpoint remains rejected because the dataset and sampler plan have changed.
The existing checkpoint resume path supports continuation of a mixed run with
its unchanged dataset configuration.

The CPU input checks validate native features, color/pose alignment, actual
mixed-source crops and spawned-worker determinism. The synthetic training tests
also exercise mixture checkpoint resume and two-rank Gloo execution.
The focused reader/mixture/augmentation/trainer suite passed **309 tests**.
Real-input reports are [single-scan](../reports/mixed-input-single.json) and
[four-sweep](../reports/mixed-input-nusc4.json). The broader repository suite
had 987 passes, 15 skips and 44 failures; all 44 failures were reproduced in an
isolated `git archive HEAD` baseline, in unchanged mask-schedule, RGB-dropout
validation and LitePT mask-validation code. See the
[baseline comparison](../reports/av2-existing-test-failures.json) and
[implementation validation](../reports/av2-mixed-pipeline-validation.json).
**Full H200 / global batch-64 capacity is still unvalidated.** No training job
was submitted during implementation, and these checks are not timing benchmarks.

For a manually submitted 20-batch initial functional check on two full H200s:

```bash
sbatch --gres=gpu:nvidia_h200:2 --cpus-per-task=24 --mem=384G \
  --time=00:30:00 --export=ALL,SONATA_NUM_GPUS=2,SONATA_STOP_AFTER=20 \
  slurm/train_distributed_h200.sbatch train configs/nuscenes_av2_ssl_rgb_b64.json
```

This checks a bounded invocation with the full schedule retained. It is not a
post-warmup/densest-cloud capacity stress test. The older `prepare_mig71.py`
helper assumes a single nuScenes source and should not be used to certify this
mixture without source-aware adaptation.
