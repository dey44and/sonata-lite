# Timestamp-aware nuScenes RGB inputs

The opt-in input format is seven channels in this order:

```text
[x_m, y_m, z_m, intensity/255, red/255, green/255, blue/255]
```

`configs/nuscenes_ssl_litept_s_rgb_mig71.json` enables it with
`model.backbone.in_channels=7` and `dataset.rgb.enabled=true`. The existing
four-channel configuration remains available. The RGB configuration is a **new
training experiment**: an existing four-channel checkpoint cannot be resumed
unchanged because the input projection has a different shape. Batch size 16,
80 epochs, 140,640 batches, learning-rate schedule and noise settings are
carried over. Mask widths are explicitly 0.5 → 2.0 m in the RGB experiment.
Its output directory and W&B run name are separate.

## Feature and augmentation contract

XYZ stays in meters in the existing LiDAR frame. It is not standardized or
rescaled into a unit cube. The ordinary geometric augmentations rebuild its
three feature channels; `origin_coord` retains the original matched positions.
Extra masked jitter keeps the existing Sonata-style separation between noisy
sparse coordinates and retained features.

Intensity keeps LitePT's existing division by 255; this channel is our addition
to Sonata's feature layout. RGB follows Sonata/Concerto's point-color
`NormalizeColor`: **divide raw RGB by 255, producing [0,1]**. It does not use
ImageNet channel means/stds or a [-1,1] mapping. Bilinear interpolation returns
fractional color values, preserved until that division. Normalization is done
once when rebuilding `feat`, from separate raw `color` values.

Reader dictionaries additionally contain:

| Field | Shape / dtype | Meaning |
| --- | --- | --- |
| `color` | `(N,3)`, float32 | Raw RGB in [0,255], possibly fractional |
| `color_valid` | `(N,)`, bool | Camera projection produced a usable color |
| `point_timestamps_us` | `(N,)`, int64 | Estimated nominal acquisition time |
| `feat` | `(N,7)`, float32 | XYZ, normalized intensity, normalized RGB |

Points without a usable camera sample receive RGB zero and remain in the
cloud. `color_valid` is retained for inspection, not appended as an eighth
model feature. No surface normals, extra sweeps or color jitter are introduced.
The RGB experiment enables the explicit color dropout described below. Colors,
validity and timestamps follow the same row selection as XYZ through every
crop and voxelization. Only model fields are transferred to the GPU by the
SSL collator.

The new config explicitly sets yaw probability 0.8 with angles ±180 degrees,
and independent roll/pitch probabilities 0.8 with angles ±2.8125 degrees. All
six parameters are configurable in `dataset.augmentation`. Reusable defaults
preserve the previous yaw probability 0.5 and disable roll/pitch. Rotations
apply about the LiDAR origin in yaw → roll → pitch order, before scale,
flips and ordinary jitter. Coordinates and colors are paired before geometry;
augmented positions are never projected back into the original cameras.

## RGB dropout

The experiment config sets these `dataset.augmentation` options:

```json
{
  "rgb_drop_probability": 0.2,
  "rgb_point_drop_probability": 0.5,
  "rgb_point_drop_ratio": 0.1
}
```

The first operation has a 20% chance of zeroing all RGB values for the shared
cloud. Independently, the second has a 50% chance of zeroing exactly
`floor(0.1 * N)` uniformly selected point rows, without replacement. Both
decisions are still sampled if the first operation fires; its removal of all
colors makes any additional partial removal visually redundant. XYZ, intensity
and the number of points are preserved by these operations.

Dropout runs after initial voxel sampling and before crop generation, so all
teacher and student crops inherit the same point-level color removal. The 10%
fraction refers to that shared input, not to each individual crop or the final
resampled masked view. Selections include points already missing camera RGB;
the original camera-validity flag stays unchanged. A separate boolean
`color_dropped` follows every selected row and identifies deliberate removal.
Neither flag is an additional model input. `meta.rgb_dropout` records the two
draw outcomes and parent-cloud counts. Raw projection caches and reader arrays
remain unmodified; dropout is reproduced from each planned data-step seed.

The reusable augmentation defaults disable both probabilities, preserving
older configurations and their random-number streams. The RGB experiment
explicitly enables them; existing checkpoints retain their saved recipe on
resume. No brightness, contrast, hue or chromatic translation is added.

### Inspect the dropout in the viewer

```bash
.venv/bin/python visualize_views.py \
  --dataroot /projects/nedevschi/andreii/nuScenes --version v1.0-mini \
  --rgb --rgb-cache-dir /projects/nedevschi/andreii/sonata-lite/rgb_cache/ncore_v1 \
  --rgb-metadata-cache-dir /projects/nedevschi/andreii/sonata-lite/rgb_cache/metadata \
  --rgb-drop-probability 0.2 \
  --rgb-point-drop-probability 0.5 --rgb-point-drop-ratio 0.1 \
  --seed 42 --no-browser
```

This opens in **Camera RGB** mode when dropout is configured. Compare the
**Shared keyframe (before RGB dropout)** and **after RGB dropout** entries:
they contain exactly the same points in the same positions. The original raw
scan remains available separately. The footer reports which operations fired
for this sample; fixing the seed also fixes the draw.

To demonstrate partial dropout every time, use `--rgb-drop-probability 0
--rgb-point-drop-probability 1 --rgb-point-drop-ratio 0.1`. For whole-cloud
dropout use `--rgb-drop-probability 1 --rgb-point-drop-probability 0`.
These overrides affect viewer inspection only, not the training config.

Dropped RGB is actually black. The optional **Highlight RGB dropout** checkbox
instead marks selected points in cyan for visibility; it changes only the
display. Counts distinguish original camera gaps, deliberately selected points
and points that retain observed RGB. The normal SSL feature-mask highlight
remains a separate control in height mode.

## Acquisition timing and projection

The NumPy timing/projection kernels are adapted from the existing
`motion-and-detection/visual_utils` implementation. There is no runtime import
from that sibling project. The estimator independently follows NVIDIA NCore
v19.8.0's nominal HDL-32E convention: 32-beam columns, 1085 nominal columns,
clockwise acquisition, scene phase alignment and two-pass timing refinement.
It is an analytic acquisition-time estimate, not a learned model or measured
per-return timestamps. The complete original five-float LiDAR file, including
ring indices and row order, is required. Projection therefore precedes filtering,
voxelization, cropping and augmentation; modified/reordered source rows raise.

**nuScenes XYZ is already ego-motion compensated into the sweep-end LiDAR
frame.** The timing estimator temporarily undoes ego compensation while
refining nominal acquisition times, using linear translation and quaternion
SLERP of recorded ego poses. For image projection, mapping the original
compensated XYZ through its recorded reference pose gives the same world point
as undoing compensation and applying the per-point acquisition pose. Applying
that per-point pose directly to compensated XYZ would incorrectly compensate
twice. The dataset keeps original XYZ; it does not replace it with coordinates
expressed in different acquisition frames.

For each point, the projector considers the closest exposure **in each of the
six camera channels**, including camera sweeps between keyframes. Camera
transforms use each selected exposure's actual recorded pose and calibration.
The default maximum timestamp difference is 100,000 µs, configurable through
`dataset.rgb.max_time_delta_us`. Projection rejects points behind/outside the
camera, approximates occlusion with a sparse per-pixel depth buffer (default
tolerance 0.2 m, configurable through `occlusion_tolerance_m`), and chooses the
visible overlapping camera with the most frontal optical-axis angle. Time
gap and channel order break ties. Pixel colors use bilinear interpolation.

This improves exposure selection and avoids ego-motion errors, but does not
recover independently moving objects' trajectories. Estimated firing times,
camera/LiDAR sampling differences and sparse occlusion evidence still limit
alignment. `color_valid` indicates an accepted projection, not proof of
physical visibility. Missing required files or invalid calibration raise
errors rather than silently generating apparently valid colors.

## Cache preparation and inspection

Camera samples **and sweeps**, LiDAR files and the five metadata tables
(`sensor`, `calibrated_sensor`, `sample`, `ego_pose`, `sample_data`) must be
installed. NumPy and Pillow are the projection dependencies; no CUDA/NCore
installation is required. Official scene-split selection uses the existing
nuScenes devkit dependency.

Metadata is streamed into a reusable SQLite index under
`dataset.rgb.metadata_cache_dir`. It avoids loading the full trainval metadata
into each worker. Connections reopen after process forks, and scene/image
caches are bounded. Per-scan RGB caches are optional under `cache_dir`; the
provided config enables them. Cache identities include algorithm/options,
metadata identities, raw source rows, phase reference and used image identities.
Writes are atomic. Changed input/config identities invalidate cached results.

Metadata is treated as fixed while a reader connection is open. The loader does
not recheck metadata files on every batch or reject an index because filesystem
status changed during its build. Permission/ownership timestamps and node-local
device IDs are excluded from metadata cache identity. This avoids interrupting
training when shared-storage status timestamps change. After intentionally
editing or replacing metadata, close/restart readers and refresh the metadata
cache; same-size edits with preserved modification times require an explicit
cache refresh. Raw LiDAR row-order and camera/projection validation remain active.

Prepare a small review sample first:

```bash
.venv/bin/python scripts/prepare_nuscenes_rgb.py \
  --config configs/nuscenes_ssl_litept_s_rgb_mig71.json \
  --version v1.0-mini --split mini_train --max-samples 3 \
  --report reports/sampling_coverage/rgb-mini-coverage.json \
  --ply-dir /projects/nedevschi/andreii/sonata-lite/rgb_cache/inspection
```

Remove `--version`, `--split` and `--max-samples` to prepare the configured
training split. This command reads/validates raw scans and populates colors;
it does not train a model or apply random crops. Cache preparation can run
before training to avoid repeated image decoding/projection across epochs.
Training can also populate the same caches lazily.

The dedicated MIG launcher selects this configuration after review and cache
preparation:

```bash
sbatch slurm/train_rgb_mig71_b16.sbatch
```

This selects the exact batch size and schedule in the file. The older
`train_mig71.sbatch` default still selects the four-channel experiment. No RGB training
has been submitted as part of this implementation, and its GPU throughput and
memory use have not been benchmarked.

The RGB config enables `save_every_epoch: true`. Complete snapshots of both
networks and training state are retained at `OUTPUT_DIR/checkpoints/epoch_NNNN.pt`,
while `last.pt` continues to update every 250 batches and at a graceful stop.
The launcher requests a stop/save before the seven-day time limit; continue
the same run in a new allocation with
`sbatch slurm/train_rgb_mig71_b16.sbatch resume /absolute/path/to/run/last.pt`.
See [the continuation guide](../README_CLUSTER.md#6-outputs-checkpointing-and-continuation).

Inspect original and augmented points with actual camera colors:

```bash
.venv/bin/python visualize_views.py \
  --dataroot /projects/nedevschi/andreii/nuScenes --version v1.0-mini \
  --rgb --rgb-cache-dir /projects/nedevschi/andreii/sonata-lite/rgb_cache/ncore_v1 \
  --rgb-metadata-cache-dir /projects/nedevschi/andreii/sonata-lite/rgb_cache/metadata \
  --yaw-probability 0.8 \
  --roll-probability 0.8 --roll-max-degrees 2.8125 \
  --pitch-probability 0.8 --pitch-max-degrees 2.8125 --no-browser
```

Select **Camera RGB** in the viewer. It is available without a model checkpoint;
PCA and similarity still require a matching backbone. Existing four-channel
backbones remain usable with the original non-RGB reader mode.

References: [Sonata point-color normalization](https://github.com/facebookresearch/sonata/blob/main/sonata/transform.py),
[Pointcept/Concerto transforms](https://github.com/Pointcept/Pointcept/blob/main/pointcept/datasets/transform.py),
[pinned NCore timing model](https://github.com/NVIDIA/ncore/blob/dde366e7e8e9e7dbb9b1278488936005a7dee4e2/tools/data_converter/structured_lidar_model.py),
[NCore nuScenes conventions](https://nvidia.github.io/ncore/conversions/nuscenes/nuscenes.html).
