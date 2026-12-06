# Inspect SSL views in the browser

From the repository root, you can launch the visualization tool using:

```bash
python visualize_views.py --sample-index 0 --seed 42
```

The script reads one nuScenes `LIDAR_TOP` keyframe by default, runs the existing
`NuScenesSSLViews` pipeline, and opens `http://127.0.0.1:8765/`. Pass your dataset
root with `--dataroot`. The default version is `v1.0-mini`. Keep the script
running while using the viewer and stop it with Ctrl+C.

Add `--white-background` for a white 3D viewport and gray masked points.
Use **Highlight masked features** to toggle the gray overlay in any color mode.

Pass `--rgb` to project the six nuScenes cameras onto the raw points using
estimated NCore-style acquisition times, then choose **Camera RGB** in the
color dropdown. This works without a checkpoint. Optional `--rgb-cache-dir`
and `--rgb-metadata-cache-dir` reuse computed colors and streamed metadata.
Seven-channel checkpoints automatically enable RGB and use the saved RGB
projection settings when available. The cache flags override the saved paths.
See [RGB input preparation](../datasets/README_RGB.md) for normalization,
projection assumptions, cache preparation and complete examples.

The first RGB read builds an index of the full version's camera and ego-pose
metadata, even when displaying one frame. For `v1.0-trainval`, this can take
several minutes on shared storage. The viewer reports metadata preparation
separately from crop generation. Reuse the training cache on this cluster:

```bash
.venv/bin/python visualize_views.py \
  --dataroot /projects/nedevschi/andreii/nuScenes \
  --version v1.0-trainval --white-background --rgb \
  --rgb-metadata-cache-dir /projects/nedevschi/andreii/sonata-lite/rgb_cache/metadata \
  --rgb-cache-dir /projects/nedevschi/andreii/sonata-lite/rgb_cache/ncore_v1 \
  --sample-token 19cdedb01aaf4e94986dae67917df722 \
  --mask-size 10 --mask-ratio 0.7
```

Metadata indices are reusable across cluster nodes despite different local
filesystem device numbers or status timestamps. An open reader treats metadata
as fixed and does not recheck it while loading points. After intentionally
replacing dataset metadata, stop/restart readers and refresh the metadata cache.
`--mask-size` is a width in **meters**: `10` means 10 m patches, while the
current training configuration schedules widths from 0.5 m to 2 m.

## AV2 scene with cached camera RGB

Use `--dataset av2 --split train` for native AV2 Sensor Feather scans. AV2 sample
tokens have the form `log_id/timestamp_ns`; `--version` is a nuScenes option.
AV2 uses its recorded acquisition offsets, native reference-ego coordinates and
the seven ring cameras. Stereo cameras are excluded. The nuScenes-specific
`--rgb-metadata-cache-dir` does not apply to AV2.

This training sample has 97,891 raw points and 99.44% observed RGB. Its annotations
within 60 m, restricted to objects with at least 10 LiDAR points, include 27 cars,
11 pedestrians, one box truck, one bus and three large vehicles.

```bash
cd /home/andreii/work/sonata-lite
.venv/bin/python visualize_views.py \
  --dataset av2 --split train \
  --dataroot /projects/nedevschi/andreii/av2/sensor \
  --sample-token a88da814-ecc6-39c0-93ba-8a81f403a7e4/315970416260259000 \
  --rgb --rgb-cache-dir /projects/nedevschi/andreii/sonata-lite/rgb_cache/av2_ring_v2 \
  --grid-size 0.1 --max-points 16384 \
  --mask-size 2.0 --mask-ratio 0.7 \
  --white-background --no-browser
```

Open the printed URL (normally `http://127.0.0.1:8765/`); forward that port when
running on the cluster. Select **Original keyframe (raw)** to see every native
point, or **Shared keyframe** to inspect the voxelized input. **Camera RGB** is
available without a backbone checkpoint. Add `--checkpoint` to enable feature
PCA and similarity through the existing backbone loader.

The **Sweeps** selector also works for AV2: current scan versus current plus up
to three preceding scans, within 0.31 s of the reference. Each scan uses its own
cached RGB before ego-pose alignment. This is a visualization comparison; the
prepared mixed training configs currently use one AV2 scan. The command above
sets the current crop cap and fixed masking values explicitly; other augmentation
controls retain the viewer defaults unless supplied.

`--max-points` limits each global crop after initial voxelization. Local views
use their existing fractional budgets, and later voxelization can reduce the
final counts. The raw and shared entries show their complete point populations.

## Compare nuScenes and AV2 with a 32k crop cap

Two CPU/RGB launchers set `--max-points 32768` explicitly. Run each in a
separate terminal from the repository root:

```bash
bash visualization/launch_nuscenes_32k.sh
```

```bash
bash visualization/launch_av2_32k.sh
```

Forward ports **8765** (nuScenes) and **8766** (AV2) in VS Code, then open the
corresponding local URLs. Choose **Current sweep**, **Global 0 (principal)** or
**Global 1**, and **Camera RGB** to inspect the crop coverage. **Original** and
**Shared** remain uncapped, so changing the crop cap does not change those views.

The nuScenes sample is training scene **scene-0252**, token
`9a6448ab32d64f7e8efcb39959d4f21f`, with cars, pedestrians and trucks. The AV2
training sample uses the token in the preceding section. Both start with one
native scan, 0.1 m voxels, seed 42, mask width 2 m and mask ratio 0.7. Other
augmentations retain the viewer defaults; these commands do not automatically
load a training augmentation config or change its 16k crop cap.

The cap is an upper bound before the crop fraction and final voxelization,
rather than a fixed point count. This nuScenes scan has 18,365 shared voxels,
so it cannot produce a 32,768-point crop. The AV2 scan has 69,246 shared voxels
and shows a larger change. Local-view budgets also increase with the cap;
their existing fraction range remains 0.1–0.4.

Additional CLI arguments are forwarded. To compare the original 16k budget
with the same sample and seed in another viewer, for example:

```bash
bash visualization/launch_nuscenes_32k.sh --max-points 16384 --port 8767
bash visualization/launch_av2_32k.sh --max-points 16384 --port 8768
```

Keep each server running while using its browser tab. These RGB-only commands
need no cluster GPU. The bounded CLI/payload checks are recorded in
[`viewer-32k-scenes.json`](../reports/sampling_coverage/viewer-32k-scenes.json).

## Compare one and four sweeps

The CLI viewer includes a **Sweeps** dropdown with **Current sweep** and
**Current + previous 3 sweeps**. Start with the same command as before; the
single sweep loads first and the additional sweeps load on the first switch.
Both results and their backbone features are cached independently, so returning
to the single sweep restores the original result.

The four-sweep option follows the preceding `LIDAR_TOP` scan records, including
unannotated sweeps, within the same scene. These are consecutive LiDAR sweeps,
not four annotated keyframes. The footer reports the actual number available
and the time span; the start of a scene can have fewer than four. A missing
scan file produces an explicit error while the previous display remains usable.

Each preceding scan is aligned into the current LiDAR frame using its recorded
ego pose and sensor calibration. The coordinates already include within-sweep
ego compensation, so that compensation is not applied a second time. With
RGB enabled, camera RGB is computed separately on each original scan before it is
transformed and concatenated. Four-channel and seven-channel checkpoints keep
their existing input feature definitions; sweep age is diagnostic metadata,
not an additional model input. Aggregation affects this viewer only.

For comparison, select **Shared keyframe** and keep the same camera, coordinate
mode and color mode while switching sweeps. Both modes use the same seed and
augmentation settings. Different point populations can still change voxel
representatives, crops and masking draws. **Feature PCA** fits a separate basis
for each view and sweep mode, so an exact RGB match is not a comparison of
feature equality. Ego alignment does not compensate object motion; moving cars
can leave temporal trails in the four-sweep cloud.

## Augmentation controls

`--{yaw,roll,pitch}-probability` and `--{yaw,roll,pitch}-max-degrees` configure
the geometric rotations. Defaults retain yaw probability 0.5 / ±180 degrees
and disable roll/pitch. Camera colors stay attached to their original point
rows when viewing augmented positions.

For RGB dropout inspection, additionally pass
`--rgb-drop-probability 0.2 --rgb-point-drop-probability 0.5
--rgb-point-drop-ratio 0.1`. The viewer opens in **Camera RGB** mode and adds
matched shared-cloud entries **before** and **after RGB dropout**. The footer
shows which random operation fired. Select **Highlight RGB dropout** to mark
deliberately selected points in cyan; the actual model RGB remains black.
Camera-projection gaps are counted separately and keep their original validity.

To force a visible partial-dropout demonstration, set the probabilities to
`0` and `1`, respectively; to erase all RGB, set them to `1` and `0`.
Changing these viewer flags does not modify the training config. Complete
commands are in [the RGB dropout guide](../datasets/README_RGB.md#inspect-the-dropout-in-the-viewer).

```bash
python visualize_views.py \
  --dataroot $HOME/Datasets/nuScenes \
  --version v1.0-mini \
  --sample-index 10 \
  --grid-size 0.10 \
  --mask-size 0.40 \
  --mask-ratio 0.30 \
  --seed 42 \
  --port 8765
```

Details:
- Use `--sample-token TOKEN` instead of `--sample-index` to inspect a specific
keyframe. 
- Use `--no-browser` to print the URL without launching a browser, or
`--port 0` to select an available port. 
- Training-version metadata also works but
takes longer to index; mini is more convenient for crop inspection.

Without schedule arguments, masking uses a fixed **0.4 m patch width and 0.3
occupied-patch ratio**, configurable with `--mask-size` and `--mask-ratio`.
To inspect Sonata's progressive schedule instead, supply the intended training
length and the step to visualize:

```bash
python visualize_views.py --total-steps 1000 --step 0 --seed 42
python visualize_views.py --total-steps 1000 --step 50 --seed 42
```

The first uses 0.1 m patches and ratio 0.3. The second reaches 0.4 m patches and
ratio 0.7 at the end of the first 5% of training; those values remain fixed
afterward. If omitted in scheduled mode, `--step` defaults to 0. The footer shows
the requested training step and effective masking values. `--total-steps` cannot
be combined with fixed `--mask-size` or `--mask-ratio`, and `--step` requires
`--total-steps`.

The dropdown contains the **original raw scan, the shared voxel-sampled keyframe,
two globals, two masked globals and four locals**. It opens on the shared sampled
keyframe in **Original positions** so the crop input and outputs can be compared
in the same frame. The shared entry is captured from the pipeline's existing
presampling pass; the viewer does not sample again or change the random sequence.
Its points are one retained representative per occupied voxel, rather than drawn
voxel cubes. Every dropdown entry includes its point count; sampled entries also
report the number of occupied voxels in the footer.

The raw scan remains available for inspecting the sampling reduction. The masked
globals use the exact corresponding global view's points and coordinates; no
extra crops or noise are generated by the viewer.

- **Augmented input:** displays each view's `coord`, including its independent
  geometric transformations.
- **Original positions:** displays its corresponding `origin_coord`, making
  crop locations comparable in the original sensor frame. These are the same
  selected points, with their unaugmented positions.
- **Point size:** adjusts the rendered size in pixels.
- **Highlight masked features:** colors selected points pink in masked views.
  All points remain visible; unselected points retain their original-height
  colors. The footer reports the actual masked-point count and fraction, masking
  patch width and requested occupied-patch ratio. The ratio of points can differ
  from the ratio of patches because patch populations differ.
- **Fit view:** fits the camera to the selected cloud. Switching views otherwise
  preserves the camera; changing coordinate representation fits automatically.

Drag to orbit, right-drag to pan, and scroll to zoom. Z is up. Axis colors are
X red, Y green, Z blue. Point colors use original height with one shared scale,
so a point keeps its color after augmentation, except when highlighting masked
features. Pink marks the voxels where the model substitutes its learned mask
token. The viewer reads this mask from the augmentation result.

## Inspect backbone features

Run the viewer in the project's model environment and pass a Sonata-Lite SSL
checkpoint:

```bash
python visualize_views.py \
  --dataroot /path/to/nuScenes \
  --version v1.0-mini \
  --sample-index 0 \
  --checkpoint /path/to/last.pt \
  --device cuda
```

The checkpoint's student encoder is the default, matching the public Sonata demos.
Pass `--backbone-source teacher` to inspect the EMA teacher. Omit `--device` to
use CUDA when available and CPU otherwise, or select a device with `--device cpu`
or `--device cuda:1`.
The viewer uses the checkpoint's backbone settings. `--backbone-config` accepts
a JSON override when a different runtime configuration is needed. For standalone
LitePT encoder weights, pass the matching backbone JSON with `--backbone-config`.

- **Feature PCA** projects the displayed view's voxel features to RGB. The color
  basis is fitted per view. `--pca-style sonata` is the default and uses Sonata's
  six-component blend. [Sonata PCA demo](https://github.com/facebookresearch/sonata/blob/main/demo/0_pca.py)

  Pass `--pca-style utonia` with `--checkpoint` to project the loaded LitePT
  features using Utonia's outdoor blend. It combines components 1–3, 4–6, and
  10–12 with weights 0.4, 0.2, and 0.4 before normalizing the RGB channels.
  [Utonia outdoor PCA demo](https://github.com/Pointcept/Utonia/blob/main/demo/7_pca_outdoor.py#L26-L37)
- **Point similarity** lets you click a voxel to compare its feature with every
  displayed voxel in the same view. The heatmap uses cosine similarity with
  per-selection contrast. Teal and blue show lower scores, yellow and red show
  higher scores, and a ring marks the selected voxel. [Sonata similarity demo](https://github.com/facebookresearch/sonata/blob/main/demo/1_similarity.py)

Feature colors are available on the sampled shared keyframe and sampled crops,
including masked globals. Inference uses the model input coordinates and the
crop's actual mask. Both coordinate displays preserve the same voxel order and
feature colors. The first feature request runs the backbone for that view and
later picks reuse its features. The raw keyframe and unsampled inputs use height
colors. Launch without `--checkpoint` for the NumPy-only crop viewer.

To inspect an **already generated** result, call the same server directly:

```python
from visualize_views import serve_views

views = augment(item, return_shared=True)
serve_views(views, original=item["point"])
```

`return_shared=True` adds `shared_input` to the result for inspection. Its default
is `False`, so ordinary training inputs do not retain this additional copy.
With `presample=False`, the shared entry is labeled as unsampled crop input.
