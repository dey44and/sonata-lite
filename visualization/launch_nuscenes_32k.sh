#!/usr/bin/env bash
# CPU/RGB viewer for a diverse nuScenes training sample; extra CLI flags override defaults.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
exec .venv/bin/python visualize_views.py \
  --dataset nuscenes --version v1.0-trainval \
  --dataroot /projects/nedevschi/andreii/nuScenes \
  --sample-token 9a6448ab32d64f7e8efcb39959d4f21f \
  --rgb \
  --rgb-cache-dir /projects/nedevschi/andreii/sonata-lite/rgb_cache/ncore_v1 \
  --rgb-metadata-cache-dir /projects/nedevschi/andreii/sonata-lite/rgb_cache/metadata \
  --grid-size 0.1 --max-points 32768 --seed 42 \
  --mask-size 2.0 --mask-ratio 0.7 \
  --white-background --no-browser --port 8765 \
  "$@"
