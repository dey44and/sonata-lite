#!/usr/bin/env bash
# CPU/RGB viewer for a diverse AV2 training sample; extra CLI flags override defaults.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
exec .venv/bin/python visualize_views.py \
  --dataset av2 --split train \
  --dataroot /projects/nedevschi/andreii/av2/sensor \
  --sample-token a88da814-ecc6-39c0-93ba-8a81f403a7e4/315970416260259000 \
  --rgb --rgb-cache-dir /projects/nedevschi/andreii/sonata-lite/rgb_cache/av2_ring_v2 \
  --grid-size 0.1 --max-points 32768 --seed 42 \
  --mask-size 2.0 --mask-ratio 0.7 \
  --white-background --no-browser --port 8766 \
  "$@"
