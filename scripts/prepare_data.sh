#!/bin/bash
# Download lerobot/libero, decode every frame once into 144px JPEGs, and precompute the frozen
# DINOv2 targets. About 10 minutes on a 16-core machine with one GPU; ~6 GB on disk.
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$MINERVA_DIR"

uv run hf download lerobot/libero --repo-type dataset --revision "$DATASET_REVISION" \
  --local-dir "$DATA_DIR/lerobot_libero"
RES=144 WORKERS=${WORKERS:-8} uv run python "$REPO_DIR/scripts/prep_frames.py" \
  "$DATA_DIR/lerobot_libero" "$DATA_DIR/frames144"
uv run python "$REPO_DIR/scripts/dino_targets.py" "$DATA_DIR/frames144" "$DATA_DIR/dino_future"
