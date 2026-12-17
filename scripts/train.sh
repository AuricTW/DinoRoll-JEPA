#!/bin/bash
# usage: bash scripts/train.sh <variant> [seed] [extra train.py args]
#   main    DinoRoll-JEPA, 30.9M: frozen DINOv2 target (the reported model)
#   s22     21.9M: ResNet-18 up to layer3, width 384
#   h11     11.4M: ResNet-18 up to layer3, width 256
#   nojepa  ablation: no future-prediction loss
#   self    ablation: Roll-JEPA-style target (own encoder at t+16, plus the t+16 action loss)
set -euo pipefail
source "$(dirname "$0")/env.sh"
variant=${1:?variant}; seed=${2:-1}; shift $(( $# >= 2 ? 2 : 1 ))

base="\"upweight_task_indices\": [0,1,2,3,4,5,6,7,8,9], \"upweight_factor\": 3.0, \"progress_aux_weight\": 0.05"
dino="\"future_target\": \"dino\", \"future_feat_dir\": \"$DATA_DIR/dino_future\", \"future_weight\": 1.0"
case "$variant" in
  main)   cfg="{$base, $dino}" ;;
  s22)    cfg="{$base, $dino, \"use_layer4\": false}" ;;
  h11)    cfg="{$base, $dino, \"use_layer4\": false, \"dim\": 256}" ;;
  nojepa) cfg="{$base, \"future_weight\": 0.0}" ;;
  self)   cfg="{$base, \"future_target\": \"self\", \"future_weight\": 1.0, \"endpoint_action_weight\": 1.0}" ;;
  *) echo "unknown variant $variant"; exit 1 ;;
esac

out="$RUNS_DIR/${variant}_s${seed}"
mkdir -p "$out"
cd "$MINERVA_DIR"
uv run python "$REPO_DIR/scripts/train.py" --root "$DATA_DIR/lerobot_libero" --frames "$DATA_DIR/frames144" \
  --out "$out" --steps 60000 --batch 128 --workers ${WORKERS:-10} --seed "$seed" --save 50000 --ema 0.9995 \
  --cfg "$cfg" "$@" 2>&1 | tee "$out/train.log"
