#!/bin/bash
# usage: bash scripts/eval.sh <policy_dir> <out_dir> [extra lerobot-eval args]
# Evaluates the four LIBERO suites (2,000 rollouts), each in its own process, at most MAXPAR at a time.
# Each MuJoCo EGL environment holds ~0.75 GB of GPU memory and each suite process ~4 GB of RAM;
# lower MAXPAR if either runs out. Suites are claimed with lock directories and finished suites
# are skipped, so the script can be re-run or run twice on the same out_dir.
source "$(dirname "$0")/env.sh"
P=$1; O=$2; shift 2
mkdir -p "$O"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
MAXPAR=${MAXPAR:-2}
for s in ${SUITES:-libero_10 libero_goal libero_spatial libero_object}; do
  [ -f "$O/$s/eval_info.json" ] && continue
  while [ "$(jobs -rp | wc -l)" -ge "$MAXPAR" ]; do wait -n; done
  mkdir "$O/$s.lock" 2>/dev/null || continue
  (
    SUITES=$s bash "$REPO_DIR/scripts/eval_suite.sh" "$P" "$O/$s" "$@" > "$O/$s.log" 2>&1
    rmdir "$O/$s.lock"
  ) &
  sleep 5
done
wait
cd "$MINERVA_DIR" && uv run python "$REPO_DIR/scripts/aggregate.py" "$O"
