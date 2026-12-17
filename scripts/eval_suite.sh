#!/bin/bash
# usage: SUITES=<suite> bash scripts/eval_suite.sh <policy_dir> <out_dir> [extra lerobot-eval args]
# One LIBERO suite, 50 episodes per task, temporal ensembling, evaluation seed 1000.
set -uo pipefail
source "$(dirname "$0")/env.sh"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
POL=$1; OUT=$2; shift 2
cd "$MINERVA_DIR"
uv run lerobot-eval --policy.path="$POL" --env.type=libero \
  --env.task=${SUITES:-libero_spatial,libero_object,libero_goal,libero_10} \
  --policy.n_action_steps=1 --policy.temporal_ensemble_coeff=0.01 \
  --eval.batch_size=${EVAL_BS:-5} --eval.n_episodes=${NEP:-50} --env.max_parallel_tasks=1 \
  --seed=1000 --output_dir="$OUT" "$@"
