# Shared paths. Source this file; override any variable before sourcing.
export REPO_DIR=${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
export WORKDIR=${WORKDIR:-$HOME/dinoroll_work}
export MINERVA_DIR=${MINERVA_DIR:-$WORKDIR/MINERVA}
export DATA_DIR=${DATA_DIR:-$WORKDIR/data}
export RUNS_DIR=${RUNS_DIR:-$WORKDIR/runs}
export EVAL_DIR=${EVAL_DIR:-$WORKDIR/eval}
export LIBERO_CONFIG_PATH=${LIBERO_CONFIG_PATH:-$WORKDIR/libero_config}
export DATASET_REVISION=a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4
export MINERVA_COMMIT=64c3cc8be364eb62df4f9fdc4bdccb1be9d1118e
export MUJOCO_GL=${MUJOCO_GL:-egl}
