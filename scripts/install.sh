#!/bin/bash
# Set up the LeRobot environment (via the MINERVA fork, pinned) and register the litejepa policy.
# Requirements: Linux, NVIDIA GPU with EGL, git, uv (https://docs.astral.sh/uv/), a C compiler, CMake.
set -euo pipefail
source "$(dirname "$0")/env.sh"
mkdir -p "$WORKDIR"

if [ ! -d "$MINERVA_DIR" ]; then
  git clone https://github.com/k1000dai/MINERVA.git "$MINERVA_DIR"
fi
cd "$MINERVA_DIR"
git checkout --quiet "$MINERVA_COMMIT"

# egl-probe (pulled in by LIBERO) still uses an old CMake policy.
export CMAKE_POLICY_VERSION_MINIMUM=3.5
uv python install 3.13
uv sync -p 3.13 --locked --extra libero --extra training --extra transformers-dep

# Register the policy package inside the LeRobot source tree.
ln -sfn "$REPO_DIR/litejepa" src/lerobot/policies/litejepa
if ! grep -q "litejepa" src/lerobot/policies/__init__.py; then
  sed -i '/from .tinyflow.configuration_tinyflow import TinyflowConfig as TinyflowConfig/a from .litejepa.configuration_litejepa import LiteJEPAConfig as LiteJEPAConfig' \
    src/lerobot/policies/__init__.py
fi

# Non-interactive LIBERO config; assets are fetched from the Hugging Face Hub on first use.
mkdir -p "$LIBERO_CONFIG_PATH"
echo n | uv run python -c "from libero.libero import get_libero_path, get_assets_path; get_assets_path()" > /dev/null

uv run python - <<'PY'
import mujoco, torch
from lerobot.policies.litejepa.modeling_litejepa import LiteJEPAPolicy  # noqa: F401
assert mujoco.__version__ == "3.3.2", mujoco.__version__  # the published numbers depend on it
print("ok: torch", torch.__version__, "| mujoco", mujoco.__version__, "| cuda", torch.cuda.is_available())
PY
