---
license: apache-2.0
library_name: lerobot
pipeline_tag: robotics
tags:
  - robotics
  - lerobot
  - libero
  - jepa
  - imitation-learning
---

# DinoRoll-JEPA checkpoints

Weights for [DinoRoll-JEPA](https://github.com/AuricTW/DinoRoll-JEPA): a JEPA-style LIBERO policy whose training-only latent rollout predicts frozen DINOv2 features of the frame 16 steps ahead. One policy covers all 40 LIBERO tasks (task-ID conditioned).

Each folder is a LeRobot policy directory (`config.json`, `model.safetensors`, pre/post processors) for the `litejepa` policy type. Install the policy with `scripts/install.sh` from the GitHub repository first.

| Folder | Params (inference) | Spatial | Object | Goal | Long | Avg |
|---|---:|---:|---:|---:|---:|---:|
| ensemble of `xs_11m` + `xs_11m_seed2` | 22.8M | 98.8 | 99.6 | 97.8 | 93.0 | 97.30 |
| `main_seed1` | 30.9M | 97.8 | 100.0 | 98.6 | 92.0 | 97.10 |
| `main_seed2` | 30.9M | 97.6 | 99.4 | 99.6 | 90.2 | 96.70 |
| `main_seed3` | 30.9M | 97.6 | 99.4 | 96.0 | 88.8 | 95.45 |
| ensemble of `main_seed1` + `main_seed2` | 61.8M | 98.6 | 99.4 | 98.0 | 92.6 | 97.15 |
| `s_22m` (ResNet-18 to layer3, width 384) | 21.9M | 97.8 | 99.6 | 98.0 | 87.8 | 95.80 |
| `xs_11m` (ResNet-18 to layer3, width 256) | 11.4M | 96.8 | 98.6 | 96.8 | 89.8 | 95.50 |
| `xs_11m_seed2` | 11.4M | 96.6 | 98.0 | 95.8 | 85.6 | 94.00 |
| `ablation_nojepa` (no future-prediction loss, EMA) | 30.9M | 98.6 | 98.8 | 97.4 | 90.4 | 96.30 |
| `ablation_self` (Roll-JEPA-style self target, EMA) | 30.9M | 97.8 | 99.6 | 97.2 | 89.6 | 96.05 |

All numbers: 50 episodes per task (2,000 rollouts), LeRobot LIBERO environment, MuJoCo 3.3.2, temporal ensembling 0.01, evaluation seed 1000.

## Use

```bash
hf download <this repo> --local-dir ckpt
bash scripts/eval.sh ckpt/main_seed1 eval/main_seed1
# 22.8M XS x2 ensemble (97.30)
cd ~/dinoroll_work/MINERVA && uv run python <repo>/scripts/make_ensemble.py ckpt/xs_x2 ckpt/xs_11m ckpt/xs_11m_seed2
bash scripts/eval.sh ckpt/xs_x2 eval/xs_x2
```

`future_feat_dir` in the configs only matters for training (it points at the precomputed DINOv2 targets); evaluation never reads it.
