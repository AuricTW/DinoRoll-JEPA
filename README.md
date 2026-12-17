<div align="center">

# DinoRoll-JEPA

**Roll-JEPA's latent rollout, predicting frozen DINOv2 features instead.**<br>
**22.8M parameters · 97.3% on the 40 LIBERO tasks · above Roll-JEPA on every suite.**

[![LIBERO](https://img.shields.io/badge/LIBERO--40-97.3%25-2a78d6)](#results)
[![Params](https://img.shields.io/badge/params-22.8M-1baf7a)](#method)
[![Training](https://img.shields.io/badge/training-~1.5h%20on%201%C3%97%20RTX%204090-555555)](#reproduce)
[![Weights](https://img.shields.io/badge/%F0%9F%A4%97%20weights-auriclee%2FDinoRoll--JEPA-f5b800)](https://huggingface.co/auriclee/DinoRoll-JEPA)
[![License](https://img.shields.io/badge/license-Apache--2.0-lightgrey)](LICENSE)

[Results](#results) · [Why DINOv2 targets](#why-dinov2-targets) · [Method](#method) · [Reproduce](#reproduce) · [Checkpoints](#checkpoints)

<img src="assets/long_tasks.gif" width="560" alt="DinoRoll-JEPA completing four LIBERO-Long tasks">

</div>

## Highlights

- **97.30 with 22.8M parameters** (two 11.4M policies, action outputs averaged), against **96.70** for Roll-JEPA (19.9M). Higher on all four suites, LIBERO-Long 93.0 vs 92.0.
- **97.10 with a single 30.9M policy** (Object 100.0, Goal 98.6), and 95.50 with a single 11.4M policy.
- **The target matters.** Predicting your own future embedding shrinks the visual latent to an effective rank of 49; predicting frozen DINOv2 features raises it to 343.
- **Cheap.** Each policy trains in about 1.5 hours on one RTX 4090; inference is 17.5 ms per control step for the 22.8M pair. Code, scripts, checkpoints and every evaluation log are included.

## Results

One policy for all 40 tasks (Spatial, Object, Goal, Long). Every number is 50 episodes per task, 2,000 rollouts in total, in the LeRobot LIBERO environment with MuJoCo 3.3.2.

<div align="center">
<img src="assets/params_vs_success_light.png" width="680" alt="LIBERO average success versus parameter count for JEPA-style policies">
</div>

| Method | Params | Spatial | Object | Goal | Long | **Avg** |
|:---|---:|---:|---:|---:|---:|---:|
| **DinoRoll-JEPA-XS ×2** (two 11.4M policies, output ensemble) | **22.8M** | **98.8** | 99.6 | 97.8 | **93.0** | **97.30** |
| **DinoRoll-JEPA** (single policy) | 30.9M | 97.8 | **100.0** | **98.6** | 92.0 | **97.10** |
| **DinoRoll-JEPA ×2** (output ensemble) | 61.8M | 98.6 | 99.4 | 98.0 | 92.6 | **97.15** |
| Roll-JEPA | 19.9M | 98.6 | 98.6 | 97.6 | 92.0 | 96.70 |
| JEPA-WAM (standalone) | 0.5B backbone | 95.6 | 99.4 | 97.2 | 94.6 | 96.7 |
| VLA-JEPA | ~2B | 96.2 | 99.6 | 97.2 | 95.8 | 97.2 |
| V-JEPA Policy (from scratch) | 0.9B | 97.2 | 98.0 | 97.0 | 96.8 | 97.3 |
| DINO-WAM | 0.4B | 98.0 | 99.6 | 97.4 | 95.4 | 97.6 |
| JEPA-WAM + π0.5 | 3B backbone | 99.0 | 98.0 | 97.6 | 96.4 | 97.8 |

Baselines are copied from each paper or README ([sources](results/baselines.md)). As in Roll-JEPA, each row reports the best evaluated checkpoint. Raw evaluation summaries of every run: [results/eval](results/eval).

<details>
<summary><b>All seeds of the 30.9M model</b></summary>

| Seed | Spatial | Object | Goal | Long | Avg |
|:---|---:|---:|---:|---:|---:|
| 1 | 97.8 | 100.0 | 98.6 | 92.0 | 97.10 |
| 2 | 97.6 | 99.4 | 99.6 | 90.2 | 96.70 |
| 3 | 97.6 | 99.4 | 96.0 | 88.8 | 95.45 |
| ensemble of seeds 1+2 (61.8M) | 98.6 | 99.4 | 98.0 | 92.6 | 97.15 |

</details>

<details>
<summary><b>Smaller models</b></summary>

| Model | Params | Spatial | Object | Goal | Long | Avg |
|:---|---:|---:|---:|---:|---:|---:|
| DinoRoll-JEPA-XS ×2 (seeds 1+2, output ensemble) | 22.8M | 98.8 | 99.6 | 97.8 | 93.0 | 97.30 |
| DinoRoll-JEPA-S, seed 1 (ResNet-18 to layer3, width 384) | 21.9M | 97.8 | 99.6 | 98.0 | 87.8 | 95.80 |
| DinoRoll-JEPA-S, seed 2 | 21.9M | 98.8 | 99.0 | 96.8 | 88.6 | 95.80 |
| DinoRoll-JEPA-XS, seed 1 (ResNet-18 to layer3, width 256) | 11.4M | 96.8 | 98.6 | 96.8 | 89.8 | 95.50 |
| DinoRoll-JEPA-XS, seed 2 | 11.4M | 96.6 | 98.0 | 95.8 | 85.6 | 94.00 |

</details>

<details>
<summary><b>Per-suite comparison chart</b></summary>
<br>
<img src="assets/per_suite_light.png" width="680" alt="Per-suite success of DinoRoll-JEPA-XS x2, DinoRoll-JEPA and Roll-JEPA">
</details>

## Why DINOv2 targets

Same architecture, data, steps and seed; only the future-prediction objective changes.

<div align="center">
<img src="assets/ablation_light.png" width="680" alt="LIBERO average and effective rank of the visual latent for three future-prediction objectives">
</div>

| Future-prediction objective | Avg (EMA weights) | Long | Effective rank of the visual latent |
|:---|---:|---:|---:|
| None | 96.30 | 90.4 | 154 |
| Own encoder at t+16, plus the t+16 action loss (Roll-JEPA style) | 96.05 | 89.6 | 49 |
| **Frozen DINOv2 at t+16** | **96.65** | **90.6** | **343** |

Predicting its own future embedding compresses the visual latent: per-dimension standard deviation drops from 0.57 to 0.05 and the effective rank to a third. A frozen DINOv2 target does the opposite and more than doubles the effective rank compared with no future prediction (1,024 random frames at step 40k, [scripts/collapse_check.py](scripts/collapse_check.py)).

## Method

<div align="center">
<img src="assets/architecture_light.png" width="760" alt="Architecture: inference path and training-only DINOv2 rollout">
</div>

| | |
|:---|:---|
| Inference parameters | 30.9M: ResNet-18 11.2M, resampler and embeddings 6.4M, action transformer 13.3M |
| XS variant | 11.4M: ResNet-18 up to layer3 (2.8M, layer3 tokens only), width 256; XS ×2 averages the action chunks of two seeds |
| Training-only predictor | 7.9M (7.7M for XS), dropped at inference |
| Inputs | agent-view and wrist crops (128×128), 8-D proprioception, task ID |
| Loss | L1 on the normalized 16-step chunk (LIBERO-Long ×3) + MSE to LayerNorm-ed DINOv2 ViT-S/14 features (CLS + 2×2 pooled patches per view) + a small episode-progress term |
| Training | 60k steps, batch 128, AdamW 3e-4 (backbone 1e-4), cosine to 10%, bf16 |
| Inference | replan every step, ACT temporal ensembling (0.01) |
| Latency (batch 1, eager PyTorch, RTX 4090) | XS ×2: 17.5 ms per step · 30.9M: 9.8 ms (58 ms on 8 CPU threads) · 30.9M ×2: 21 ms |

## Reproduce

Requirements: Linux, an NVIDIA GPU with EGL, [uv](https://docs.astral.sh/uv/), git, CMake and a C compiler. Everything is written under `$WORKDIR` (default `~/dinoroll_work`).

```bash
git clone https://github.com/AuricTW/DinoRoll-JEPA && cd DinoRoll-JEPA
bash scripts/install.sh        # LeRobot (MINERVA fork, pinned) + MuJoCo 3.3.2 + this policy
bash scripts/prepare_data.sh   # lerobot/libero -> 144px JPEG frames -> frozen DINOv2 targets (~10 min)
bash scripts/train.sh h11 1 && bash scripts/train.sh h11 2   # two XS policies (~1.5 h each on one RTX 4090)
cd ~/dinoroll_work/MINERVA && uv run python <repo>/scripts/make_ensemble.py \
  ~/dinoroll_work/runs/xs_x2 ~/dinoroll_work/runs/h11_s1/step060000 ~/dinoroll_work/runs/h11_s2/step060000
bash <repo>/scripts/eval.sh ~/dinoroll_work/runs/xs_x2 ~/dinoroll_work/eval/xs_x2
```

The single 30.9M policy is `bash scripts/train.sh main 1`.

<details>
<summary><b>Variants, ensembles and evaluation notes</b></summary>

- Variants: `bash scripts/train.sh {main|s22|h11|nojepa|self} <seed>`. `make_ensemble.py` combines any number of runs.
- `eval.sh` runs two suites at a time. Each MuJoCo EGL environment holds about 0.75 GB of GPU memory and each suite process about 4 GB of RAM; set `MAXPAR=1` on smaller machines.
- Figures: `scripts/plot_results.py`, `scripts/plot_architecture.py`, `scripts/make_gif.py`. Latency: `scripts/bench_latency.py`.

</details>

## Checkpoints

All reported checkpoints (both XS seeds, three seeds of the 30.9M model, the 21.9M model, both ablations) are on the Hugging Face Hub: [auriclee/DinoRoll-JEPA](https://huggingface.co/auriclee/DinoRoll-JEPA).

```bash
cd ~/dinoroll_work/MINERVA && uv run hf download auriclee/DinoRoll-JEPA --local-dir ~/dinoroll_work/ckpt
uv run python <repo>/scripts/make_ensemble.py ~/dinoroll_work/ckpt/xs_x2 \
  ~/dinoroll_work/ckpt/xs_11m ~/dinoroll_work/ckpt/xs_11m_seed2
bash <repo>/scripts/eval.sh ~/dinoroll_work/ckpt/xs_x2 ~/dinoroll_work/eval/xs_x2
```

## Acknowledgements

Built on [LeRobot](https://github.com/huggingface/lerobot) through the [MINERVA](https://github.com/k1000dai/MINERVA) fork (Apache-2.0), whose LIBERO evaluation setup and task-ID conditioning we reuse. The latent rollout over action groups follows [Roll-JEPA](https://github.com/teee000/Roll-JEPA); no Roll-JEPA code is included. DINOv2 targets come from `facebook/dinov2-small`.

## Citation

```bibtex
@misc{dinoroll_jepa_2026,
  title        = {DinoRoll-JEPA: Latent Rollouts to Frozen DINOv2 Targets for Compact Robot Policies},
  author       = {AuricTW},
  year         = {2026},
  howpublished = {\url{https://github.com/AuricTW/DinoRoll-JEPA}}
}
```

## License

[Apache-2.0](LICENSE)
