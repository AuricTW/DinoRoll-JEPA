# Evaluation summaries

One JSON per evaluated checkpoint: success rate per suite, per-task success (tasks 0-9 in LIBERO's
order) and the four-suite average. 50 episodes per task, 2,000 rollouts per checkpoint.

| File | What it is | Params | Avg |
|---|---|---:|---:|
| `ENS_H11_s1s2_60k_raw.json` | **DinoRoll-JEPA-XS ×2**: output ensemble of XS seeds 1+2 | 22.8M | 97.30 |
| `A_dino_s1_60k_raw.json` | DinoRoll-JEPA, seed 1 | 30.9M | 97.10 |
| `A_dino_s2_60k_raw.json` | DinoRoll-JEPA, seed 2 | 30.9M | 96.70 |
| `A_dino_s3_60k_raw.json` | DinoRoll-JEPA, seed 3 | 30.9M | 95.45 |
| `ENS_A_s1s2_60k_raw.json` | DinoRoll-JEPA ×2: output ensemble of seeds 1+2 | 61.8M | 97.15 |
| `ENS_A_s1s2s3_60k_raw.json` | DinoRoll-JEPA ×3: output ensemble of seeds 1+2+3 | 92.7M | 96.75 |
| `H11_l3d256_60k_raw.json` | DinoRoll-JEPA-XS, seed 1 (ResNet-18 to layer3, width 256) | 11.4M | 95.50 |
| `H11_l3d256_s2_60k_raw.json` | DinoRoll-JEPA-XS, seed 2 | 11.4M | 94.00 |
| `S22_l3d384_60k_raw.json` | DinoRoll-JEPA-S, seed 1 (ResNet-18 to layer3, width 384) | 21.9M | 95.80 |
| `S22_l3d384_s2_60k_raw.json` | DinoRoll-JEPA-S, seed 2 | 21.9M | 95.80 |
| `S20_dino_d256_s1_60k_raw.json` | full ResNet-18, width 256 | 20.2M | 95.20 |
| `A2_r160_80k_raw.json` | main architecture at 160px crops, 80k steps | 30.9M | 95.40 |
| `A_dino_s1_60k_ema.json` | ablation: frozen DINOv2 target (EMA weights, seed 1) | 30.9M | 96.65 |
| `B_nojepa_s1_60k_ema.json` | ablation: no future prediction (EMA weights, seed 1) | 30.9M | 96.30 |
| `Cp_self_end_s1_60k_ema.json` | ablation: own-encoder target + t+16 action loss, Roll-JEPA style (EMA weights, seed 1) | 30.9M | 96.05 |

All runs use the final (60k or 80k) step. "raw" = final weights; "ema" = exponential moving average of the same run.
