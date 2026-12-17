# All evaluated runs

LIBERO four suites, 50 episodes per task (2,000 rollouts), LeRobot LIBERO environment, MuJoCo 3.3.2,
temporal ensembling 0.01, evaluation seed 1000. Training: lerobot/libero (1,693 demos), batch 128,
60k steps, 128×128 crops of 144×144 frames unless noted. "raw" = final weights; "EMA" = exponential
moving average (0.9995) of the same run. Per-task numbers are in [eval/](eval/).

## Main model (frozen DINOv2 target, 30.9M)

| Run | Weights | Spatial | Object | Goal | Long | Avg |
|---|---|---:|---:|---:|---:|---:|
| seed 1 | raw | 97.8 | 100.0 | 98.6 | 92.0 | **97.10** |
| seed 1 | EMA | 97.8 | 100.0 | 98.2 | 90.6 | 96.65 |
| seed 2 | raw | 97.6 | 99.4 | 99.6 | 90.2 | 96.70 |
| seed 3 | raw | 97.6 | 99.4 | 96.0 | 88.8 | 95.45 |
| ensemble seeds 1+2 (61.8M) | raw | 98.6 | 99.4 | 98.0 | 92.6 | **97.15** |
| ensemble seeds 1+2+3 (92.7M) | raw | 98.2 | 99.6 | 96.8 | 92.4 | 96.75 |

## Future-prediction objective (seed 1, EMA)

| Objective | Spatial | Object | Goal | Long | Avg | Effective rank (pooled latent, step 40k) |
|---|---:|---:|---:|---:|---:|---:|
| none | 98.6 | 98.8 | 97.4 | 90.4 | 96.30 | 154.4 |
| own encoder at t+16 + t+16 action loss (Roll-JEPA style) | 97.8 | 99.6 | 97.2 | 89.6 | 96.05 | 48.9 |
| frozen DINOv2 at t+16 | 97.8 | 100.0 | 98.2 | 90.6 | 96.65 | 343.0 |

Pooled-latent per-dimension std at step 40k: 0.568 (none), 0.054 (own encoder), 0.657 (DINOv2).
The first Roll-JEPA-style run without the t+16 action loss collapsed (future loss ~1e-3 within 6k steps) and was stopped.

## Smaller models (frozen DINOv2 target, raw)

| Model | Params | Seed | Spatial | Object | Goal | Long | Avg |
|---|---:|---:|---:|---:|---:|---:|---:|
| XS ×2: output ensemble of XS seeds 1+2 | 22.8M | 1+2 | 98.8 | 99.6 | 97.8 | 93.0 | **97.30** |
| S: ResNet-18 to layer3, width 384 | 21.9M | 1 | 97.8 | 99.6 | 98.0 | 87.8 | 95.80 |
| S | 21.9M | 2 | 98.8 | 99.0 | 96.8 | 88.6 | 95.80 |
| ResNet-18 full, width 256 | 20.2M | 1 | 97.6 | 100.0 | 96.2 | 87.0 | 95.20 |
| XS: ResNet-18 to layer3, width 256 | 11.4M | 1 | 96.8 | 98.6 | 96.8 | 89.8 | 95.50 |
| XS | 11.4M | 2 | 96.6 | 98.0 | 95.8 | 85.6 | 94.00 |

## Resolution / length variant

| Run | Params | Steps | Res | Spatial | Object | Goal | Long | Avg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| main architecture, 176→160 crops | 30.9M | 80k | 160 | 97.4 | 99.4 | 96.0 | 88.8 | 95.40 |

## Pipeline check

MINERVA-1M released checkpoint in our evaluation pipeline (10 episodes/task): Object 100.0 (paper 99.8), Long 92.0 (paper 92.8).

## Long-suite per-task success, main model seed 1 EMA

[98, 98, 94, 98, 82, 96, 82, 98, 74, 86] (tasks 0-9 of libero_10)
