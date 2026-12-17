# Baseline numbers (checked 2026-12-16)

LIBERO four suites, success rate %. Spatial / Object / Goal / Long / Average.

## JEPA-class policies

| Method | Params | Conditioning | Spatial | Object | Goal | Long | Avg | Source |
|---|---|---|---|---|---|---|---|---|
| Roll-JEPA | 19.88M (inference) | task ID | 98.6 | 98.6 | 97.6 | 92.0 | 96.70 | github.com/teee000/Roll-JEPA README (single seed, best of epochs 36/40/44) |
| JEPA-WAM (standalone) | 0.5B backbone (excl. action expert) | language | 95.6 | 99.4 | 97.2 | 94.6 | 96.7 | arXiv 2608.09381 Table 1 |
| JEPA-WAM + π0.5 | 3B backbone | language | 99.0 | 98.0 | 97.6 | 96.4 | 97.8 | arXiv 2608.09381 Table 1 |
| DINO-WAM | 0.4B (346.1M trainable, Table 5) | language | 98.0 | 99.6 | 97.4 | 95.4 | 97.6 | arXiv 2611.41489 Table 1 (50 rollouts/task) |
| VLA-JEPA | ~2B (not stated in own paper) | language | 96.2 | 99.6 | 97.2 | 95.8 | 97.2 | arXiv 2602.10098 Table 1 (50 episodes/task) |
| V-JEPA Policy (from scratch) | 0.9B | language | 97.2 | 98.0 | 97.0 | 96.8 | 97.3 | arXiv 2609.37250 Table 1 |
| V-JEPA Policy (pretrained predictor) | 0.9B | language | 98.0 | 99.2 | 98.8 | 98.8 | 98.7 | arXiv 2609.37250 Table 1 |

Notes: DINO-WAM Table 10 three-seed mean is 97.1±0.5 (read via summary tool only). Parameter counts for the same paper differ between other papers' tables; authors' own counts are used here.

## Lightweight policies without a VLM

| Method | Params | Conditioning | Spatial | Object | Goal | Long | Avg | Source |
|---|---|---|---|---|---|---|---|---|
| MINERVA-1M | 0.99M | task ID | 97.0 | 99.8 | 97.4 | 92.8 | 96.75 | arXiv 2609.03715 Table I |
| MINERVA-10M | 9.66M | task ID | 98.4 | 99.0 | 98.4 | 94.0 | 97.45 | arXiv 2609.03715 Table I |
| STAR-5M | 4.96M | task index | – | – | – | – | 97.80 | arXiv 2612.23995 Table 1 ("Std." column) |
| CoRP | 48.9M | language | 98.2 | 99.4 | 95.8 | 94.4 | 97.0 | arXiv 2610.08183 Table 1 |
| CoRP L=3 | 63M | language | 98.2 | 99.6 | 98.8 | 97.0 | 98.4 | arXiv 2610.08183 Table 1 |

## Pipeline check on our host

MINERVA-1M released checkpoint, our evaluation pipeline (MuJoCo 3.3.2, TE 0.01, 10 episodes/task):
Object 100.0 (paper 99.8), Long 92.0 (paper 92.8).
