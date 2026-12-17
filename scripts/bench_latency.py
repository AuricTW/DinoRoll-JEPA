"""Batch-1 latency of one action-chunk prediction (two 256x256 views -> 16x7 chunk).

usage: python scripts/bench_latency.py <policy_dir> [--device cuda|cpu] [--iters 200]
Measures the policy forward pass only (resize, crop, encoder, head), not the simulator.
"""

import argparse
import time

import torch

from lerobot.policies.litejepa.modeling_litejepa import LiteJEPAPolicy

ap = argparse.ArgumentParser()
ap.add_argument("policy")
ap.add_argument("--device", default="cuda")
ap.add_argument("--iters", type=int, default=200)
a = ap.parse_args()

pol = LiteJEPAPolicy.from_pretrained(a.policy).to(a.device).eval()
keys = sorted(pol.config.image_features)
batch = {k: torch.rand(1, 3, 256, 256, device=a.device) for k in keys}
batch["observation.state"] = torch.rand(1, pol.config.robot_state_feature.shape[0], device=a.device)
batch["task_index"] = torch.zeros(1, dtype=torch.long, device=a.device)
b = pol._prepare_batch(batch)
sync = torch.cuda.synchronize if a.device == "cuda" else (lambda: None)
with torch.no_grad():
    for _ in range(20):
        pol._chunk(b)
    sync()
    t0 = time.perf_counter()
    for _ in range(a.iters):
        pol._chunk(b)
    sync()
ms = (time.perf_counter() - t0) / a.iters * 1000
members = max(1, len(pol.config.ensemble_paths))
print(f"{a.policy}: {ms:.2f} ms per chunk on {a.device} ({members} model(s))")
