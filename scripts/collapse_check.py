"""Collapse check for a LiteJEPA checkpoint: statistics of the pooled visual latent over real frames.

usage: python collapse_check.py <ckpt_dir> <frames_dir> [n_frames]
Prints per-dimension std of the pooled latent (the self-target), its effective rank, and the
same statistics for the full token set, on random training frames (center crop, eval mode).
"""

import sys

import cv2
import numpy as np
import torch

from lerobot.policies.litejepa.modeling_litejepa import LiteJEPAPolicy

ck, fr = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 1024
policy = LiteJEPAPolicy.from_pretrained(ck).cuda().eval()
low = np.load(f"{fr}/lowdim.npz")
offs = [np.load(f"{fr}/jpg_{v}_off.npy") for v in range(2)]
bins = [np.memmap(f"{fr}/jpg_{v}.bin", dtype=np.uint8, mode="r") for v in range(2)]
rng = np.random.default_rng(0)
idx = rng.choice(len(low["state"]), n, replace=False)
crop = policy.config.image_crop_shape[0]


def img(v, i):
    im = cv2.imdecode(np.asarray(bins[v][offs[v][i] : offs[v][i + 1]]), cv2.IMREAD_COLOR)
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    o = (im.shape[0] - crop) // 2
    return im[o : o + crop, o : o + crop].transpose(2, 0, 1)


def erank(x):
    x = x - x.mean(0, keepdim=True)
    s = torch.linalg.svdvals(x.float())
    p = s / s.sum()
    return float(torch.exp(-(p * torch.log(p + 1e-12)).sum()))


lat, tok = [], []
with torch.no_grad():
    for b in range(0, n, 128):
        ii = idx[b : b + 128]
        ims = torch.from_numpy(np.stack([np.stack([img(0, i), img(1, i)]) for i in ii])).cuda().float() / 255
        t = policy.obs_encoder.encode_tokens(ims, torch.from_numpy(low["task_index"][ii]).cuda())
        lat.append(t.mean(2).flatten(1).cpu())
        tok.append(t.flatten(1).cpu())
lat, tok = torch.cat(lat), torch.cat(tok)
print(f"pooled latent: dim={lat.shape[1]} mean_std={lat.std(0).mean():.4f} min_std={lat.std(0).min():.4f} "
      f"erank={erank(lat):.1f}")
print(f"all tokens:    dim={tok.shape[1]} mean_std={tok.std(0).mean():.4f} erank={erank(tok):.1f}")
