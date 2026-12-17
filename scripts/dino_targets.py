"""Frozen DINOv2 ViT-S/14 targets from the pre-decoded 144px JPEG frames (upsampled to 224).

Writes OUT/feats.npy float16 (N, V, 5, 384) and OUT/future_idx.npy, OUT/future_valid.npy.
"""

import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel

FR, OUT = sys.argv[1], sys.argv[2]
H = int(os.environ.get("HORIZON", "16"))
os.makedirs(OUT, exist_ok=True)
low = np.load(f"{FR}/lowdim.npz")
ep_end = low["ep_end"]
n = len(ep_end)
fut = np.arange(n) + H
np.save(f"{OUT}/future_idx.npy", np.minimum(fut, ep_end))
np.save(f"{OUT}/future_valid.npy", fut <= ep_end)


class J(Dataset):
    def __init__(self):
        self.offs = [np.load(f"{FR}/jpg_{v}_off.npy") for v in range(2)]
        self.bins = None

    def __len__(self):
        return n

    def __getitem__(self, i):
        if self.bins is None:
            self.bins = [np.memmap(f"{FR}/jpg_{v}.bin", dtype=np.uint8, mode="r") for v in range(2)]
        ims = []
        for v in range(2):
            o = self.offs[v]
            im = cv2.imdecode(np.asarray(self.bins[v][o[i] : o[i + 1]]), cv2.IMREAD_COLOR)
            ims.append(cv2.cvtColor(im, cv2.COLOR_BGR2RGB).transpose(2, 0, 1))
        return torch.from_numpy(np.stack(ims)), i


model = AutoModel.from_pretrained("facebook/dinov2-small").cuda().eval().half()
mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)
feats = np.lib.format.open_memmap(f"{OUT}/feats.npy", mode="w+", dtype=np.float16, shape=(n, 2, 5, 384))
t0 = time.time()
with torch.no_grad():
    for k, (x, idx) in enumerate(DataLoader(J(), batch_size=512, num_workers=12, shuffle=False)):
        b = x.shape[0]
        img = x.cuda(non_blocking=True).flatten(0, 1).float() / 255.0
        img = F.interpolate(img, size=(224, 224), mode="bilinear", align_corners=False)
        hs = model(pixel_values=((img - mean) / std).half()).last_hidden_state
        cls = hs[:, :1]
        patches = hs[:, 1:].reshape(hs.shape[0], 16, 16, -1).permute(0, 3, 1, 2).float()
        pooled = F.adaptive_avg_pool2d(patches, 2).flatten(2).transpose(1, 2).half()
        out = torch.cat([cls, pooled], dim=1).reshape(b, 2, 5, -1)
        feats[idx.numpy()] = out.cpu().numpy()
        if k % 50 == 0:
            print(f"{(k + 1) * 512}/{n} {(k + 1) * 512 / (time.time() - t0):.0f}/s", flush=True)
feats.flush()
print("DONE", time.time() - t0, flush=True)
