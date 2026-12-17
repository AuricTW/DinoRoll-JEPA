"""Fast LiteJEPA trainer over pre-decoded JPEG frames (see prep_frames.py).

Saves checkpoints in LeRobot policy format (config + weights + pre/post processors) so that
`lerobot-eval --policy.path=<ckpt>` evaluates them directly.
"""

import argparse
import copy
import json
import math
import os
import time

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from lerobot.configs.types import FeatureType
from lerobot.datasets import LeRobotDatasetMetadata
from lerobot.utils.feature_utils import dataset_to_policy_features
from lerobot.policies.litejepa.configuration_litejepa import LiteJEPAConfig
from lerobot.policies.litejepa.modeling_litejepa import LiteJEPAPolicy
from lerobot.policies.litejepa.processor_litejepa import make_litejepa_pre_post_processors

REV = "a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4"
KEYS = ["observation.images.image", "observation.images.image2"]

p = argparse.ArgumentParser()
p.add_argument("--root", required=True)
p.add_argument("--frames", required=True)
p.add_argument("--out", required=True)
p.add_argument("--steps", type=int, default=60000)
p.add_argument("--batch", type=int, default=128)
p.add_argument("--seed", type=int, default=1)
p.add_argument("--workers", type=int, default=10)
p.add_argument("--save", type=str, default="")  # comma-separated steps to save (plus final)
p.add_argument("--ema", type=float, default=0.9995)
p.add_argument("--crop", type=int, default=128)
p.add_argument("--resize", type=int, default=144)
p.add_argument("--cfg", type=str, default="{}")  # JSON overrides for LiteJEPAConfig
p.add_argument("--compile", action="store_true")
p.add_argument("--max_minutes", type=float, default=0)
args = p.parse_args()

torch.manual_seed(args.seed)
np.random.seed(args.seed)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True


class FrameDataset(Dataset):
    def __init__(self, frames_dir, horizon, drop_last, crop, train=True, future_images=False):
        self.future_images = future_images
        low = np.load(f"{frames_dir}/lowdim.npz")
        self.state = low["state"]
        self.action = low["action"]
        self.task = low["task_index"]
        self.ts = low["timestamp"]
        self.ep_end = low["ep_end"]
        self.frame_index = low["frame_index"]
        n = len(self.state)
        idx = np.arange(n)
        self.anchors = idx[idx + drop_last <= self.ep_end]  # same rule as EpisodeAwareSampler
        self.horizon = horizon
        self.crop = crop
        self.train = train
        self.frames_dir = frames_dir
        self.offs = [np.load(f"{frames_dir}/jpg_{v}_off.npy") for v in range(len(KEYS))]
        self.bins = None

    def __len__(self):
        return len(self.anchors)

    def _img(self, v, i):
        if self.bins is None:
            self.bins = [np.memmap(f"{self.frames_dir}/jpg_{v}.bin", dtype=np.uint8, mode="r") for v in range(len(KEYS))]
        o = self.offs[v]
        im = cv2.imdecode(np.asarray(self.bins[v][o[i] : o[i + 1]]), cv2.IMREAD_COLOR)
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        h, w = im.shape[:2]
        c = self.crop
        if self.train:
            y, x = np.random.randint(0, h - c + 1), np.random.randint(0, w - c + 1)
        else:
            y, x = (h - c) // 2, (w - c) // 2
        return np.ascontiguousarray(im[y : y + c, x : x + c].transpose(2, 0, 1))

    def __getitem__(self, k):
        i = int(self.anchors[k])
        steps = i + np.arange(self.horizon)
        pad = steps > self.ep_end[i]
        steps = np.minimum(steps, self.ep_end[i])
        out = {}
        if self.future_images:
            j = min(i + self.horizon, int(self.ep_end[i]))
            out["future_images"] = torch.from_numpy(np.stack([self._img(0, j), self._img(1, j)]))
            out["future_valid"] = torch.tensor(bool(i + self.horizon <= self.ep_end[i]))
            fsteps = j + np.arange(self.horizon)
            out["future_action_is_pad"] = torch.from_numpy(fsteps > self.ep_end[i])
            out["future_action"] = torch.from_numpy(self.action[np.minimum(fsteps, self.ep_end[i])])
            out["future_state"] = torch.from_numpy(self.state[j])
        return out | {
            KEYS[0]: torch.from_numpy(self._img(0, i)),
            KEYS[1]: torch.from_numpy(self._img(1, i)),
            "observation.state": torch.from_numpy(self.state[i]),
            "action": torch.from_numpy(self.action[steps]),
            "action_is_pad": torch.from_numpy(pad),
            "task_index": torch.tensor(self.task[i]),
            "index": torch.tensor(i),
            "timestamp": torch.tensor(self.ts[i]),
        }


def main():
    os.makedirs(args.out, exist_ok=True)
    meta = LeRobotDatasetMetadata("lerobot/libero", root=args.root, revision=REV)
    features = dataset_to_policy_features(meta.features)
    output_features = {k: ft for k, ft in features.items() if ft.type is FeatureType.ACTION}
    input_features = {k: ft for k, ft in features.items() if k not in output_features}
    overrides = json.loads(args.cfg)
    cfg = LiteJEPAConfig(
        input_features=input_features,
        output_features=output_features,
        image_resize_shape=(args.resize, args.resize),
        image_crop_shape=(args.crop, args.crop),
        **overrides,
    )
    cfg.device = "cuda"
    policy = LiteJEPAPolicy(cfg, dataset_meta=meta).cuda()
    policy.obs_encoder.vision.to(memory_format=torch.channels_last)
    preprocessor, postprocessor = make_litejepa_pre_post_processors(cfg, dataset_stats=meta.stats, dataset_meta=meta)
    n_inf = policy.inference_parameter_count()
    n_all = sum(p.numel() for p in policy.parameters())
    print(f"params inference={n_inf / 1e6:.2f}M total={n_all / 1e6:.2f}M", flush=True)

    ds = FrameDataset(args.frames, cfg.horizon, cfg.drop_n_last_frames, args.crop,
                      future_images=(cfg.future_target == "self" and cfg.future_weight > 0))
    loader = DataLoader(
        ds,
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=True,
        prefetch_factor=4,
    )
    groups = policy.get_optim_params()
    opt = torch.optim.AdamW(groups, betas=cfg.optimizer_betas, eps=cfg.optimizer_eps, weight_decay=cfg.optimizer_weight_decay)
    base_lrs = [g["lr"] for g in opt.param_groups]
    warm = cfg.scheduler_warmup_steps

    def lr_scale(s):
        if s < warm:
            return s / warm
        prog = (s - warm) / max(1, args.steps - warm)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog))

    ema = copy.deepcopy(policy).eval() if args.ema > 0 else None
    if ema is not None:
        for q in ema.parameters():
            q.requires_grad_(False)
    model = torch.compile(policy) if args.compile else policy
    save_steps = {int(s) for s in args.save.split(",") if s} | {args.steps}

    def save(tag, module):
        d = os.path.join(args.out, tag)
        module.save_pretrained(d)
        preprocessor.save_pretrained(d)
        postprocessor.save_pretrained(d)

    step = 0
    t0 = time.time()
    tlog = time.time()
    agg = {}
    policy.train()
    done = False
    while not done:
        for batch in loader:
            batch = {k: (v.cuda(non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
            for k in KEYS:
                batch[k] = batch[k].float().div_(255.0)
            keep = ("action", "action_is_pad", "task_index")
            stash = {k: batch.pop(k) for k in list(batch) if not k.startswith("observation.") and k not in keep}
            if "future_images" in stash:
                stash["future_images"] = stash["future_images"].float().div_(255.0)
            batch = preprocessor(batch)
            if "future_action" in stash:
                fb = preprocessor({
                    KEYS[0]: stash["future_images"][:, 0],
                    KEYS[1]: stash["future_images"][:, 1],
                    "observation.state": stash.pop("future_state"),
                    "action": stash.pop("future_action"),
                    "action_is_pad": stash.pop("future_action_is_pad"),
                    "task_index": batch["task_index"],
                })
                stash["future_state"] = fb["observation.state"]
                stash["future_action"] = fb["action"]
                stash["future_action_is_pad"] = fb["action_is_pad"]
            batch.update(stash)
            for g, b in zip(opt.param_groups, base_lrs):
                g["lr"] = b * lr_scale(step)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, logs = model(batch) if not args.compile else (policy.forward(batch))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.optimizer_grad_clip_norm)
            opt.step()
            if ema is not None:
                with torch.no_grad():
                    d = min(args.ema, (1 + step) / (10 + step))
                    for pe, pp in zip(ema.parameters(), policy.parameters()):
                        pe.lerp_(pp, 1 - d)
                    for be, bp in zip(ema.buffers(), policy.buffers()):
                        be.copy_(bp)
            step += 1
            for k, v in logs.items():
                agg[k] = agg.get(k, 0.0) + v
            agg["gn"] = agg.get("gn", 0.0) + float(gn)
            agg["n"] = agg.get("n", 0) + 1
            if step % 500 == 0:
                n = agg.pop("n")
                msg = " ".join(f"{k}={v / n:.4f}" for k, v in agg.items())
                rate = 500 / (time.time() - tlog)
                eta = (args.steps - step) / max(rate, 1e-6) / 60
                print(f"step {step} {msg} {rate:.1f} it/s eta {eta:.0f}m", flush=True)
                agg, tlog = {}, time.time()
            if step in save_steps:
                save(f"step{step:06d}", policy)
                if ema is not None:
                    save(f"step{step:06d}_ema", ema)
                print(f"saved step {step}", flush=True)
            if step >= args.steps or (args.max_minutes and (time.time() - t0) / 60 > args.max_minutes):
                done = True
                break
    if step not in save_steps:
        save(f"step{step:06d}", policy)
        if ema is not None:
            save(f"step{step:06d}_ema", ema)
    print(f"DONE steps={step} minutes={(time.time() - t0) / 60:.1f}", flush=True)


if __name__ == "__main__":
    main()
