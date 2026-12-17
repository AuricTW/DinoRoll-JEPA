#!/usr/bin/env python
"""LiteJEPA policy.

Inference path: two camera views -> ImageNet ResNet-18 (task/view FiLM after layer3 and layer4)
-> layer3+layer4 spatial tokens -> per-view learned-query resampler -> cross-attention action
transformer (AdaLN-Zero conditioned on task + pooled vision + proprio) -> 16-step action chunk
(L1 regression), executed with ACT-style temporal ensembling.

Training-only: a recurrent predictor rolls the pooled visual latent forward over four groups of
four expert actions and regresses a frozen DINOv2 feature of the observation 16 steps ahead.
"""

import os
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812
import torchvision
from torch import Tensor

from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE

from ..act.modeling_act import ACTTemporalEnsembler
from ..pretrained import PreTrainedPolicy
from ..utils import populate_queues
from .configuration_litejepa import LiteJEPAConfig

TASK_INDEX = "task_index"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def modulate(x: Tensor, shift: Tensor, scale: Tensor) -> Tensor:
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class Mlp(nn.Module):
    def __init__(self, dim: int, hidden: int, dropout: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(self.drop(F.gelu(self.fc1(x))))


class FiLM(nn.Module):
    def __init__(self, cond_dim: int, channels: int):
        super().__init__()
        self.proj = nn.Linear(cond_dim, 2 * channels)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        scale, shift = self.proj(cond).chunk(2, dim=-1)
        return x * (1 + scale[..., None, None]) + shift[..., None, None]


class ResamplerBlock(nn.Module):
    """Perceiver-style block: queries cross-attend to tokens, then self-attend, then MLP."""

    def __init__(self, dim: int, heads: int, mlp_ratio: float, dropout: float):
        super().__init__()
        self.nq = nn.LayerNorm(dim)
        self.nkv = nn.LayerNorm(dim)
        self.cross = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.ns = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.nm = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio), dropout)

    def forward(self, q: Tensor, kv: Tensor) -> Tensor:
        kvn = self.nkv(kv)
        q = q + self.cross(self.nq(q), kvn, kvn, need_weights=False)[0]
        h = self.ns(q)
        q = q + self.self_attn(h, h, h, need_weights=False)[0]
        return q + self.mlp(self.nm(q))


class ResNetTokenEncoder(nn.Module):
    def __init__(self, config: LiteJEPAConfig):
        super().__init__()
        dim = config.dim
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if config.pretrained_backbone else None
        r = torchvision.models.resnet18(weights=weights)
        self.use_layer4 = config.use_layer4
        modules = {
            "stem": nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool),
            "layer1": r.layer1,
            "layer2": r.layer2,
            "layer3": r.layer3,
        }
        if self.use_layer4:
            modules["layer4"] = r.layer4
        self.backbone = nn.ModuleDict(modules)
        self.task_film = config.task_film
        if config.task_film:
            self.film3 = FiLM(dim, 256)
            if self.use_layer4:
                self.film4 = FiLM(dim, 512)
        crop = config.image_crop_shape or config.image_resize_shape
        h3, w3 = crop[0] // 16, crop[1] // 16
        h4, w4 = crop[0] // 32, crop[1] // 32
        self.proj3 = nn.Linear(256, dim)
        self.pos3 = nn.Parameter(torch.zeros(1, h3 * w3, dim))
        if self.use_layer4:
            self.proj4 = nn.Linear(512, dim)
            self.pos4 = nn.Parameter(torch.zeros(1, h4 * w4, dim))
            nn.init.trunc_normal_(self.pos4, std=0.02)
        self.queries = nn.Parameter(torch.zeros(1, config.tokens_per_view, dim))
        for p in (self.pos3, self.queries):
            nn.init.trunc_normal_(p, std=0.02)
        self.blocks = nn.ModuleList(
            [
                ResamplerBlock(dim, config.num_heads, config.mlp_ratio, config.dropout)
                for _ in range(config.resampler_layers)
            ]
        )
        self.out_norm = nn.LayerNorm(dim)

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        bb = self.backbone
        x = bb["stem"](x)
        x = bb["layer1"](x)
        x = bb["layer2"](x)
        x = bb["layer3"](x)
        if self.task_film:
            x = self.film3(x, cond)
        f3 = x
        t3 = self.proj3(f3.flatten(2).transpose(1, 2)) + self.pos3
        if self.use_layer4:
            x = bb["layer4"](x)
            if self.task_film:
                x = self.film4(x, cond)
            t4 = self.proj4(x.flatten(2).transpose(1, 2)) + self.pos4
            kv = torch.cat([t3, t4], dim=1) + cond[:, None]
        else:
            kv = t3 + cond[:, None]
        q = self.queries.expand(x.shape[0], -1, -1) + cond[:, None]
        for blk in self.blocks:
            q = blk(q, kv)
        return self.out_norm(q)


class ObservationEncoder(nn.Module):
    def __init__(self, config: LiteJEPAConfig):
        super().__init__()
        self.config = config
        dim = config.dim
        self.num_views = len(config.image_features)
        self.task_embedding = nn.Embedding(config.num_tasks, dim)
        self.view_embedding = nn.Embedding(self.num_views, dim)
        nn.init.normal_(self.task_embedding.weight, std=0.02)
        nn.init.normal_(self.view_embedding.weight, std=0.02)
        self.vision = ResNetTokenEncoder(config)
        state_dim = config.robot_state_feature.shape[0] * config.n_obs_steps
        self.state_mlp = nn.Sequential(nn.Linear(state_dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.cond_mlp = nn.Sequential(nn.Linear(3 * dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.register_buffer("img_mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("img_std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        self.resize = (
            torchvision.transforms.Resize(
                size=config.image_resize_shape,
                interpolation=torchvision.transforms.InterpolationMode.BILINEAR,
                antialias=True,
            )
            if config.image_resize_shape is not None
            else None
        )
        if config.image_crop_shape is not None:
            self.center_crop = torchvision.transforms.CenterCrop(config.image_crop_shape)
            self.random_crop = (
                torchvision.transforms.RandomCrop(config.image_crop_shape)
                if config.image_crop_is_random
                else self.center_crop
            )
        else:
            self.center_crop = self.random_crop = None

    def _preprocess(self, images: Tensor) -> Tensor:
        crop = self.config.image_crop_shape
        already_cropped = crop is not None and tuple(images.shape[-2:]) == tuple(crop)
        if not already_cropped:  # evaluation path: raw env frames -> resize -> crop
            if self.resize is not None and tuple(images.shape[-2:]) != tuple(self.config.image_resize_shape):
                images = self.resize(images)
            if self.center_crop is not None:
                images = self.random_crop(images) if self.training else self.center_crop(images)
        return (images - self.img_mean) / self.img_std

    def encode_tokens(self, images: Tensor, task_index: Tensor) -> Tensor:
        """images: (b, v, c, h, w) in [0, 1] -> tokens (b, v, k, d)."""
        b, v = images.shape[:2]
        x = self._preprocess(images.flatten(0, 1).float())
        x = x.contiguous(memory_format=torch.channels_last)
        task = self.task_embedding(task_index)
        view = self.view_embedding(torch.arange(v, device=x.device))
        cond_v = (task[:, None] + view[None]).flatten(0, 1)
        tokens = self.vision(x, cond_v)
        return tokens.reshape(b, v, tokens.shape[1], tokens.shape[2])

    def forward(self, batch: dict[str, Tensor], task_index: Tensor):
        images = batch[OBS_IMAGES]
        if images.dim() == 6:  # (b, s, n, c, h, w): visual input uses the latest step only
            images = images[:, -1]
        tokens = self.encode_tokens(images, task_index)
        ctx, cond = self.context(tokens, batch[OBS_STATE], task_index)
        return ctx, cond, tokens

    def context(self, tokens: Tensor, state: Tensor, task_index: Tensor):
        task = self.task_embedding(task_index)
        if state.dim() == 3:
            state = state.flatten(1)
        st = self.state_mlp(state)
        flat = tokens.flatten(1, 2)
        ctx = torch.cat([flat, st[:, None], task[:, None]], dim=1)
        cond = self.cond_mlp(torch.cat([flat.mean(1), st, task], dim=-1))
        return ctx, cond


class HeadBlock(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float, dropout: float):
        super().__init__()
        self.n1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.self_attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.n2 = nn.LayerNorm(dim)
        self.nctx = nn.LayerNorm(dim)
        self.cross = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.n3 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = Mlp(dim, int(dim * mlp_ratio), dropout)
        self.ada = nn.Linear(dim, 6 * dim)
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)

    def forward(self, x: Tensor, ctx: Tensor, cond: Tensor) -> Tensor:
        sh1, sc1, g1, sh2, sc2, g2 = self.ada(F.silu(cond)).chunk(6, dim=-1)
        h = modulate(self.n1(x), sh1, sc1)
        x = x + g1.unsqueeze(1) * self.self_attn(h, h, h, need_weights=False)[0]
        c = self.nctx(ctx)
        x = x + self.cross(self.n2(x), c, c, need_weights=False)[0]
        h = modulate(self.n3(x), sh2, sc2)
        return x + g2.unsqueeze(1) * self.mlp(h)


class ActionHead(nn.Module):
    def __init__(self, config: LiteJEPAConfig, action_dim: int):
        super().__init__()
        dim = config.dim
        self.queries = nn.Parameter(torch.zeros(1, config.horizon, dim))
        nn.init.trunc_normal_(self.queries, std=0.02)
        self.blocks = nn.ModuleList(
            [HeadBlock(dim, config.num_heads, config.mlp_ratio, config.dropout) for _ in range(config.num_layers)]
        )
        self.final_norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.final_ada = nn.Linear(dim, 2 * dim)
        nn.init.zeros_(self.final_ada.weight)
        nn.init.zeros_(self.final_ada.bias)
        self.out = nn.Linear(dim, action_dim)

    def forward(self, ctx: Tensor, cond: Tensor) -> Tensor:
        x = self.queries.expand(ctx.shape[0], -1, -1)
        for blk in self.blocks:
            x = blk(x, ctx, cond)
        sh, sc = self.final_ada(F.silu(cond)).chunk(2, dim=-1)
        return self.out(modulate(self.final_norm(x), sh, sc))


class FuturePredictor(nn.Module):
    """Roll-style recurrent latent rollout: one residual MLP update per group of expert actions."""

    def __init__(self, config: LiteJEPAConfig, num_views: int, action_dim: int, out_dim: int):
        super().__init__()
        hid = config.future_hidden
        self.steps = config.future_steps
        self.group = config.horizon // config.future_steps
        self.inp = nn.Sequential(nn.LayerNorm(num_views * config.dim), nn.Linear(num_views * config.dim, hid))
        self.act = nn.Linear(self.group * action_dim, hid)
        self.step = nn.Sequential(nn.LayerNorm(2 * hid), nn.Linear(2 * hid, hid), nn.GELU(), nn.Linear(hid, hid))
        self.out = nn.Sequential(
            nn.LayerNorm(hid), nn.Linear(hid, out_dim)
        )

    def forward(self, latent: Tensor, actions: Tensor) -> Tensor:
        s = self.inp(latent)
        groups = actions.reshape(actions.shape[0], self.steps, -1)
        for i in range(self.steps):
            s = s + self.step(torch.cat([s, self.act(groups[:, i])], dim=-1))
        return self.out(s)


class LiteJEPAPolicy(PreTrainedPolicy):
    config_class = LiteJEPAConfig
    name = "litejepa"

    def __init__(self, config: LiteJEPAConfig, **kwargs):
        super().__init__(config)
        config.validate_features()
        self.config = config
        dataset_meta = kwargs.get("dataset_meta")
        if dataset_meta is not None and getattr(dataset_meta, "tasks", None) is not None:
            config.task_to_index = {
                str(name): int(row.task_index) for name, row in dataset_meta.tasks.iterrows()
            }
        action_dim = config.action_feature.shape[0]
        self.obs_encoder = ObservationEncoder(config)
        self.head = ActionHead(config, action_dim)
        n_views = len(config.image_features)
        use_future = config.future_weight > 0 and (config.future_target == "self" or bool(config.future_feat_dir))
        out_dim = n_views * config.dim if config.future_target == "self" else n_views * config.future_tokens * config.future_dim
        self.future = FuturePredictor(config, n_views, action_dim, out_dim) if use_future else None
        self.progress_head = (
            nn.Sequential(nn.Linear(config.dim, 64), nn.SiLU(), nn.Linear(64, 1))
            if config.progress_aux_weight > 0
            else None
        )
        self._future_store = None
        self.reset()

    # ----- parameter groups -----
    def get_optim_params(self):
        backbone = list(self.obs_encoder.vision.backbone.parameters())
        backbone_ids = {id(p) for p in backbone}
        rest = [p for p in self.parameters() if id(p) not in backbone_ids]
        return [
            {"params": backbone, "lr": self.config.optimizer_backbone_lr},
            {"params": rest, "lr": self.config.optimizer_lr},
        ]

    def inference_parameter_count(self) -> int:
        n = sum(p.numel() for p in self.obs_encoder.parameters()) + sum(p.numel() for p in self.head.parameters())
        return n

    def reset(self):
        self._queues = {
            OBS_STATE: deque(maxlen=self.config.n_obs_steps),
            OBS_IMAGES: deque(maxlen=self.config.n_obs_steps),
            ACTION: deque(maxlen=self.config.n_action_steps),
        }
        self._ensembler = (
            ACTTemporalEnsembler(self.config.temporal_ensemble_coeff, self.config.horizon - self.config.n_obs_steps + 1)
            if self.config.temporal_ensemble_coeff is not None
            else None
        )

    def _prepare_batch(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        batch = dict(batch)
        keys = sorted(self.config.image_features.keys())
        batch[OBS_IMAGES] = torch.stack([batch[k] for k in keys], dim=-4)
        return batch

    def _task_index(self, batch: dict[str, Tensor]) -> Tensor:
        t = batch[TASK_INDEX]
        if not isinstance(t, Tensor):
            t = torch.as_tensor(t)
        return t.reshape(-1).long().to(next(self.parameters()).device)

    def _chunk(self, batch: dict[str, Tensor]) -> Tensor:
        if self.config.ensemble_paths:
            if not hasattr(self, "_members"):
                self._members = []  # kept outside the module tree
                for path in self.config.ensemble_paths:
                    m = LiteJEPAPolicy.from_pretrained(path)
                    m.eval()
                    self._members.append(m)
            dev = next(self.parameters()).device
            outs = []
            for m in self._members:
                if next(m.parameters()).device != dev:
                    m.to(dev)
                outs.append(m._chunk(batch))
            return torch.stack(outs).mean(0)
        ctx, cond, _ = self.obs_encoder(batch, self._task_index(batch))
        return self.head(ctx, cond)

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Tensor], **kwargs) -> Tensor:
        self.eval()
        stacked = dict(batch)
        for k in stacked:
            if k in self._queues and len(self._queues[k]) > 0:
                stacked[k] = torch.stack(list(self._queues[k]), dim=1)
        chunk = self._chunk(stacked)
        start = self.config.n_obs_steps - 1
        return chunk[:, start:]

    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor], **kwargs) -> Tensor:
        if ACTION in batch:
            batch = dict(batch)
            batch.pop(ACTION)
        batch = self._prepare_batch(batch)
        self._queues = populate_queues(self._queues, batch)
        if self._ensembler is not None:
            return self._ensembler.update(self.predict_action_chunk(batch))
        if len(self._queues[ACTION]) == 0:
            actions = self.predict_action_chunk(batch)[:, : self.config.n_action_steps]
            self._queues[ACTION].extend(actions.transpose(0, 1))
        return self._queues[ACTION].popleft()

    # ----- training -----
    def _load_future_store(self):
        if self._future_store is None:
            d = self.config.future_feat_dir
            self._future_store = {
                "feats": np.load(os.path.join(d, "feats.npy"), mmap_mode="r"),
                "future_idx": np.load(os.path.join(d, "future_idx.npy")),
                "valid": np.load(os.path.join(d, "future_valid.npy")),
            }
        return self._future_store

    def _action_loss(self, pred: Tensor, target: Tensor, is_pad: Tensor | None, task_index: Tensor) -> Tensor:
        loss = F.l1_loss(pred.float(), target.float(), reduction="none")
        if self.config.upweight_factor != 1.0 and self.config.upweight_task_indices:
            up = torch.tensor(self.config.upweight_task_indices, device=task_index.device)
            w = torch.where(torch.isin(task_index, up), self.config.upweight_factor, 1.0).float()
            loss = loss * w.view(-1, 1, 1)
        if self.config.do_mask_loss_for_padding and is_pad is not None:
            mask = (~is_pad.bool()).unsqueeze(-1).float()
            return (loss * mask).sum() / (mask.sum() * loss.shape[-1]).clamp_min(1)
        return loss.mean()

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict | None]:
        batch = self._prepare_batch(batch)
        task_index = self._task_index(batch)
        ctx, cond, tokens = self.obs_encoder(batch, task_index)
        pred = self.head(ctx, cond)
        target = batch[ACTION]
        act_loss = self._action_loss(pred, target, batch.get("action_is_pad"), task_index)
        total = act_loss
        logs = {"l1": act_loss.item()}

        if self.future is not None and self.config.future_target == "self" and "future_images" in batch:
            ftok = self.obs_encoder.encode_tokens(batch["future_images"], task_index)
            tgt = ftok.mean(2).flatten(1).float()
            valid = batch["future_valid"].reshape(-1).to(pred.device)
            fpred = self.future(tokens.mean(2).flatten(1), target).float()
            per = ((fpred - tgt) ** 2).mean(-1)
            fut_loss = (per * valid.float()).sum() / valid.float().sum().clamp_min(1)
            total = total + self.config.future_weight * fut_loss
            logs["future"] = fut_loss.item()
            if self.config.endpoint_action_weight > 0 and "future_action" in batch:
                fctx, fcond = self.obs_encoder.context(ftok, batch["future_state"], task_index)
                fpad = batch["future_action_is_pad"].bool() | (~valid.bool())[:, None]
                end_loss = self._action_loss(self.head(fctx, fcond), batch["future_action"], fpad, task_index)
                total = total + self.config.endpoint_action_weight * end_loss
                logs["l1_end"] = end_loss.item()
        elif self.future is not None and "index" in batch:
            store = self._load_future_store()
            idx = batch["index"].reshape(-1).long().cpu().numpy()
            fidx = store["future_idx"][idx]
            valid = torch.from_numpy(store["valid"][idx]).to(pred.device)
            order = np.argsort(fidx)
            rows = np.empty((len(fidx),) + store["feats"].shape[1:], dtype=np.float16)
            rows[order] = store["feats"][fidx[order]]
            tgt = torch.from_numpy(rows).to(pred.device, non_blocking=True).float()
            tgt = F.layer_norm(tgt, tgt.shape[-1:]).flatten(1)
            latent = tokens.mean(2).flatten(1)
            fpred = self.future(latent, target).float()
            per = ((fpred - tgt) ** 2).mean(-1)
            fut_loss = (per * valid.float()).sum() / valid.float().sum().clamp_min(1)
            total = total + self.config.future_weight * fut_loss
            logs["future"] = fut_loss.item()

        if self.progress_head is not None and "timestamp" in batch:
            tgt_t = batch["timestamp"].reshape(-1).float() / 10.0
            aux = F.mse_loss(self.progress_head(cond).reshape(-1).float(), tgt_t)
            total = total + self.config.progress_aux_weight * aux
            logs["progress"] = aux.item()
        return total, logs
