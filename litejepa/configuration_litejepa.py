#!/usr/bin/env python
"""LiteJEPA configuration.

A compact task-ID-conditioned LIBERO policy: pretrained ResNet-18 spatial tokens, a per-view
token resampler, a cross-attention action transformer with L1 chunk regression, and a
training-only recurrent latent-rollout predictor whose target is a frozen DINOv2 feature of the
observation 16 steps ahead (dropped at inference).
"""

from dataclasses import dataclass, field

from lerobot.configs import NormalizationMode, PreTrainedConfig
from lerobot.optim import AdamWConfig
from lerobot.optim.schedulers import CosineAnnealingWithWarmupSchedulerConfig


@PreTrainedConfig.register_subclass("litejepa")
@dataclass
class LiteJEPAConfig(PreTrainedConfig):
    n_obs_steps: int = 1
    horizon: int = 16
    n_action_steps: int = 1
    # ACT-style temporal ensembling at inference (replan every step).
    temporal_ensemble_coeff: float | None = 0.01

    # Task conditioning
    num_tasks: int = 40
    task_to_index: dict[str, int] | None = None
    upweight_task_indices: tuple[int, ...] = ()
    upweight_factor: float = 1.0
    progress_aux_weight: float = 0.0

    # Vision
    pretrained_backbone: bool = True
    image_resize_shape: tuple[int, int] | None = (144, 144)
    image_crop_shape: tuple[int, int] | None = (128, 128)
    image_crop_is_random: bool = True
    tokens_per_view: int = 16
    use_layer4: bool = True  # False: truncate ResNet-18 after layer3 (drops ~8.4M params)
    resampler_layers: int = 2
    task_film: bool = True

    # Transformer widths
    dim: int = 384
    num_heads: int = 8
    num_layers: int = 4
    mlp_ratio: float = 4.0
    dropout: float = 0.0

    # Training-only future-feature predictor (Roll-style recurrent rollout over action groups).
    future_target: str = "dino"  # "dino" (frozen DINOv2 at t+16) or "self" (own encoder at t+16, no EMA / stop-grad)
    future_feat_dir: str | None = None
    # Roll-JEPA anti-collapse term: the t+16 frame's encoding must also predict the expert chunk at t+16.
    endpoint_action_weight: float = 0.0
    future_weight: float = 1.0
    future_steps: int = 4
    future_hidden: int = 1024
    future_tokens: int = 5  # tokens per view in the stored target (CLS + 2x2 pooled patches)
    future_dim: int = 384

    # Inference-time output ensemble: average the action chunks of these LiteJEPA checkpoints.
    ensemble_paths: tuple[str, ...] = ()

    # Precision used by lerobot-train's accelerator (evaluation runs in fp32).
    dtype: str = "bfloat16"

    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.MIN_MAX,
            "ACTION": NormalizationMode.MIN_MAX,
        }
    )

    # Optimizer
    optimizer_lr: float = 3e-4
    optimizer_backbone_lr: float = 1e-4
    optimizer_betas: tuple = (0.9, 0.99)
    optimizer_eps: float = 1e-8
    optimizer_weight_decay: float = 0.01
    optimizer_grad_clip_norm: float = 1.0
    scheduler_warmup_steps: int = 1000
    do_mask_loss_for_padding: bool = True

    drop_n_last_frames: int | None = None

    def __post_init__(self):
        super().__post_init__()
        if self.drop_n_last_frames is None:
            self.drop_n_last_frames = self.horizon - self.n_action_steps - self.n_obs_steps + 1
        if self.temporal_ensemble_coeff is not None and self.n_action_steps > 1:
            raise ValueError("temporal_ensemble_coeff requires n_action_steps=1")
        if self.dim % self.num_heads != 0:
            raise ValueError("dim must be divisible by num_heads")
        if self.horizon % self.future_steps != 0:
            raise ValueError("horizon must be divisible by future_steps")

    def get_optimizer_preset(self) -> AdamWConfig:
        return AdamWConfig(
            lr=self.optimizer_lr,
            betas=self.optimizer_betas,
            eps=self.optimizer_eps,
            weight_decay=self.optimizer_weight_decay,
            grad_clip_norm=self.optimizer_grad_clip_norm,
        )

    def get_scheduler_preset(self) -> CosineAnnealingWithWarmupSchedulerConfig:
        return CosineAnnealingWithWarmupSchedulerConfig(num_warmup_steps=self.scheduler_warmup_steps)

    def validate_features(self) -> None:
        if len(self.image_features) == 0:
            raise ValueError("LiteJEPA requires at least one image feature.")
        if self.robot_state_feature is None:
            raise ValueError("LiteJEPA requires observation.state.")

    @property
    def observation_delta_indices(self) -> list | None:
        if self.n_obs_steps == 1:
            return None
        return list(range(1 - self.n_obs_steps, 1))

    @property
    def action_delta_indices(self) -> list:
        return list(range(1 - self.n_obs_steps, 1 - self.n_obs_steps + self.horizon))

    @property
    def reward_delta_indices(self) -> None:
        return None
