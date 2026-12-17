"""Render the architecture figure (light and dark PNGs) for the README.

usage: python scripts/plot_architecture.py [repo_dir]
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

REPO = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
OUT = REPO / "assets"
OUT.mkdir(exist_ok=True)

THEMES = {
    "light": dict(surface="#fcfcfb", text="#0b0b0b", text2="#52514e", infer="#2a78d6", infer_fill="#eaf2fc",
                  train="#8a8985", train_fill="#f1f0ed", target="#1baf7a", target_fill="#e8f7f0"),
    "dark": dict(surface="#1a1a19", text="#f0efec", text2="#c3c2b7", infer="#3987e5", infer_fill="#1d2a3a",
                 train="#8f8e89", train_fill="#262624", target="#199e70", target_fill="#17302a"),
}


def box(ax, x, y, w, h, title, sub, edge, fill, t, dashed=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", linewidth=1.6,
                                edgecolor=edge, facecolor=fill, linestyle="--" if dashed else "-", zorder=2))
    ax.text(x + w / 2, y + h * 0.62, title, ha="center", va="center", fontsize=10.5, color=t["text"],
            fontweight="bold", zorder=3)
    ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=8.5, color=t["text2"], zorder=3)


def arrow(ax, a, b, color, dashed=False):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, linewidth=1.4, color=color,
                                 linestyle="--" if dashed else "-", zorder=1, shrinkA=2, shrinkB=2))


for theme, t in THEMES.items():
    fig, ax = plt.subplots(figsize=(10.3, 4.3), dpi=200, facecolor=t["surface"])
    ax.set_xlim(0, 10.3)
    ax.set_ylim(0, 4.3)
    ax.axis("off")
    I, If = t["infer"], t["infer_fill"]
    # inference path (top row)
    ax.text(0.05, 4.05, "Inference (30.9M; XS variant 11.4M)", color=I, fontsize=10, fontweight="bold")
    box(ax, 0.05, 2.55, 1.55, 1.1, "2 camera views", "agent + wrist, 128²", I, If, t)
    box(ax, 2.0, 2.55, 1.75, 1.1, "ResNet-18", "ImageNet init, task FiLM", I, If, t)
    box(ax, 4.15, 2.55, 1.75, 1.1, "Resampler", "16 tokens per view", I, If, t)
    box(ax, 6.3, 2.55, 1.9, 1.1, "Action transformer", "4 layers, cross-attention", I, If, t)
    box(ax, 8.6, 2.55, 1.65, 1.1, "16-step chunk", "temporal ensembling", I, If, t)
    for a, b in (((1.6, 3.1), (2.0, 3.1)), ((3.75, 3.1), (4.15, 3.1)), ((5.9, 3.1), (6.3, 3.1)),
                 ((8.2, 3.1), (8.6, 3.1))):
        arrow(ax, a, b, I)
    ax.text(7.25, 3.88, "task ID + proprioception", ha="center", fontsize=8.5, color=t["text2"])
    arrow(ax, (7.25, 3.82), (7.25, 3.67), I)
    # training-only path (bottom row)
    T, Tf = t["train"], t["train_fill"]
    ax.text(0.05, 1.75, "Training only (dropped at inference)", color=T, fontsize=10, fontweight="bold")
    box(ax, 4.15, 0.3, 1.75, 1.1, "Pooled latent", "mean of visual tokens", T, Tf, t, dashed=True)
    box(ax, 6.3, 0.3, 1.9, 1.1, "Roll predictor", "4 × [4 expert actions]", T, Tf, t, dashed=True)
    box(ax, 8.6, 0.3, 1.65, 1.1, "DINOv2 at t+16", "frozen ViT-S/14", t["target"], t["target_fill"], t)
    arrow(ax, (5.02, 2.55), (5.02, 1.4), T, dashed=True)
    arrow(ax, (5.9, 0.85), (6.3, 0.85), T, dashed=True)
    arrow(ax, (8.2, 0.85), (8.6, 0.85), T, dashed=True)
    ax.text(8.4, 1.05, "MSE", ha="center", fontsize=8.5, color=t["text2"])
    ax.text(0.05, 0.75, "Loss = L1(action chunk)\n      + MSE(rollout, DINOv2 target)", fontsize=9,
            color=t["text2"], family="monospace", va="center")
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / f"architecture_{theme}.png", facecolor=t["surface"])
    plt.close(fig)
print("wrote architecture_{light,dark}.png")
