"""Render the README figures (light and dark PNGs) from results/eval/*.json.

usage: python scripts/plot_results.py [repo_dir]
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator  # noqa: E402

REPO = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
EV = REPO / "results" / "eval"
OUT = REPO / "assets"
OUT.mkdir(exist_ok=True)

if any("Noto Sans" == f.name for f in font_manager.fontManager.ttflist):
    plt.rcParams["font.family"] = ["Noto Sans", "DejaVu Sans"]  # DejaVu covers arrows Noto lacks
plt.rcParams["axes.titlepad"] = 6

THEMES = {
    "light": dict(surface="#ffffff", text="#111111", text2="#5c5b57", text3="#8a8985", grid="#ececea",
                  ours="#2a78d6", ens="#1baf7a", roll="#eb6834", other="#b4b3ae", bar_other="#d3d2cd"),
    "dark": dict(surface="#0d1117", text="#f0efec", text2="#b8b7b0", text3="#8a8985", grid="#23272e",
                 ours="#3987e5", ens="#199e70", roll="#d95926", other="#6c6b67", bar_other="#3a3c40"),
}
SUITES = [("libero_spatial", "Spatial"), ("libero_object", "Object"), ("libero_goal", "Goal"), ("libero_10", "Long")]
ROLL = {"libero_spatial": 98.6, "libero_object": 98.6, "libero_goal": 97.6, "libero_10": 92.0, "average": 96.70}


def load(name):
    f = EV / f"{name}.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    return d if "average" in d else None


def clean(ax, t, grid_axis="y"):
    ax.set_facecolor(t["surface"])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(t["grid"])
    ax.tick_params(colors=t["text3"], labelsize=9.5, length=0, pad=6)
    ax.grid(True, axis=grid_axis, color=t["grid"], linewidth=1)
    ax.set_axisbelow(True)


def header(fig, t, title, subtitle):
    h = fig.get_figheight()
    fig.text(0.02, 1 - 0.16 / h, title, ha="left", va="top", fontsize=14, fontweight="bold", color=t["text"])
    fig.text(0.02, 1 - 0.50 / h, subtitle, ha="left", va="top", fontsize=10, color=t["text2"])


def fig_params(theme, t):
    single, ens = load("A_dino_s1_60k_raw"), load("ENS_A_s1s2_60k_raw")
    others = [  # label, params (M), avg, label offset (pt), ha
        ("JEPA-WAM + π0.5 · 3B", 3000, 97.8, (-9, -4), "right"),
        ("DINO-WAM · 0.4B", 400, 97.6, (9, -4), "left"),
        ("V-JEPA Policy · 0.9B", 900, 97.3, (0, 9), "center"),
        ("VLA-JEPA · ~2B", 2000, 97.2, (0, -16), "center"),
        ("JEPA-WAM · 0.5B", 500, 96.7, (9, -4), "left"),
    ]
    fig, ax = plt.subplots(figsize=(8.4, 4.6), dpi=220, facecolor=t["surface"])
    fig.subplots_adjust(left=0.08, right=0.98, top=0.78, bottom=0.12)
    header(fig, t, "JEPA-style policies on LIBERO-40", "Average success over 2,000 rollouts vs. parameter count")
    clean(ax, t)
    ax.axvline(100, color=t["text3"], linewidth=1, linestyle=(0, (3, 3)), zorder=1)
    ax.text(100, 98.02, " 100M", color=t["text3"], fontsize=8.5, va="top")
    ax.text(5.6, 98.02, "↖ smaller and better", color=t["text3"], fontsize=8.5, va="top")
    for label, p, v, off, ha in others:
        ax.scatter(p, v, s=48, color=t["other"], linewidth=0, zorder=3)
        ax.annotate(label, (p, v), xytext=off, textcoords="offset points", ha=ha, color=t["text2"], fontsize=9)
    ax.scatter(19.88, 96.70, s=80, color=t["roll"], edgecolor=t["surface"], linewidth=1.5, zorder=4)
    ax.annotate("Roll-JEPA · 19.9M · 96.70", (19.88, 96.70), xytext=(0, -17), textcoords="offset points",
                ha="center", color=t["text2"], fontsize=9.5)
    mask = dict(boxstyle="square,pad=0.15", facecolor=t["surface"], edgecolor="none")
    xs2 = load("ENS_H11_s1s2_60k_raw")
    if single:
        ax.scatter(30.91, single["average"], s=110, color=t["ens"], edgecolor=t["surface"], linewidth=2, zorder=5)
        ax.annotate(f"DinoRoll-JEPA · 30.9M · {single['average']:.2f}", (30.91, single["average"]), xytext=(10, -15),
                    textcoords="offset points", ha="left", color=t["text"], fontsize=9.5, bbox=mask, zorder=6)
    if xs2:
        ax.annotate("", xy=(22.76, xs2["average"] - 0.03), xytext=(19.88 * 1.04, 96.74),
                    arrowprops=dict(arrowstyle="-|>", color=t["ours"], lw=1.3, shrinkA=4, shrinkB=7,
                                    connectionstyle="arc3,rad=-0.15"), zorder=2)
        ax.scatter(22.76, xs2["average"], s=170, color=t["ours"], edgecolor=t["surface"], linewidth=2, zorder=5)
        ax.annotate(f"DinoRoll-JEPA-XS ×2 · 22.8M · {xs2['average']:.2f}", (22.76, xs2["average"]), xytext=(11, 9),
                    textcoords="offset points", ha="left", color=t["text"], fontsize=10.5, fontweight="bold",
                    bbox=mask, zorder=6)
    ax.set_xscale("log")
    ax.set_xlim(5, 6000)
    ax.set_ylim(96.45, 98.05)
    ax.xaxis.set_major_locator(FixedLocator([10, 30, 100, 300, 1000, 3000]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels(["10M", "30M", "100M", "300M", "1B", "3B"])
    ax.set_yticks([96.5, 97.0, 97.5, 98.0])
    ax.set_yticklabels(["96.5%", "97.0%", "97.5%", "98.0%"])
    fig.savefig(OUT / f"params_vs_success_{theme}.png", facecolor=t["surface"])
    plt.close(fig)


def fig_ablation(theme, t):
    rows = [  # label, eval file, effective rank of the pooled latent (step 40k, 1,024 frames), ours
        ("No future prediction", "B_nojepa_s1_60k_ema", 154.4, False),
        ("Own encoder at t+16 (Roll-JEPA style)", "Cp_self_end_s1_60k_ema", 48.9, False),
        ("Frozen DINOv2 at t+16 (ours)", "A_dino_s1_60k_ema", 343.0, True),
    ]
    fig = plt.figure(figsize=(8.4, 3.4), dpi=220, facecolor=t["surface"])
    header(fig, t, "The JEPA target decides how rich the visual latent stays",
           "Same model, data and seed; only the future-prediction target changes")
    ax = fig.add_axes([0.36, 0.04, 0.44, 0.58])
    ax.set_facecolor(t["surface"])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlim(0, 400)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    fig.text(0.36, 0.645, "effective rank of the visual latent", fontsize=9, color=t["text3"], va="bottom")
    fig.text(0.97, 0.645, "LIBERO avg", fontsize=9, color=t["text3"], va="bottom", ha="right")
    for i, (label, f, rank, ours) in enumerate(rows):
        y = len(rows) - 1 - i
        c = t["ours"] if ours else t["bar_other"]
        ax.barh(y, rank, height=0.56, color=c, zorder=2)
        ax.text(rank + 6, y, f"{rank:.0f}", va="center", fontsize=10, color=t["text"] if ours else t["text2"],
                fontweight="bold" if ours else "normal")
        yf = ax.transData.transform((0, y))[1] / fig.bbox.height
        fig.text(0.02, yf, label, va="center", fontsize=10, color=t["text"],
                 fontweight="bold" if ours else "normal")
        d = load(f)
        if d:
            fig.text(0.97, yf, f"{d['average']:.2f}%", va="center", ha="right", fontsize=10.5,
                     color=t["ours"] if ours else t["text2"], fontweight="bold" if ours else "normal")
    fig.savefig(OUT / f"ablation_{theme}.png", facecolor=t["surface"])
    plt.close(fig)


def fig_suites(theme, t):
    single, xs2 = load("A_dino_s1_60k_raw"), load("ENS_H11_s1s2_60k_raw")
    rows = SUITES + [("average", "Average")]
    series = [("Roll-JEPA · 19.9M", ROLL, "roll"), ("DinoRoll-JEPA-XS ×2 · 22.8M", xs2, "ours"),
              ("DinoRoll-JEPA · 30.9M", single, "ens")]
    series = [s for s in series if s[1] is not None]
    fig, ax = plt.subplots(figsize=(8.4, 4.2), dpi=220, facecolor=t["surface"])
    fig.subplots_adjust(left=0.12, right=0.97, top=0.78, bottom=0.12)
    header(fig, t, "Per-suite success", "500 episodes per suite")
    clean(ax, t, grid_axis="x")
    dodge = [0.22, 0.0, -0.22][: len(series)]
    for i, (key, name) in enumerate(rows):
        y = len(rows) - 1 - i
        for j, (label, d, c) in enumerate(series):
            v = d[key]["success_rate"] if isinstance(d[key], dict) else d[key]
            ax.scatter(v, y + dodge[j], s=60, color=t[c], edgecolor=t["surface"], linewidth=1.2, zorder=3,
                       label=label if i == 0 else None)
            ax.annotate(f"{v:.2f}" if key == "average" else f"{v:.1f}", (v, y + dodge[j]), xytext=(7, -3), textcoords="offset points",
                        color=t["text2"], fontsize=8)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([n for _, n in rows][::-1], color=t["text"], fontsize=10)
    ax.set_xlim(86, 101.5)
    ax.set_ylim(-0.5, len(rows) - 0.5)
    ax.set_xticks([86, 88, 90, 92, 94, 96, 98, 100])
    ax.set_xticklabels([f"{x}%" for x in (86, 88, 90, 92, 94, 96, 98, 100)])
    ax.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=t["text2"])
    fig.savefig(OUT / f"per_suite_{theme}.png", facecolor=t["surface"])
    plt.close(fig)


for theme, t in THEMES.items():
    fig_params(theme, t)
    fig_ablation(theme, t)
    fig_suites(theme, t)
print("wrote", sorted(p.name for p in OUT.glob("*.png")))
