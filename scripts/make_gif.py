"""Tile successful rollouts from lerobot-eval videos into a captioned GIF and/or MP4.

usage: python scripts/make_gif.py <eval_suite_dir> <out_stem> [task_ids] [--cols 2] [--size 256]
       [--stride 1] [--fps 20] [--gif] [--mp4]
Picks the first successful rendered episode of each task and captions it with the LIBERO
instruction. Shorter clips hold their last frame.
"""

import argparse
import json
import textwrap
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ap = argparse.ArgumentParser()
ap.add_argument("suite_dir")
ap.add_argument("out_stem")
ap.add_argument("tasks", nargs="?", default="0,1,2,3")
ap.add_argument("--cols", type=int, default=2)
ap.add_argument("--size", type=int, default=256)
ap.add_argument("--stride", type=int, default=1)
ap.add_argument("--fps", type=int, default=20)
ap.add_argument("--gif", action="store_true")
ap.add_argument("--mp4", action="store_true")
a = ap.parse_args()

d = Path(a.suite_dir)
info = json.load(open(d / "eval_info.json"))
suite = info["per_task"][0]["task_group"]
try:
    from libero.libero import benchmark

    bench = benchmark.get_benchmark_dict()[suite]()
    language = {i: bench.get_task(i).language for i in range(bench.n_tasks)}
except Exception:  # captions fall back to task ids
    language = {}
try:
    font = ImageFont.truetype("DejaVuSans.ttf", max(10, a.size // 22))
except OSError:
    font = ImageFont.load_default()

clips = []
for t in [int(x) for x in a.tasks.split(",")]:
    task = next(p for p in info["per_task"] if p["task_id"] == t)
    succ = task["metrics"]["successes"]
    vids = sorted((d / "videos" / f"{suite}_{t}").glob("eval_episode_*.mp4"), key=lambda p: int(p.stem.split("_")[-1]))
    pick = next((v for v in vids if succ[int(v.stem.split("_")[-1])]), None)
    if pick is None:
        continue
    with av.open(str(pick)) as c:
        frames = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)][:: a.stride]
    caption = textwrap.fill(language.get(t, f"{suite} task {t}"), width=34)
    clips.append((caption, [Image.fromarray(f).resize((a.size, a.size), Image.BICUBIC) for f in frames]))

bar = int(a.size * 0.2)
n = max(len(f) for _, f in clips)
rows = (len(clips) + a.cols - 1) // a.cols
W, H = a.cols * a.size, rows * (a.size + bar)
out = []
for i in range(n):
    canvas = Image.new("RGB", (W, H), (20, 20, 20))
    draw = ImageDraw.Draw(canvas)
    for k, (cap, frames) in enumerate(clips):
        x, y = (k % a.cols) * a.size, (k // a.cols) * (a.size + bar)
        canvas.paste(frames[min(i, len(frames) - 1)], (x, y))
        draw.multiline_text((x + 6, y + a.size + 4), cap, fill=(235, 235, 235), font=font, spacing=2)
    out.append(canvas)
for _ in range(a.fps):  # hold the final frame for one second
    out.append(out[-1])

if a.gif:
    pal = [im.convert("P", palette=Image.ADAPTIVE, colors=64) for im in out]
    pal[0].save(f"{a.out_stem}.gif", save_all=True, append_images=pal[1:], duration=int(1000 / a.fps), loop=0,
                optimize=True)
    print("wrote", f"{a.out_stem}.gif", len(out), "frames")
if a.mp4:
    with av.open(f"{a.out_stem}.mp4", "w") as c:
        s = c.add_stream("libx264", rate=a.fps)
        s.width, s.height, s.pix_fmt = W - W % 2, H - H % 2, "yuv420p"
        s.options = {"crf": "20"}
        for im in out:
            frame = av.VideoFrame.from_ndarray(np.asarray(im)[: s.height, : s.width], format="rgb24")
            for p in s.encode(frame):
                c.mux(p)
        for p in s.encode():
            c.mux(p)
    print("wrote", f"{a.out_stem}.mp4")
