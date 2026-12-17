"""Decode lerobot/libero once into compact arrays for fast training.

Writes to OUT_DIR:
  lowdim.npz                 state, action, episode_index, frame_index, task_index, timestamp, ep_end
  jpg_<v>.bin / jpg_<v>_off.npy   per view: concatenated JPEG bytes (RES x RES, quality 95) and offsets
Frames are resized from 256 with the same op the policy applies at evaluation
(bilinear, antialias=True), so train/eval preprocessing matches up to JPEG quantization.
"""

import glob
import os
import sys
import time
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F  # noqa: N812

ROOT, OUT = sys.argv[1], sys.argv[2]
RES = int(os.environ.get("RES", "144"))
FPS = 10
KEYS = ["observation.images.image", "observation.images.image2"]
EPS_PER_JOB = 25
os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(1)


def load_tables():
    eps = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{ROOT}/meta/episodes/*/*.parquet"))])
    eps = eps.sort_values("episode_index").reset_index(drop=True)
    data = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{ROOT}/data/*/*.parquet"))])
    data = data.sort_values("index").reset_index(drop=True)
    return eps, data


def decode_job(job):
    import av

    view, path, items = job
    container = av.open(path)
    stream = container.streams.video[0]
    stream.thread_type = "AUTO"
    items = sorted(items, key=lambda r: r[2])
    first_ts, last_ts = items[0][2], items[-1][2] + items[-1][1] / FPS
    container.seek(int(first_ts / stream.time_base), stream=stream, backward=True, any_frame=False)
    # Map each decoded frame to its global dataset index by presentation time.
    bufs = {start: [None] * length for start, length, _ in items}
    for frame in container.decode(stream):
        t = float(frame.pts * stream.time_base)
        if t < first_ts - 1e-3:
            continue
        if t >= last_ts - 1e-3:
            break
        for start, length, from_ts in items:
            k = int(round((t - from_ts) * FPS))
            if 0 <= k < length and from_ts - 1e-3 <= t:
                bufs[start][k] = frame.to_ndarray(format="rgb24")
                break
    container.close()
    out = []
    for start_idx, length, _ in items:
        arr = bufs[start_idx]
        assert all(a is not None for a in arr), (path, start_idx, sum(a is None for a in arr), length)
        frames = torch.from_numpy(np.stack(arr)).permute(0, 3, 1, 2)
        x = F.interpolate(frames.float() / 255.0, size=(RES, RES), mode="bilinear", antialias=True, align_corners=False)
        u8 = (x * 255.0).round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).numpy()
        jpgs = [
            cv2.imencode(".jpg", cv2.cvtColor(im, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
            for im in u8
        ]
        out.append((start_idx, jpgs))
    return view, out


def main():
    t0 = time.time()
    eps, data = load_tables()
    n = len(data)
    assert np.array_equal(data["index"].to_numpy(), np.arange(n))
    ep_end = np.zeros(n, dtype=np.int64)
    for s, e in zip(eps["dataset_from_index"].astype(int), eps["dataset_to_index"].astype(int)):
        ep_end[s:e] = e - 1
    np.savez(
        f"{OUT}/lowdim.npz",
        state=np.stack(data["observation.state"].to_numpy()).astype(np.float32),
        action=np.stack(data["action"].to_numpy()).astype(np.float32),
        episode_index=data["episode_index"].to_numpy().astype(np.int64),
        frame_index=data["frame_index"].to_numpy().astype(np.int64),
        task_index=data["task_index"].to_numpy().astype(np.int64),
        timestamp=data["timestamp"].to_numpy().astype(np.float32),
        ep_end=ep_end,
    )
    print("lowdim saved", n, flush=True)

    jobs = []
    for v, key in enumerate(KEYS):
        groups = {}
        for _, r in eps.iterrows():
            path = f"{ROOT}/videos/{key}/chunk-{int(r[f'videos/{key}/chunk_index']):03d}/file-{int(r[f'videos/{key}/file_index']):03d}.mp4"
            groups.setdefault(path, []).append(
                (int(r["dataset_from_index"]), int(r["length"]), float(r[f"videos/{key}/from_timestamp"]))
            )
        for path, items in groups.items():
            for i in range(0, len(items), EPS_PER_JOB):
                jobs.append((v, path, items[i : i + EPS_PER_JOB]))
    print("jobs", len(jobs), flush=True)

    store = [[None] * n for _ in KEYS]
    done = 0
    with Pool(int(os.environ.get("WORKERS", "10"))) as pool:
        for view, out in pool.imap_unordered(decode_job, jobs):
            for start_idx, jpgs in out:
                store[view][start_idx : start_idx + len(jpgs)] = jpgs
                done += len(jpgs)
            print(f"{done}/{n * len(KEYS)} frames {done / (time.time() - t0):.0f}/s", flush=True)

    for v in range(len(KEYS)):
        assert all(b is not None for b in store[v]), f"missing frames in view {v}"
        lens = np.fromiter((len(b) for b in store[v]), dtype=np.int64, count=n)
        off = np.concatenate([[0], np.cumsum(lens)])
        with open(f"{OUT}/jpg_{v}.bin", "wb") as f:
            for b in store[v]:
                f.write(b)
        np.save(f"{OUT}/jpg_{v}_off.npy", off)
        print("view", v, "bytes", off[-1], flush=True)

    # Sanity check against LeRobotDataset decoding (orientation / ordering).
    from lerobot.datasets import LeRobotDataset

    ds = LeRobotDataset("lerobot/libero", root=ROOT, revision="a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4")
    rng = np.random.default_rng(0)
    for idx in rng.integers(0, n, 6):
        item = ds[int(idx)]
        for v, key in enumerate(KEYS):
            ref = F.interpolate(item[key][None].float(), size=(RES, RES), mode="bilinear", antialias=True)[0]
            off = np.load(f"{OUT}/jpg_{v}_off.npy")
            with open(f"{OUT}/jpg_{v}.bin", "rb") as f:
                f.seek(off[idx])
                buf = f.read(off[idx + 1] - off[idx])
            im = cv2.cvtColor(cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            mine = torch.from_numpy(im).permute(2, 0, 1).float() / 255.0
            print(f"check idx={idx} view={v} mean_abs_diff={float((mine - ref).abs().mean()):.4f}", flush=True)
    print("DONE", time.time() - t0, flush=True)


if __name__ == "__main__":
    main()
