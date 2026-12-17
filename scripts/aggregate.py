import glob
import json
import os
import sys

out = sys.argv[1]
rows, per_task = {}, {}
for f in glob.glob(os.path.join(out, "*", "eval_info.json")):
    info = json.load(open(f))
    for k, v in info["per_group"].items():
        rows[k] = v["pc_success"]
    for t in info.get("per_task", []):
        per_task[f"{t.get('task_group', '')}/{t.get('task_id', '')}"] = t.get("metrics", {}).get("pc_success")
order = [k for k in ("libero_spatial", "libero_object", "libero_goal", "libero_10") if k in rows]
avg = sum(rows[k] for k in order) / max(1, len(order))
line = "RESULT " + " ".join(f"{k}={rows[k]:.1f}" for k in order) + f" avg={avg:.2f}"
print(line)
with open(os.path.join(out, "RESULT.txt"), "w") as f:
    f.write(line + "\n")
    for k in sorted(per_task):
        f.write(f"{k}\t{per_task[k]}\n")
