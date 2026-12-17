"""Create an output-ensemble checkpoint from several LiteJEPA checkpoints.

usage: python scripts/make_ensemble.py <out_dir> <ckpt_1> <ckpt_2> [...]
The ensemble averages the members' 16-step action chunks before temporal ensembling. Members can
be local directories or Hugging Face Hub repo ids. The output directory is a normal LeRobot policy
directory (it reuses the first member's weights and processors), so lerobot-eval accepts it.
"""

import json
import shutil
import sys
from pathlib import Path

out, members = Path(sys.argv[1]), sys.argv[2:]
assert len(members) >= 2, "need at least two members"
first = Path(members[0])
if not first.is_dir():
    from huggingface_hub import snapshot_download

    first = Path(snapshot_download(members[0]))
shutil.copytree(first, out, dirs_exist_ok=True)
cfg = json.loads((out / "config.json").read_text())
cfg["ensemble_paths"] = [str(Path(m).resolve()) if Path(m).is_dir() else m for m in members]
(out / "config.json").write_text(json.dumps(cfg, indent=2))
print(f"wrote {out} with {len(members)} members")
