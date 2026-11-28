"""Build a LeRobot shard whose camera images are Isaac Sim re-renders of an existing MuJoCo shard.

States, actions, targets, done flags and instructions are copied unchanged from the source shard; only
observation.images.* come from isaac/render_replay.py's zips (re-encoded through the policy's JPEG q90
round trip, like the recorder). Episodes whose zip is missing frames are skipped.

    python -m datagen.isaac_assemble SHARD RENDERS OUT
"""

from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

from datagen.mujoco_record import CAMS, features, jpeg_roundtrip

STATE_KEYS = ("observation.state", "observation.velocity", "action", "action.target")


def assemble(shard: Path, renders: Path, out: Path, repo_id: str = "local/rc-isaac", log=print) -> dict:
    import pandas as pd
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from PIL import Image

    data = pd.concat([pd.read_parquet(p) for p in sorted((shard / "data").rglob("*.parquet"))])
    data = data.sort_values(["episode_index", "frame_index"])
    tasks = pd.read_parquet(shard / "meta" / "tasks.parquet")
    task_of = ({int(r.task_index): r.task for r in tasks.itertuples()} if "task" in tasks.columns
               else {int(i): t for t, i in zip(tasks.index, tasks["task_index"])})
    extra_src = {}
    extra_path = shard / "meta" / "episodes_extra.jsonl"
    for line in extra_path.read_text().splitlines() if extra_path.exists() else []:
        row = json.loads(line)
        if row.get("episode_index") is not None:
            extra_src[int(row["episode_index"])] = row

    ds = LeRobotDataset.create(repo_id=repo_id, fps=20, features=features(), root=str(out),
                               robot_type="ur12e_robotiq_2f140", use_videos=True)
    extra, kept, skipped = [], 0, []
    for zpath in sorted(renders.glob("episode_*.zip")):
        ei = int(zpath.stem.split("_")[1])
        ep = data[data.episode_index == ei]
        with zipfile.ZipFile(zpath) as zf:
            names = set(zf.namelist())
            need = {f"{c}/{int(t):05d}.jpg" for t in ep.frame_index for c in CAMS}
            rendered = sum(1 for n in names if n.startswith(f"{CAMS[0]}/"))
            # A replay whose length differs from the recording diverged from it (contact chaos): its images
            # would not match the recorded states, so drop it.
            if ep.empty or not need <= names or rendered != len(ep):
                skipped.append(ei)
                continue
            look = json.loads(zf.read("look.json")) if "look.json" in names else {}
            for r in ep.to_dict("records"):
                fr = {k: np.asarray(r[k], dtype=np.float32) for k in STATE_KEYS}
                fr["next.done"] = np.asarray(r["next.done"], dtype=bool).reshape(1)
                t = int(r["frame_index"])
                for c in CAMS:
                    img = np.asarray(Image.open(io.BytesIO(zf.read(f"{c}/{t:05d}.jpg"))).convert("RGB"))
                    fr[f"observation.images.{c}"] = jpeg_roundtrip(img)
                fr["task"] = task_of[int(r["task_index"])]
                ds.add_frame(fr)
        ds.save_episode()
        extra.append({**extra_src.get(ei, {}), "episode_index": kept, "src_shard": shard.name,
                      "src_episode_index": ei, "renderer": "isaac_rtx", "look": look})
        kept += 1
    (out / "meta" / "episodes_extra.jsonl").write_text("".join(json.dumps(r) + "\n" for r in extra))
    res = {"shard": shard.name, "episodes": kept, "skipped": skipped}
    log(json.dumps(res))
    return res


if __name__ == "__main__":
    assemble(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
