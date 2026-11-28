"""Modal app: upload the dataset as tar shards to a Volume, train on an H100, evaluate on val.

    modal run train/perception/modal_app.py::upload --split pilot          # tar shards -> Volume
    modal run train/perception/modal_app.py::train --splits pilot --epochs 1 --run pilot1
    modal run --detach train/perception/modal_app.py::train --splits train --epochs 3 --run full1
    modal run train/perception/modal_app.py::evaluate --run full1 --split val
    modal volume get rc-perception-runs full1/perception <local dir>          # fetch the weights folder
"""
from __future__ import annotations

import os
import subprocess
import tarfile
import threading
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
if len(HERE.parents) > 4:  # local only; inside the container the repo is mounted at /repo
    REPO = HERE.parents[1]
    DATA_ROOT = REPO.parents[2] / "data" / "perception"  # <main repo>/data/perception (worktree lives in .claude/worktrees)
else:
    REPO = DATA_ROOT = Path("/repo")
DATA_VOL = modal.Volume.from_name("rc-perception-data", create_if_missing=True)
RUN_VOL = modal.Volume.from_name("rc-perception-runs", create_if_missing=True)

image = (modal.Image.debian_slim(python_version="3.12")
         .apt_install("libgl1", "libglib2.0-0")
         .pip_install("torch==2.14.1", "torchvision==0.29.1", "numpy", "opencv-python-headless", "safetensors", "pillow")
         .add_local_dir(str(HERE), "/repo/train/perception", ignore=["__pycache__"])
         .add_local_file(str(REPO / "policy" / "detector.py"), "/repo/policy/detector.py"))
app = modal.App("rc-perception", image=image)

SHARD = 1000


@app.local_entrypoint()
def upload(split: str = "pilot", data_root: str = "", scratch: str = "/tmp/rc_shards"):
    """Pack complete samples of one split (labels.json exists) into tar shards and put them on the data Volume."""
    root = Path(data_root) / split if data_root else DATA_ROOT / split
    samples = sorted(p for p in root.iterdir() if (p / "labels.json").exists())
    out = Path(scratch) / split
    out.mkdir(parents=True, exist_ok=True)
    print(f"{split}: {len(samples)} complete samples")
    shards = []
    for i in range(0, len(samples), SHARD):
        path = out / f"{split}-{i // SHARD:03d}.tar"
        with tarfile.open(path, "w") as tf:
            for s in samples[i:i + SHARD]:
                tf.add(s, arcname=s.name)
        shards.append(path)
    with DATA_VOL.batch_upload(force=True) as up:
        for p in shards:
            up.put_file(str(p), f"/{split}/{p.name}")
    print(f"uploaded {len(shards)} shards")


def _extract(splits: list[str], dest: Path) -> list[str]:
    dirs = []
    for sp in splits:
        d = dest / sp
        d.mkdir(parents=True, exist_ok=True)
        for tar in sorted(Path(f"/data/{sp}").glob("*.tar")):
            subprocess.run(["tar", "-xf", str(tar), "-C", str(d)], check=True)
        dirs.append(str(d))
    return dirs


def _commit_loop(stop: threading.Event):
    while not stop.wait(300):
        RUN_VOL.commit()


@app.function(gpu="H100", cpu=24, memory=65536, timeout=60 * 60 * 10, volumes={"/data": DATA_VOL, "/runs": RUN_VOL})
def train(splits: str = "pilot", epochs: float = 1.0, run: str = "pilot1", bs: int = 16, lr: float = 0.02,
          extra: str = "", limit: int = 0):
    t0 = time.time()
    DATA_VOL.reload()
    dirs = _extract(splits.split(","), Path("/tmp/data"))
    print(f"extracted in {time.time() - t0:.0f}s", flush=True)
    stop = threading.Event()
    threading.Thread(target=_commit_loop, args=(stop,), daemon=True).start()
    cmd = ["python", "-u", "/repo/train/perception/train.py", "--train", *dirs, "--out", f"/runs/{run}", "--epochs", str(epochs),
           "--bs", str(bs), "--lr", str(lr), "--workers", "22", "--save-every", "500"]
    if limit:
        cmd += ["--limit", str(limit)]
    if extra:
        cmd += extra.split()
    subprocess.run(cmd, check=True, env={**os.environ, "PYTHONUNBUFFERED": "1"})
    stop.set()
    RUN_VOL.commit()
    print(f"total {(time.time() - t0) / 60:.1f} min", flush=True)


@app.function(gpu="H100", cpu=16, memory=65536, timeout=60 * 60 * 3, volumes={"/data": DATA_VOL, "/runs": RUN_VOL})
def evaluate(run: str = "pilot1", split: str = "val", limit: int = 0, tag: str = ""):
    DATA_VOL.reload()
    RUN_VOL.reload()
    (d,) = _extract([split], Path("/tmp/data"))
    out = f"/runs/{run}/metrics_{split}{tag}.json"
    cmd = ["python", "-u", "/repo/train/perception/evaluate.py", "--weights", f"/runs/{run}/perception", "--data", d,
           "--out", out, "--workers", "14"]
    if limit:
        cmd += ["--limit", str(limit)]
    subprocess.run(cmd, check=True)
    RUN_VOL.commit()
