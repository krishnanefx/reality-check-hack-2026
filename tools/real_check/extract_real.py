"""Extract non-overlapping 1 Hz samples from the published LeRobot v3 dataset."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import pyarrow.parquet as pq
from PIL import Image

REPO_ID = "w3joe/reality-check-dataset"
REVISION = "39a058fa0a71ab0ae60dbdc14a83bab9e4964551"  # v3.0
CAMS = ("wrist", "left", "right")


def download(root: Path) -> None:
    # The repo also contains raw MCAP/JSON recordings. Fetch only the LeRobot files.
    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.hf_api import RepoFile

    args = dict(repo_id=REPO_ID, repo_type="dataset", revision=REVISION)
    api = HfApi()
    paths = [
        item.path for folder in ("meta", "data", "videos")
        for item in api.list_repo_tree(path_in_repo=folder, recursive=True, **args)
        if isinstance(item, RepoFile)
        and (item.path in {"meta/info.json", "meta/task_ids.json"} or item.path.endswith((".parquet", ".mp4")))
    ]
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda path: hf_hub_download(filename=path, local_dir=root, **args), paths))


def decode(job):
    (cam, path), samples = job
    pending = dict(samples)
    if len(pending) != len(samples):
        raise ValueError(f"Duplicate video timestamps in {path}")
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        for frame in container.decode(stream):
            # Select by the frame's presentation time, not decode order or absolute row offset.
            tick = round(frame.pts * frame.time_base * stream.average_rate)
            out = pending.pop(tick, None)
            if out is not None:
                rgb = frame.to_ndarray(format="rgb24")
                if rgb.shape != (360, 640, 3):
                    raise ValueError(f"Unexpected dimensions in {path}: {rgb.shape}")
                Image.fromarray(rgb).save(out / f"{cam}.jpg", quality=90)
                if not pending:
                    return len(samples)
    raise ValueError(f"{path} is missing {len(pending)} requested frames")


def extract(root: Path, out: Path) -> dict:
    info = json.loads((root / "meta/info.json").read_text())
    fps = info["fps"]
    if fps != 20 or info["codebase_version"] != "v3.0":
        raise ValueError("Expected the 20 Hz LeRobot v3.0 export")
    episodes = {
        row["episode_index"]: row
        for path in sorted((root / "meta/episodes").rglob("*.parquet"))
        for row in pq.read_table(path).to_pylist()
    }
    tasks = {row["task_index"]: row["task"] for row in pq.read_table(root / "meta/tasks.parquet").to_pylist()}
    ids_path = root / "meta/task_ids.json"
    task_ids = json.loads(ids_path.read_text()) if ids_path.is_file() else {}
    jobs = defaultdict(list)
    counts = defaultdict(int)
    metadata = []
    columns = ["observation.state", "timestamp", "frame_index", "episode_index", "task_index"]
    for path in sorted((root / "data").rglob("*.parquet")):
        for row in pq.read_table(path, columns=columns).to_pylist():
            index = row["episode_index"]
            frame = row["frame_index"]
            if frame % fps:
                continue
            ep = episodes[index]
            task = tasks[row["task_index"]]
            q = row["observation.state"]
            if len(q) != 7 or abs(row["timestamp"] * fps - frame) > 0.01:
                raise ValueError(f"Unexpected state or timestamp at {index}:{frame}")
            folder = out / f"{index:03d}_{frame:04d}"
            folder.mkdir(parents=True, exist_ok=True)
            meta = dict(episode_index=index, frame_index=frame, task=task, joint_angles=q[:6], gripper=q[6])
            if str(row["task_index"]) in task_ids:
                meta["task_id"] = task_ids[str(row["task_index"])]
            metadata.append((folder, meta))
            counts[index] += 1
            for cam in CAMS:
                key = f"observation.images.{cam}"
                prefix = f"videos/{key}"
                path = info["video_path"].format(video_key=key, chunk_index=ep[f"{prefix}/chunk_index"],
                                                 file_index=ep[f"{prefix}/file_index"])
                tick = round((ep[f"{prefix}/from_timestamp"] + row["timestamp"]) * fps)
                jobs[cam, root / path].append((tick, folder))
    expected = {i: (e["length"] + fps - 1) // fps for i, e in episodes.items()}
    if len(episodes) != info["total_episodes"] or counts != expected:
        raise ValueError("Episode frame counts do not match the published metadata")
    with ThreadPoolExecutor(max_workers=6) as pool:
        images = sum(pool.map(decode, sorted(jobs.items())))
    for folder, meta in metadata:
        (folder / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return dict(episodes=len(episodes), source_frames=info["total_frames"],
                sampled_triplets=len(metadata), images=images)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/real-source"))
    parser.add_argument("--out", type=Path, default=Path("data/real"))
    parser.add_argument("--local-only", action="store_true", help="Use an already downloaded LeRobot export")
    args = parser.parse_args()
    if not args.local_only:
        download(args.source)
    print(json.dumps(extract(args.source, args.out), indent=2))


if __name__ == "__main__":
    main()
