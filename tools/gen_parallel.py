"""Run tools/gen_dataset.py over seed chunks in parallel processes, one log per chunk.

Any Python works (it only launches the engine venv):
    python3 tools/gen_parallel.py --out DATA/train --seeds 1000-1155 --chunk 13 --jobs 12 [gen_dataset args...]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ENGINE = Path.home() / "Downloads/reality-check-practice/engine"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", required=True, help="a-b")
    ap.add_argument("--chunk", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=12)
    args, rest = ap.parse_known_args()
    a, b = (int(x) for x in args.seeds.split("-"))
    chunks = [(s, min(s + args.chunk - 1, b)) for s in range(a, b + 1, args.chunk)]
    out = Path(args.out)
    logs = out.parent / "logs"
    logs.mkdir(parents=True, exist_ok=True)

    def run(c: tuple[int, int]) -> int:
        log = logs / f"{out.name}-{c[0]}-{c[1]}.log"
        cmd = [str(ENGINE / ".venv/bin/python"), str(REPO / "tools/gen_dataset.py"), "--out", str(out),
               "--seeds", f"{c[0]}-{c[1]}", *rest]
        with open(log, "w") as f:
            return subprocess.call(cmd, cwd=ENGINE, stdout=f, stderr=subprocess.STDOUT,
                                   env={"PYTHONPATH": ".", "MUJOCO_GL": "cgl", "PATH": "/usr/bin:/bin"})

    t0 = time.time()
    with ThreadPoolExecutor(args.jobs) as ex:
        codes = list(ex.map(run, chunks))
    n = sum(1 for p in out.iterdir() if not p.name.startswith(".")) if out.exists() else 0
    print(f"{out.name}: {n} samples, {len(chunks)} chunks, exit codes {sorted(set(codes))}, "
          f"{time.time() - t0:.0f}s", flush=True)
    sys.exit(max(codes))


if __name__ == "__main__":
    main()
