"""Safety check over every task (public tasks + VARIANTS), parallel over local processes.

    PYTHONPATH=<pack>/engine:. python -m datagen.safety_sweep --seeds 10000-10007 --profiles public,wide --jobs 4
"""

from __future__ import annotations

import argparse
import collections
import json
from concurrent.futures import ProcessPoolExecutor


def _one(args):
    from datagen.safety_check import check
    task, seeds, profile = args
    return check(task, seeds, profile, log=lambda s: None)


def main() -> None:
    from datagen.safety_check import _seeds
    from expert.planner.variants import VARIANTS

    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="10000-10007")
    ap.add_argument("--profiles", default="public,wide")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--tasks", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    tasks = a.tasks.split(",") if a.tasks else ["bolt_to_tray", "bolt_and_nut_to_fixture", *VARIANTS]
    jobs = [(t, _seeds(a.seeds), p) for t in tasks for p in a.profiles.split(",")]
    rows = []
    with ProcessPoolExecutor(a.jobs) as ex:
        for res in ex.map(_one, jobs):
            rows.extend(res)
    if a.out:
        with open(a.out, "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
    by = collections.defaultdict(lambda: [0, 0, 0])
    limits = collections.Counter()
    for r in rows:
        b = by[r["task"]]
        b[0] += 1
        b[1] += bool(r.get("success"))
        if r.get("stop"):
            b[2] += 1
            limits[(r["stop"]["limit"], r.get("last_phase"))] += 1
    for t, (n, ok, st) in by.items():
        print(f"{t:40s} ok {ok}/{n}  stops {st}")
    print("TOTAL", sum(v[0] for v in by.values()), "ok", sum(v[1] for v in by.values()),
          "stops", sum(v[2] for v in by.values()))
    print("stops by (limit, phase):", dict(limits.most_common()))


if __name__ == "__main__":
    main()
