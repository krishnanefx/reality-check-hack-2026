"""Run the planner expert under the current engine and report protective stops (contestants/SAFETY.md).

    PYTHONPATH=<pack>/engine:. python -m datagen.safety_check bolt_to_tray 10000-10003 [--profile wide] [--noise 0.006]

Prints one JSON line per episode: success, score, steps, protective_stop {limit, value, step}, last_phase.
"""

from __future__ import annotations

import argparse
import json
import time


def check(task_id: str, seeds: list[int], profile: str = "public", noise: float = 0.0, log=print) -> list[dict]:
    from rc_engine.tasks import tabletop as tt

    from expert.planner.rc_scene import run_episode
    from expert.planner.variants import task as lookup

    from datagen.mujoco_record import use_profile

    env = tt.TabletopEnv(lookup(task_id))
    use_profile(env, profile)
    rows = []
    for seed in seeds:
        t0 = time.time()
        try:
            r = run_episode(task_id, seed, env=env, noise=noise)
            row = {"task": task_id, "seed": seed, "profile": profile, "noise": noise, "success": r["success"],
                   "score": r["score"], "steps": r["steps"], "stop": r.get("protective_stop"),
                   "last_phase": r["last_phase"]}
        except Exception as exc:  # noqa: BLE001 - report and continue
            row = {"task": task_id, "seed": seed, "profile": profile, "error": f"{type(exc).__name__}: {exc}"[:300]}
        row["wall_s"] = round(time.time() - t0, 1)
        log(json.dumps(row))
        rows.append(row)
    return rows


def _seeds(text: str) -> list[int]:
    if "-" in text:
        a, b = text.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in text.split(",")]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("seeds")
    ap.add_argument("--profile", default="public")
    ap.add_argument("--noise", type=float, default=0.0)
    a = ap.parse_args()
    check(a.task, _seeds(a.seeds), a.profile, a.noise)
