"""Audit the blind task pack or benchmark the scripted controller in the practice kit."""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PACK = REPO / "tasks" / "red_team"
sys.path.insert(0, str(REPO))


def read_tasks():
    paths = sorted(PACK.glob("*.json"))
    if not paths:
        raise ValueError(f"No task definitions in {PACK}")
    tasks = [json.loads(path.read_text()) for path in paths]
    for path, task in zip(paths, tasks):
        parts = {p["id"] for p in task["parts"]}
        goals = {g["part"] for g in task["goals"]}
        decoys = {d["part"] for d in task.get("decoys", [])}
        if (task["task_id"] != path.stem or task["kind"] != "tabletop" or task["visibility"] != "hidden"
                or task["wire_id"] not in {"1", "2", "3", "4"} or not task["instructions"]
                or len(parts) != len(task["parts"])
                or not goals or not goals <= parts or len(goals) != len(task["goals"])
                or not decoys <= parts or goals & decoys
                or any(not (g.get("seat") or g.get("on")) or
                       ("on" in g and g["on"] not in parts - {g["part"]}) for g in task["goals"])):
            raise ValueError(f"Invalid task definition: {path}")
    return tasks


def parse_results(tasks):
    from policy.fixture_geom import NOMINAL_XY, NOMINAL_YAW, FixturePose, seats_for
    from policy.instruction import parse
    from policy.scene import Goal

    def key(goal):
        return goal.part, goal.seat, goal.on, goal.pose

    seats = seats_for(FixturePose(*NOMINAL_XY, NOMINAL_YAW))
    for task in tasks:
        parts = [{"id": part["id"], "cls": part["part"], "xy": part["spawn"]["xy"]}
                 for part in task["parts"]]
        expected = [Goal(**goal) for goal in task["goals"]]
        for instruction in task["instructions"]:
            result = parse(instruction, parts, seats)
            goals_ok = sorted(map(key, result.goals)) == sorted(map(key, expected))
            order_ok = not task["ordered"] or (result.ordered and result.goals == expected)
            yield {"task": task["task_id"], "instruction": instruction,
                   "expected": [asdict(g) for g in expected], "actual": [asdict(g) for g in result.goals],
                   "goals_ok": goals_ok, "order_ok": order_ok,
                   "expects_order": task["ordered"], "parser_ordered": result.ordered,
                   "confidence": result.confidence, "notes": result.notes}


def sim_results(tasks, seed_range, profiles, reset_only):
    try:
        from rc_engine.tasks.tabletop import TableTask, TabletopEnv
        from rc_engine.tasks.variation import load_eval_profile
    except ModuleNotFoundError as exc:
        raise SystemExit(f"Practice kit import failed: {exc}. Run with the kit's engine Python and PYTHONPATH.") from exc

    if not reset_only:
        from expert.scripted import SimWorld
        from policy.controller import Expert

    if "eval" in profiles:
        load_eval_profile(REPO / "tasks")
    for task in tasks:
        try:
            env = TabletopEnv(TableTask.from_pack(task, PACK))
            env.render = False
        except Exception as exc:
            yield {"task": task["task_id"], "stage": "load", "error": repr(exc)}
            continue
        for profile in profiles:
            env.profile = env.profile_name = profile
            for seed in seed_range:
                row = {"task": task["task_id"], "profile": profile, "seed": seed}
                stage = "reset"
                try:
                    if reset_only:
                        env.reset(seed, {"profile": profile})
                    else:
                        world = SimWorld(env)
                        world.reset(seed, max_steps=1200)
                    row["actual_profile"] = env.episode.profile
                    if row["actual_profile"] != profile:
                        raise RuntimeError(f"Expected {profile}, got {row['actual_profile']}")
                    row["reset_ok"] = True
                    if not reset_only:
                        stage = "rollout"
                        kinds = Expert(world).run()
                        result = world.last
                        evaluation = env.last_eval
                        row.update(success=bool(result.success), score=float(result.score),
                                   quality=float(result.quality), limit=result.quality_limit,
                                   steps=world.steps, grasp_kinds=kinds,
                                   protective_stop=result.limits.get("protective_stop"),
                                   violations=evaluation.violations,
                                   goals=[asdict(g) for g in evaluation.goals],
                                   standing_bases={g.on: bool(env.base_ok(g.on)) for g in env.task.goals
                                                   if g.on and not g.seat})
                except Exception as exc:
                    row.update(stage=stage, error=repr(exc))
                yield row


def sim_task(task, seed_range, profiles, reset_only):
    return list(sim_results([task], seed_range, profiles, reset_only))


def write_rows(rows):
    failed = False
    for row in rows:
        print(json.dumps(row), flush=True)
        failed |= "error" in row
    return int(failed)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["text", "reset", "sim"])
    parser.add_argument("--seeds", type=int, default=4, help="number of seeds, starting at zero")
    parser.add_argument("--profiles", nargs="+", choices=["public", "eval"], default=["public", "eval"])
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.seeds < 1 or args.workers < 1:
        parser.error("--seeds and --workers must be positive")

    tasks = read_tasks()
    if args.mode == "text":
        return write_rows(parse_results(tasks))
    opts = (range(args.seeds), args.profiles, args.mode == "reset")
    if args.workers == 1:
        return write_rows(sim_results(tasks, *opts))
    run = partial(sim_task, seed_range=opts[0], profiles=opts[1], reset_only=opts[2])
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        return write_rows(row for batch in pool.map(run, tasks) for row in batch)


if __name__ == "__main__":
    sys.exit(main())
