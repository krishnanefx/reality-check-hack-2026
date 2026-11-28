"""Audit the blind task pack or benchmark the scripted controller in the practice kit."""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PACK = REPO / "tasks" / "red_team"
sys.path.insert(0, str(REPO))


def read_tasks():
    paths = sorted(PACK.glob("*.json"))
    if not paths:
        raise ValueError(f"No task definitions in {PACK}")
    tasks = [json.loads(path.read_text()) for path in paths]
    wires = set()
    for path, task in zip(paths, tasks):
        parts = {p["id"] for p in task["parts"]}
        goals = {g["part"] for g in task["goals"]}
        decoys = {d["part"] for d in task.get("decoys", [])}
        if (task["task_id"] != path.stem or task["kind"] != "tabletop" or task["visibility"] != "hidden"
                or task["wire_id"] in wires or not task["instructions"] or len(parts) != len(task["parts"])
                or not goals or not goals <= parts or len(goals) != len(task["goals"])
                or not decoys <= parts or goals & decoys
                or any(not (g.get("seat") or g.get("on")) or
                       ("on" in g and g["on"] not in parts - {g["part"]}) for g in task["goals"])):
            raise ValueError(f"Invalid task definition: {path}")
        wires.add(task["wire_id"])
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
            for seed in seed_range:
                row = {"task": task["task_id"], "profile": profile, "seed": seed}
                stage = "reset"
                try:
                    obs = env.reset(seed, {"profile": profile})
                    row["reset_ok"] = True
                    if not reset_only:
                        stage = "rollout"
                        world = SimWorld(env)
                        world.obs, world.last, world.steps = obs, None, 0
                        world.max_steps, world.recorder, world._scene = 1200, None, None
                        kinds = Expert(world).run()
                        result = world.last
                        row.update(success=bool(result.success), score=float(result.score),
                                   quality=float(result.quality), limit=result.quality_limit,
                                   steps=world.steps, grasp_kinds=kinds,
                                   placed={g.part: bool(env._goal_ok(g)) for g in env.task.goals})
                except Exception as exc:
                    row.update(stage=stage, error=repr(exc))
                yield row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["text", "reset", "sim"])
    parser.add_argument("--seeds", type=int, default=4, help="number of seeds, starting at zero")
    parser.add_argument("--profiles", nargs="+", choices=["public", "eval"], default=["public", "eval"])
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be positive")

    tasks = read_tasks()
    rows = (parse_results(tasks) if args.mode == "text"
            else sim_results(tasks, range(args.seeds), args.profiles, args.mode == "reset"))
    failures = 0
    for row in rows:
        print(json.dumps(row), flush=True)
        failures += "error" in row
    return int(failures > 0)


if __name__ == "__main__":
    sys.exit(main())
