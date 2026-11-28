"""Accuracy of the instruction reader (policy/instruction.py) on every phrasing set we have.

    "$PY" tools/eval_instruction.py [--sets pools,paraphrase_dev,paraphrase_heldout,image] [--fails 25] [--dataset DIR]

Sets
  pools              every phrasing of the public pools, tasks/x_*.json and tasks/hx/*.json, each on real dataset scenes
                     (start labels of episodes of that task), so position phrasings use real positions
  paraphrase_dev     tests/paraphrases_dev.txt on synthetic scenes (the set the parser was developed against)
  paraphrase_heldout tests/paraphrases_heldout.txt (written before the parser, not used to tune it)
  image              goal-image inference on dataset episodes (ground-truth goal scene; optional noise)
  combined           text + goal image through `combine`, with the image noised like a perception model's output

A parse counts as correct when its set of goals {part, seat, on, pose} equals the truth (ids resolved), and,
where the truth is ordered, the goal order matches.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from policy import instruction as ins  # noqa: E402
from policy.fixture_geom import FixturePose, seats_for  # noqa: E402
from policy.scene import Goal  # noqa: E402

DATA = Path("/Users/krishnanadaikkappan/Robotics and AI/reality-check-hack-2026/data/perception")
ENGINE_TASKS = Path.home() / "Downloads/reality-check-practice/engine/rc_engine/assets/tasks"
CODES = {"b16": "bolt_m16x50", "b24": "bolt_m24x70", "b30": "bolt_m30x100", "n24": "nut_m24", "n30": "nut_m30",
         "n36": "nut_m36", "w33": "washer_m33"}
CLUTTER = ["nut_m12", "nut_m16", "nut_m20", "washer_m12", "washer_m16", "washer_m20"]
NOMINAL = FixturePose(0.594, 0.009, -np.pi / 2)


def key(goals) -> set:
    return {(g.part, g.seat, g.on, g.pose) for g in goals}


def order_ok(plan_goals, truth) -> bool:
    names = [g.part for g in plan_goals]
    return names == [g[0] for g in truth] if len(names) == len(truth) else False


# ------------------------------------------------------------------------------ synthetic paraphrase scenes
def parse_truth(tok: str):
    """'b30>bore_m30@w33' -> (part, seat, on, pose)"""
    a, rest = tok.split(">")
    pose = ""
    if ":" in rest:
        rest, pose = rest.split(":")
    on = ""
    if rest.startswith("^"):
        return (CODES[a], "", CODES[rest[1:]], "")
    if "@" in rest:
        rest, on = rest.split("@")
        on = CODES[on]
    return (CODES[a], rest, on, pose)


def load_paraphrases(path: Path):
    items = []
    for line in path.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        parts, goals, near, ordered, text = [x.strip() for x in line.split("|", 4)]
        items.append({"parts": [CODES[c] for c in parts.split()], "goals": [parse_truth(g) for g in goals.split()],
                      "near": None if near == "-" else near, "ordered": ordered == "o", "text": text})
    return items


def synth_scene(item, rng: random.Random):
    """Parts with positions; `near` constraints (tray=<code>|robot=<code>) are made true with a margin."""
    seats = seats_for(NOMINAL)
    tray = np.array(seats["tray"].xy)
    for _ in range(500):
        parts = []
        for cls in item["parts"]:
            parts.append(ins.P(cls, cls, (rng.uniform(0.62, 0.95), rng.uniform(-0.45, 0.25)), *ins._KIT[cls], True))
        for c in rng.sample(CLUTTER, rng.choice([0, 0, 1, 2, 3])):
            sh, sz = c.split("_")
            parts.append(ins.P(c, c, (rng.uniform(0.62, 0.95), rng.uniform(-0.45, 0.25)), sh, int(sz[1:]), False))
        ok = not any(abs(p.xy[0] - 0.594) < 0.16 and abs(p.xy[1] - 0.009) < 0.16 for p in parts)  # off the fixture
        if ok and item["near"]:
            ref_name, code = item["near"].split("=")
            ref = tray if ref_name == "tray" else np.zeros(2)
            tgt = next(p for p in parts if p.cls == CODES[code])
            same = [p for p in parts if p.shape == tgt.shape]
            d = {p.id: float(np.linalg.norm(np.array(p.xy) - ref)) for p in same}
            ok = all(d[tgt.id] + 0.04 < d[o.id] for o in same if o.id != tgt.id)
        if ok:
            return parts, seats
    raise RuntimeError("cannot place parts")


def with_poses(parts, goals):
    """Start poses for synthetic parts: lying on the table (bolts that a washer goes onto stand on their head)."""
    standing = {g[2] for g in goals if g[2] and not g[1]}
    out = []
    for p in parts:
        R = np.eye(3)
        z = 0.012
        if p.cls in standing:
            R = np.array([[0.0, 0, 1.0], [0, 1.0, 0], [-1.0, 0, 0]])  # body +x points down: standing on its head
            z = 0.06
        out.append(ins.P(p.id, p.cls, p.xy, p.shape, p.size, p.kit, np.array([p.xy[0], p.xy[1], z]), R))
    return out


def synth_goal_scene(start, goals, seats, noise, rng):
    """The finished scene: goal parts seated per `goals` (our own simple seated poses), the rest unmoved."""
    byid = {p.id: p for p in start}
    G = {p.id: ins.P(p.id, p.cls, p.xy, p.shape, p.size, p.kit, p.pos.copy(), p.R.copy()) for p in start}
    head_up = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])
    head_up = np.array([[0.0, 0, 1.0], [0, 1.0, 0], [-1.0, 0, 0]]).T  # body +x -> world +z
    for k, (part, seat, on, pose) in enumerate(goals):
        g = G[part]
        if not seat and on:  # washer around a standing bolt
            b = byid[on]
            g.pos = np.array([b.pos[0], b.pos[1], 0.021])
        elif seat == "tray":
            t = seats["tray"]
            n_tray = sum(1 for x in goals if x[1] == "tray")
            slot = sum(1 for x in goals[:k] if x[1] == "tray")  # the engine's slots run along the tray's local y
            xy = t.world((0.0, -t.half[1] + (slot + 0.5) * 2 * t.half[1] / n_tray))
            g.pos = np.array([xy[0], xy[1], 0.06 if pose else 0.012])
            g.R = np.array([[0.0, 0, 1.0], [0, 1.0, 0], [-1.0, 0, 0]]) if pose else np.eye(3)
        else:
            s_ = seats[seat]
            if g.shape == "bolt":
                g.pos = np.array([s_.xy[0], s_.xy[1], s_.top_z - 0.03])
                g.R = head_up
            elif g.shape == "washer":
                g.pos = np.array([s_.xy[0], s_.xy[1], s_.top_z + 0.0035])
            else:
                g.pos = np.array([s_.xy[0], s_.xy[1], s_.floor_z + 0.008])
    out = []
    for g in G.values():
        pos = g.pos + (rng.normal(0, noise, 3) if noise else 0)
        out.append(ins.P(g.id, g.cls, (float(pos[0]), float(pos[1])), g.shape, g.size, g.kit, pos, g.R))
    return out


def eval_combined_paraphrases(path: Path, noise=0.01, seed=0, label=""):
    rng = random.Random(seed)
    nrng = np.random.default_rng(seed)
    ok = ok_text = tot = silent_bad = 0
    for it in load_paraphrases(path):
        for _ in range(3 if it["near"] else 1):
            parts, seats = synth_scene(it, rng)
            start = with_poses(parts, it["goals"])
            goal = synth_goal_scene(start, it["goals"], seats, noise, nrng)
            text_plan = ins.parse(it["text"], start, seats)
            ig, ic, _, matched = ins.infer_with_matches(start, goal, seats)
            plan = ins.combine(text_plan, ig, ic, start, None, matched)
            tot += 1
            ok += key(plan.goals) == set(it["goals"])
            ok_text += key(text_plan.goals) == set(it["goals"])
    print(f"{label} combined (image noise {noise * 100:.0f} cm): {ok}/{tot} = {100 * ok / tot:.1f}%  (text alone {ok_text}/{tot})")


def eval_paraphrases(path: Path, seed=0, reps=3, show=0, label=""):
    rng = random.Random(seed)
    items = load_paraphrases(path)
    ok = tot = 0
    exact_order = tot_order = 0
    fails = []
    confs_ok, confs_bad = [], []
    for it in items:
        for _ in range(reps if it["near"] else 1):
            parts, seats = synth_scene(it, rng)
            plan = ins.parse(it["text"], parts, seats)
            good = key(plan.goals) == set(it["goals"])
            if good and it["ordered"]:
                tot_order += 1
                o_ok = order_ok(plan.goals, it["goals"])
                exact_order += o_ok
                good = bool(o_ok)  # where the instruction fixes the order, the goal order must match too
            tot += 1
            ok += good
            (confs_ok if good else confs_bad).append(plan.confidence)
            if not good:
                fails.append((it["text"], sorted(it["goals"]), sorted(key(plan.goals)), plan.confidence, plan.notes))
    print(f"{label or path.name}: {ok}/{tot} = {100 * ok / tot:.1f}%   order ok where ordered: {exact_order}/{tot_order}"
          f"   mean conf right {np.mean(confs_ok):.2f} wrong {np.mean(confs_bad) if confs_bad else float('nan'):.2f}")
    for f in fails[:show]:
        print("  FAIL:", f[0], "\n    want", f[1], "\n    got ", f[2], f[3], f[4])
    return ok, tot, fails


# ------------------------------------------------------------------------------ dataset episodes
def episodes(split: str, tasks: set | None = None, limit: int | None = None):
    d = DATA / split
    for p in sorted(d.glob("*__start")):
        lab = p / "labels.json"
        gl = d / (p.name[: -len("__start")] + "__goal") / "labels.json"
        if not lab.exists() or not gl.exists():
            continue
        s = json.loads(lab.read_text())
        if tasks and s["task"] not in tasks:
            continue
        yield s, json.loads(gl.read_text())


def parts_from_labels(lab, noise=0.0, rng=None):
    out = []
    for i in lab["instances"]:
        if i["name"] in {"robot", "fixture"}:
            continue
        pos = np.array(i["pos"])
        R = np.array(i["R"])
        if noise and rng is not None:
            pos = pos + rng.normal(0, noise, 3)
        out.append(_mk(i, pos, R))
    return out


def _mk(i, pos, R):
    shape, size = ins._KIT.get(i["class"], ("", 0))
    if not shape:
        sh, sz = i["class"].split("_")[:2]
        shape, size = sh, int("".join(c for c in sz if c.isdigit())[:2])
    return ins.P(i["name"], i["class"], (float(pos[0]), float(pos[1])), shape, size, i["class"] in ins._KIT, pos, R)


def seats_from_labels(lab):
    fp = lab["fixture_pose"]
    return seats_for(FixturePose(fp["x"], fp["y"], fp["yaw"]))


def truth_goals(lab):
    return [(g["part"], g["seat"], g["on"], g["pose"]) for g in lab["goals"]]


# ------------------------------------------------------------------------------ pools
def pool_texts(task: str):
    """[(text, when)] for a task id from the engine assets or our packs."""
    for base in (ENGINE_TASKS, REPO / "tasks", REPO / "tasks" / "hx"):
        f = base / f"{task}.json"
        if f.exists():
            d = json.loads(f.read_text())
            pools = []
            if d.get("variants"):
                for v in d["variants"]:
                    pools.append(v.get("instructions", []))
            else:
                pools.append(d.get("instructions", []))
            out = []
            for pool in pools:
                for e in pool:
                    out.append((e, ()) if isinstance(e, str) else (e["text"], tuple(e.get("when", ()))))
            return out
    return []


def when_holds(when, parts, tray_xy):
    for cond in when:
        kind, name, ref = cond.split(":")
        mine = next((p for p in parts if p.id == name), None)
        if mine is None:
            return False
        r = np.array(tray_xy) if ref == "tray" else np.zeros(2)
        dm = np.linalg.norm(np.array(mine.xy) - r)
        for p in parts:
            if p.id != name and p.shape == mine.shape and np.linalg.norm(np.array(p.xy) - r) < dm + 0.03:
                return False
    return True


def eval_pools(split="pilot", per_task=6, show=0):
    all_ok = all_tot = 0
    fails = []
    seen_tasks: dict[str, int] = {}
    per = {}
    for lab, glab in episodes(split):
        task = lab["task"]
        if seen_tasks.get(task, 0) >= per_task:
            continue
        seen_tasks[task] = seen_tasks.get(task, 0) + 1
        parts = parts_from_labels(lab)
        seats = seats_from_labels(lab)
        truth = set(truth_goals(lab))
        tray = seats["tray"].xy
        # pools of the task whose variant matches this scene's goals: use the episode's own phrasing's pool
        texts = pool_texts(task)
        own = lab["instruction"]
        variant_pool = _variant_pool(task, own)
        for text, when in variant_pool or texts:
            if when and not when_holds(when, parts, tray):
                continue
            plan = ins.parse(text, parts, seats)
            good = key(plan.goals) == truth
            per.setdefault(task, [0, 0])
            per[task][0] += good
            per[task][1] += 1
            all_ok += good
            all_tot += 1
            if not good:
                fails.append((task, text, sorted(truth), sorted(key(plan.goals)), plan.confidence, plan.notes))
    print(f"pools ({split}): {all_ok}/{all_tot} = {100 * all_ok / max(1, all_tot):.1f}%")
    for t, (a, b) in sorted(per.items()):
        print(f"   {t:32s} {a}/{b}")
    for f in fails[:show]:
        print("  FAIL:", f)
    return all_ok, all_tot, fails


def _variant_pool(task, own):
    for base in (ENGINE_TASKS, REPO / "tasks", REPO / "tasks" / "hx"):
        f = base / f"{task}.json"
        if f.exists():
            d = json.loads(f.read_text())
            pools = [v.get("instructions", []) for v in d["variants"]] if d.get("variants") else [d.get("instructions", [])]
            for pool in pools:
                texts = [e if isinstance(e, str) else e["text"] for e in pool]
                if own in texts:
                    return [(e, ()) if isinstance(e, str) else (e["text"], tuple(e.get("when", ()))) for e in pool]
    return []


# ------------------------------------------------------------------------------ goal image
def eval_image(split="val", noise=0.0, show=0, seed=0, combined=False):
    rng = np.random.default_rng(seed)
    ok = tot = 0
    ok_text = 0
    fails = []
    for lab, glab in episodes(split):
        start = parts_from_labels(lab)
        seats = seats_from_labels(lab)
        goal = parts_from_labels(glab, noise, rng)
        truth = set(truth_goals(lab))
        goals, conf, notes, matched = ins.infer_with_matches(start, goal, seats)
        if combined:
            text_plan = ins.parse(lab["instruction"], start, seats)
            plan = ins.combine(text_plan, goals, conf, start, None, matched)
            goals = plan.goals
            ok_text += key(text_plan.goals) == truth
        good = key(goals) == truth
        tot += 1
        ok += good
        if not good:
            fails.append((lab["task"], lab["seed"], lab["instruction"], sorted(truth), sorted(key(goals)), notes))
    name = "combined" if combined else "image"
    extra = f"   text alone {ok_text}/{tot}" if combined else ""
    print(f"{name} ({split}, noise {noise * 100:.1f} cm): {ok}/{tot} = {100 * ok / max(1, tot):.1f}%{extra}")
    for f in fails[:show]:
        print("  FAIL:", f)
    return ok, tot, fails


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="pools,paraphrase_dev,paraphrase_heldout,image,combined")
    ap.add_argument("--fails", type=int, default=0)
    ap.add_argument("--split", default="val")
    ap.add_argument("--pool-split", default="pilot")
    args = ap.parse_args()
    sets = args.sets.split(",")
    tests = REPO / "tests"
    if "pools" in sets:
        eval_pools(args.pool_split, show=args.fails)
    if "paraphrase_dev" in sets:
        eval_paraphrases(tests / "paraphrases_dev.txt", show=args.fails, label="paraphrase_dev")
    if "paraphrase_heldout" in sets:
        eval_paraphrases(tests / "paraphrases_heldout.txt", show=args.fails, label="paraphrase_heldout")
    if "paraphrase_blind2" in sets:
        eval_paraphrases(tests / "paraphrases_blind2.txt", show=args.fails, label="paraphrase_blind2")
    if "paraphrase_blind3" in sets:
        eval_paraphrases(tests / "paraphrases_blind3.txt", show=args.fails, label="paraphrase_blind3")
    if "combined_paraphrase" in sets:
        for f in ("paraphrases_dev", "paraphrases_heldout", "paraphrases_blind2", "paraphrases_blind3",
                  "paraphrases_review150_dev", "paraphrases_review150_heldout"):
            for nz in (0.0, 0.01):
                eval_combined_paraphrases(tests / f"{f}.txt", nz, label=f)
    for nm in ("review150_dev", "review150_heldout"):
        if f"paraphrase_{nm}" in sets:
            eval_paraphrases(tests / f"paraphrases_{nm}.txt", show=args.fails, label=f"paraphrase_{nm}")
    if "image" in sets:
        for nz in (0.0, 0.01, 0.02):
            eval_image(args.split, nz, show=args.fails if nz == 0 else 0)
    if "combined" in sets:
        for nz in (0.0, 0.02):
            eval_image(args.split, nz, combined=True)
