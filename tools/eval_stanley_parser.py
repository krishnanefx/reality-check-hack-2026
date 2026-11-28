"""Stress test of Stanley's parser (tools/stanley_instructions.py = policy/planner/instructions.py @ 89e960d)
against our paraphrase sets, on the same synthetic scenes as tools/eval_instruction.py, next to our parser.

    "$PY" tools/eval_stanley_parser.py [--list] [--out DIR]

Single process, pure Python. Scenes come from eval_instruction.synth_scene with the same per-file seed and the
same draw order, so both parsers see identical scenes. Scoring is eval_instruction's: the set of
(part, seat, on, pose) must equal the truth, and the part order too where the truth is ordered.
Error classes for a wrong answer (his parser):
  empty    no goals / exception
  partial  fewer goals than expected
  silent   at least as many goals as expected, but wrong (the dangerous kind: looks like a full plan)
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import random
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

import eval_instruction as ev  # noqa: E402
from policy import instruction as ins  # noqa: E402

def load_parser(path: Path):
    spec = importlib.util.spec_from_file_location("stanley_instructions", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["stanley_instructions"] = mod  # dataclasses need the module registered
    spec.loader.exec_module(mod)
    return mod


st = load_parser(REPO / "tools" / "stanley_instructions.py")
ROBOT_XY = (0.0, 0.0)  # the harness' synthetic scenes put the robot base at the origin (eval_instruction.synth_scene)
# Labels that depend on something the task rules never promise: a robot-relative position ("nearer the robot"; RULES only
# shows "nearer the tray") or a seat/part word outside the pools' vocabulary. Reported separately, not counted as his error.
# "everything" / "both parts": the truth lists the kit parts only, but clutter parts are parts too (schema: an extra part is fine).
QUESTIONABLE = re.compile(r"\brobot\b|\bcontainer\b|\bcavity\b|\bscrew\b|\d+ ?mm\b|\beverything\b|\b(?:both|all|two) (?:the )?parts\b",
                          re.I)

SETS = ["dev", "heldout", "blind2", "blind3", "review150_dev", "review150_heldout"]


def stanley_goals(text, parts, seats):
    sp = [st.ScenePart(p.id, p.shape, p.size, tuple(p.xy)) for p in parts]
    try:
        has_robot = "robot_xy" in st.parse.__code__.co_varnames[:st.parse.__code__.co_argcount]
        gl = st.parse(text, sp, tuple(seats["tray"].xy), **({"robot_xy": ROBOT_XY} if has_robot else {}))
    except Exception as e:  # noqa: BLE001
        return None, f"{type(e).__name__}: {e}"
    return [(g.part, g.seat, g.on, g.pose) for g in gl], ""


def judge(got, truth, ordered):
    """True when right. got/truth: lists of (part, seat, on, pose)."""
    if set(got) != set(truth) or len(got) != len(set(got)):
        return False
    if ordered:
        return [g[0] for g in got] == [g[0] for g in truth]
    return True


def classify(got, truth):
    if not got:
        return "empty"
    return "partial" if len(got) < len(truth) else "silent"


def run(out: Path):
    rows = []
    summary = {}
    for name in SETS:
        path = REPO / "tests" / f"paraphrases_{name}.txt"
        rng = random.Random(0)
        n = s_ok = o_ok = 0
        for it in ev.load_paraphrases(path):
            for _ in range(3 if it["near"] else 1):
                parts, seats = ev.synth_scene(it, rng)
                truth = it["goals"]
                ours = ins.parse(it["text"], parts, seats)
                ours_g = [(g.part, g.seat, g.on, g.pose) for g in ours.goals]
                got, err = stanley_goals(it["text"], parts, seats)
                ok_s = got is not None and judge(got, truth, it["ordered"])
                ok_o = judge(ours_g, truth, it["ordered"])
                n += 1
                s_ok += ok_s
                o_ok += ok_o
                rows.append({
                    "set": name, "text": it["text"], "ordered": it["ordered"], "near": it["near"],
                    "parts": it["parts"], "expected": [list(g) for g in truth],
                    "stanley": None if got is None else [list(g) for g in got], "stanley_ok": bool(ok_s),
                    "stanley_class": "ok" if ok_s else ("empty" if got is None else classify(got, truth)),
                    "stanley_err": err, "ours": [list(g) for g in ours_g], "ours_ok": bool(ok_o),
                    "questionable": bool(QUESTIONABLE.search(it["text"])),
                    "order_only": bool(not ok_s and got is not None and set(got) == set(truth)),
                })
        summary[name] = (s_ok, o_ok, n)
    out.mkdir(parents=True, exist_ok=True)
    (out / "stanley_parser_results.json").write_text(json.dumps(rows, indent=1))
    return rows, summary


def report(rows, summary):
    print(f"{'set':20s} {'items':>5s} {'Stanley':>14s} {'ours':>14s}")
    tot = [0, 0, 0]
    for k, (s, o, n) in summary.items():
        print(f"{k:20s} {n:5d} {s:4d} {100*s/n:6.1f}%   {o:4d} {100*o/n:6.1f}%")
        tot = [tot[0] + s, tot[1] + o, tot[2] + n]
    print(f"{'ALL':20s} {tot[2]:5d} {tot[0]:4d} {100*tot[0]/tot[2]:6.1f}%   {tot[1]:4d} {100*tot[1]/tot[2]:6.1f}%")
    bad = [r for r in rows if not r["stanley_ok"]]
    for c in ("empty", "partial", "silent"):
        print(c, sum(r["stanley_class"] == c for r in bad), end="; ")
    print("\n(of silent: wrong order only", sum(r["order_only"] for r in bad), ")")
    q = [r for r in rows if r["questionable"]]
    nq = len(rows) - len(q)
    print(f"questionable labels (robot-relative / out-of-pool words): {len(q)} items, his wrong "
          f"{sum(not r['stanley_ok'] for r in q)}; excluding them: his {sum(r['stanley_ok'] for r in rows if not r['questionable'])}/{nq}, "
          f"ours {sum(r['ours_ok'] for r in rows if not r['questionable'])}/{nq}")
    print("silent errors excluding questionable labels:",
          sum(r["stanley_class"] == "silent" and not r["questionable"] for r in rows if not r["stanley_ok"]))
    print("both wrong:", sum(not r["ours_ok"] for r in bad), "; ours wrong, his right:",
          sum(not r["ours_ok"] and r["stanley_ok"] for r in rows))


def run_pools(split="pilot", per_task=6, show=False):
    """Regression guard: every phrasing of the public pools on real dataset scenes (as eval_instruction.eval_pools),
    through his parser and ours. Real scenes carry real tray and robot positions."""
    tot = ok_s = ok_o = 0
    bad = []
    seen: dict[str, int] = {}
    for lab, _ in ev.episodes(split):
        task = lab["task"]
        if seen.get(task, 0) >= per_task:
            continue
        seen[task] = seen.get(task, 0) + 1
        parts = ev.parts_from_labels(lab)
        seats = ev.seats_from_labels(lab)
        truth = ev.truth_goals(lab)
        robot = ROBOT_XY  # labels carry no robot position; the base is the frame origin
        tray = tuple(seats["tray"].xy)
        pool = ev._variant_pool(task, lab["instruction"]) or ev.pool_texts(task)
        for text, when in pool:
            if when and not ev.when_holds(when, parts, tray):
                continue
            sp = [st.ScenePart(p.id, p.shape, p.size, tuple(p.xy)) for p in parts]
            has_robot = "robot_xy" in st.parse.__code__.co_varnames[:st.parse.__code__.co_argcount]
            try:
                got = [(g.part, g.seat, g.on, g.pose) for g in
                       st.parse(text, sp, tray, **({"robot_xy": tuple(robot)} if has_robot else {}))]
            except Exception:  # noqa: BLE001
                got = []
            ours = [(g.part, g.seat, g.on, g.pose) for g in ins.parse(text, parts, seats).goals]
            tot += 1
            ok_s += set(got) == set(truth)
            ok_o += set(ours) == set(truth)
            if set(got) != set(truth):
                bad.append((task, text, truth, got))
    print(f"public pools ({split}, set-equality, no order check): his {ok_s}/{tot}, ours {ok_o}/{tot}")
    if show:
        for b in bad:
            print("  WRONG:", b)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "docs" / "stanley_parser_results"))
    ap.add_argument("--parser", default=None, help="path of another version of his parser (e.g. a patched copy)")
    ap.add_argument("--pools", action="store_true", help="only the public-pool regression check on real dataset scenes")
    ap.add_argument("--fresh", action="store_true", help="add tests/paraphrases_stanley_fresh.txt (written after the patches)")
    ap.add_argument("--list", action="store_true", help="print every wrong answer of his parser")
    a = ap.parse_args()
    if a.parser:
        st = load_parser(Path(a.parser))
    if a.fresh:
        SETS.append("stanley_fresh")
    if a.pools:
        run_pools(show=a.list)
        sys.exit(0)
    rows, summary = run(Path(a.out))
    report(rows, summary)
    if a.list:
        for r in rows:
            if not r["stanley_ok"]:
                print(f"[{r['set']}] {r['stanley_class'].upper()}{' (order)' if r['order_only'] else ''} "
                      f"ours={'ok' if r['ours_ok'] else 'WRONG'}\n  {r['text']}\n  parts {r['parts']}"
                      f"\n  want {r['expected']}\n  got  {r['stanley']} {r['stanley_err']}")
