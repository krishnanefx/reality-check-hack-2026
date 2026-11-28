"""Report on modal_app/team_bench.py rows: a per-task table against our expert, or failures by points lost.

    python3 scripts/team_bench_report.py stanley-v3 krishnan            # table
    python3 scripts/team_bench_report.py --failures stanley-v3 krishnan # failures, seeds, instructions

Reads RC_BENCH_LOGS (default ~/rc-work/logs): team_bench_<policy>.log (live stdout) and .jsonl, and
fork_all.jsonl (our expert's sweep) for the expert column.
"""
import collections
import json
import os
import sys
from pathlib import Path

LOGS = Path(os.environ.get("RC_BENCH_LOGS", Path.home() / "rc-work/logs"))


def rows(name):
    jl, log = LOGS / f"team_bench_{name}.jsonl", LOGS / f"team_bench_{name}.log"
    out = {}
    text = "".join(f.read_text() for f in (log, jl) if f.exists())  # live stdout + finished containers
    dec, i = json.JSONDecoder(), 0
    while (i := text.find('{"task"', i)) >= 0:  # container stdout can interleave; decode each row object
        try:
            r, end = dec.raw_decode(text, i)
            out[(r["task"], r.get("seed"))] = r
            i = end
        except json.JSONDecodeError:
            i += 1
    return list(out.values())


def expert():
    d = collections.defaultdict(list)
    path = LOGS / "fork_all.jsonl"
    for line in (path.read_text().splitlines() if path.exists() else []):
        if line.startswith("{"):
            r = json.loads(line)
            if r.get("task"):
                d[r["task"]].append(bool(r.get("success")))
    return {t: sum(v) / len(v) for t, v in d.items()}


def main(names):
    ex = expert()
    tables = {n: collections.OrderedDict() for n in names}
    for n in names:
        for r in rows(n):
            tables[n].setdefault(r["task"], []).append(r)
    tasks = sorted({t for n in names for t in tables[n]}, key=lambda t: (t.startswith("var_"), t))
    print(f"{'task':32s} {'expert':>6s} " + " ".join(f"{n:>22s}" for n in names))
    for t in tasks:
        cells = []
        for n in names:
            rs = tables[n].get(t, [])
            if not rs:
                cells.append(f"{'-':>22s}")
                continue
            ok = sum(r["success"] for r in rs)
            cells.append(f"{ok}/{len(rs)} {sum(r['score'] for r in rs) / len(rs):5.1f} {max(r['steps'] for r in rs):4d}st".rjust(22))
        print(f"{t:32s} {ex.get(t, float('nan')) * 100:5.0f}% " + " ".join(cells))
    for n in names:
        rs = [r for t in tables[n].values() for r in t]
        if rs:
            pub = [r for r in rs if not r["task"].startswith("var_")]
            var = [r for r in rs if r["task"].startswith("var_")]
            m = lambda xs: sum(r["score"] for r in xs) / max(1, len(xs))
            print(f"{n}: {len(rs)} eps, success {sum(r['success'] for r in rs)}, public mean {m(pub):.1f} ({len(pub)}), "
                  f"variant mean {m(var):.1f} ({len(var)}), stops {sum(bool(r.get('protective_stop')) for r in rs)}, "
                  f"errors {sum(bool(r.get('error')) for r in rs)}, over_budget {sum(r['over_budget'] for r in rs)}")


def failures(names):
    data = {n: rows(n) for n in names}
    ok_scores = collections.defaultdict(list)
    for rs in data.values():
        for r in rs:
            if r["success"]:
                ok_scores[r["task"]].append(r["score"])
    ref = {t: sum(v) / len(v) for t, v in ok_scores.items()}
    for n in names:
        by = collections.defaultdict(list)
        for r in data[n]:
            if not r["success"]:
                by[r["task"]].append(r)
        lost = {t: sum(ref.get(t, 100.0) - r["score"] for r in rs) for t, rs in by.items()}
        print(f"\n## {n}: {sum(lost.values()):.0f} pts lost over {len(data[n])} eps")
        for t in sorted(lost, key=lost.get, reverse=True):
            rs = sorted(by[t], key=lambda r: r["seed"])
            print(f"- {t}: {len(rs)} fail, -{lost[t]:.0f} pts, seeds {[r['seed'] for r in rs]}")
            for r in rs:
                stop = r.get("protective_stop")
                why = (f"pstop {stop['limit']}={stop['value']}@{stop['step']}" if stop else
                       "over budget" if r["over_budget"] else f"timeout {r['steps']}st" if r["steps"] >= 1200 else f"{r['steps']}st")
                print(f"    s{r['seed']} {r['score']:5.1f} goals={r['goals_met']} act={r['act_s']}s {why} | {r['instruction']}")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "--failures":
        failures(args[1:])
    else:
        main(args)
