"""Unattended stage hand-off: when run A's checkpoint `at_step` is exported, stop A and continue on a bigger dataset.

Runs on Modal (spawn it on the deployed app), so nothing depends on a local client:
  1. wait until /flux/exports/<from_export>/rc_policy.json exists (practice_eval.watch exports each step);
  2. cancel run A's training call;
  3. wait for the datagen calls in `wait_calls` (or `wait_max_s`), then build index `index` from `sources`;
  4. make_init(<from_export>), spawn train(<index>, steps, tag, init=<from_export>), spawn practice_eval.watch.

    modal deploy modal_app/flux_stage.py
"""

import json
import time
from pathlib import Path

import modal

image = modal.Image.debian_slim(python_version="3.12")
flux = modal.Volume.from_name("rc-flux", create_if_missing=True, version=2)
app = modal.App("rc-flux-stage")


def _wait_call(call_id: str, until: float) -> str:
    while time.time() < until:
        try:
            modal.FunctionCall.from_id(call_id).get(timeout=60)
            return "done"
        except (TimeoutError, modal.exception.TimeoutError):
            continue
        except Exception as err:
            return f"ended: {type(err).__name__}"
    return "still running"


@app.function(image=image, cpu=1.0, memory=2048, timeout=20 * 3600, volumes={"/flux": flux})
def handoff(from_export: str, stop_call: str, index: str, sources: str, weights: str, steps: int, tag: str,
            watch_steps: list, wait_calls: list | None = None, wait_max_s: int = 3600,
            tasks: list | None = None, seeds: list | None = None, configs: dict | None = None,
            require_signal: bool = False, signal_wait_s: int = 7200) -> dict:
    """`require_signal`: after stopping run A, continue only if /flux/evals/<from_export>/summary.json (written by
    practice_eval.watch) shows a success or a nonzero mean score under any config; otherwise stop there."""
    log = {"from_export": from_export}
    marker = Path("/flux/exports") / from_export / "rc_policy.json"
    while True:
        flux.reload()
        if marker.exists():
            break
        time.sleep(60)
    time.sleep(30)  # let the export's final commit land
    modal.FunctionCall.from_id(stop_call).cancel()
    log["stopped"] = stop_call
    print(json.dumps(log), flush=True)
    if require_signal:
        summary = Path("/flux/evals") / from_export / "summary.json"
        until = time.time() + signal_wait_s
        while time.time() < until:
            flux.reload()
            if summary.exists():
                break
            time.sleep(60)
        cfgs = json.loads(summary.read_text())["configs"] if summary.exists() else {}
        log["signal"] = {k: {"success": v["success"], "mean_score": v["mean_score"]} for k, v in cfgs.items()}
        if not any(v["success"] > 0 or v["mean_score"] > 0 for v in cfgs.values()):
            log["decision"] = "no signal at " + from_export + ": no continuation run"
            _save(log, index, tag)
            return log
        log["decision"] = "signal: continuing"
    deadline = time.time() + wait_max_s
    log["waits"] = {c: _wait_call(c, deadline) for c in (wait_calls or [])}
    print(json.dumps(log), flush=True)
    fns = {n: modal.Function.from_name("rc-flux-train", n) for n in ("build_index", "make_init", "train")}
    log["index"] = fns["build_index"].remote(run=index, name=index, sources=sources, weights=weights).get("counts")
    print(json.dumps(log), flush=True)
    log["init"] = fns["make_init"].remote(from_export)
    train = fns["train"].spawn(run=index, steps=steps, tag=tag, init=from_export)
    log["train_call"] = train.object_id
    watch = modal.Function.from_name("rc-practice-eval", "watch").spawn(
        run=index, tag=tag, steps=watch_steps, tasks=tasks or ["bolt_to_tray", "bolt_and_nut_to_fixture"],
        seeds=seeds or [0, 1, 2, 3], configs=configs or {"chunk16": {}, "chunk8": {"chunk": 8}},
        kill_step=0, train_call=train.object_id)
    log["watch_call"] = watch.object_id
    _save(log, index, tag)
    return log


def _save(log: dict, index: str, tag: str) -> None:
    out = Path("/flux/runs") / f"{index}-{tag}.handoff.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(log, indent=2))
    flux.commit()
    print(json.dumps(log), flush=True)
