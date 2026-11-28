"""Closed-loop evaluation of our FLUX policy in the judge's engine, on the judge's image and GPU.

One container per task: loads rcpolicy.flux_policy.FluxPolicy from an export on the `rc-flux` Volume
(/flux/exports/<export>, as modal_app/flux_train.py writes it), then plays seeds with rceval.inproc
(engine in-process, the exact /act observation, the 90 s /act budget timed on act()). Results go to
/flux/evals/<export>/<label>.jsonl. The kit's engine is uploaded from the local pack (not in the repo).

    modal run modal_app/practice_eval.py --export v1 --tasks bolt_to_tray,bolt_and_nut_to_fixture --seeds 0-3
    modal run modal_app/practice_eval.py --stub --tasks bolt_to_tray --seeds 0   # harness check, no model
"""

import json
import os
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[1]
PACK_ENGINE = Path(os.environ.get("RC_PACK_ENGINE", REPO / "reality-check-contestant-pack/reality-check-practice/engine"))
FLUX_SRC = Path(os.environ.get("FLUX_SRC", REPO))  # flux_action/ is vendored at the repo root
JUDGE_IMAGE = "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"
IGNORE = ["**/__pycache__", "**/*.pyc"]
EGL_VENDOR = '{"file_format_version": "1.0.0", "ICD": {"library_path": "libEGL_nvidia.so.0"}}'

image = (
    modal.Image.from_registry(JUDGE_IMAGE)
    .entrypoint([])
    .run_commands(
        "apt-get update && apt-get install -y --no-install-recommends libegl1 libgl1 libglx-mesa0 libgl1-mesa-dri "
        "libosmesa6 && rm -rf /var/lib/apt/lists/*",
        "mkdir -p /usr/share/glvnd/egl_vendor.d && echo '" + EGL_VENDOR + "' > /usr/share/glvnd/egl_vendor.d/10_nvidia.json",
        "python -m pip install --no-cache-dir mujoco==4.0.1",
    )
    .env({"F3_NATTEN_BACKEND": "flex-fna", "PYTHONPATH": "/opt/engine:/opt/repo:/opt/repo/rc_sdk:/opt/flux",
          "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "NVIDIA_DRIVER_CAPABILITIES": "all"})
    .add_local_dir(PACK_ENGINE / "rc_engine", "/opt/engine/rc_engine", ignore=IGNORE)
    .add_local_dir(REPO / "rcpolicy", "/opt/repo/rcpolicy", ignore=IGNORE)
    .add_local_dir(REPO / "rc_sdk" / "rc_sdk", "/opt/repo/rc_sdk/rc_sdk", ignore=IGNORE)
    .add_local_dir(REPO / "expert", "/opt/repo/expert", ignore=IGNORE)
    .add_local_dir(REPO / "datagen", "/opt/repo/datagen", ignore=IGNORE)
    .add_local_dir(REPO / "rceval", "/opt/repo/rceval", ignore=IGNORE)
    .add_local_dir(FLUX_SRC / "flux_action", "/opt/flux/flux_action", ignore=IGNORE)
)
flux = modal.Volume.from_name("rc-flux", create_if_missing=True, version=2)
app = modal.App("rc-practice-eval")


def _pick_gl() -> str:
    import subprocess

    probe = "import mujoco; c = mujoco.GLContext(64, 48); c.make_current(); c.free()"
    ok = subprocess.run(["python", "-c", probe], env={**os.environ, "MUJOCO_GL": "egl"}, capture_output=True)
    os.environ["MUJOCO_GL"] = "egl" if ok.returncode == 0 else "osmesa"
    if ok.returncode:
        print(f"[eval] EGL probe failed, using osmesa: {ok.stderr.decode()[-300:]}", flush=True)
    return os.environ["MUJOCO_GL"]


def _weights_dir(export: str, overrides: dict) -> str:
    """The export folder, with rc_policy.json overridden (chunk/mode/lead) in a scratch copy of links."""
    src = Path("/flux/exports") / export
    if not overrides:
        return str(src)
    dst = Path("/tmp/weights") / export
    dst.mkdir(parents=True, exist_ok=True)
    for p in src.iterdir():
        if p.name != "rc_policy.json" and not (dst / p.name).exists():
            (dst / p.name).symlink_to(p)
    cfg = json.loads((src / "rc_policy.json").read_text()) if (src / "rc_policy.json").exists() else {}
    cfg.update(overrides)
    (dst / "rc_policy.json").write_text(json.dumps(cfg))
    return str(dst)


@app.function(image=image, gpu="RTX-PRO-6000", cpu=8.0, memory=65536, timeout=3 * 3600, volumes={"/flux": flux})
def eval_task(export: str, task: str, seeds: list, profile: str = "public", overrides: dict | None = None,
              stub: bool = False, label: str = "") -> list:
    import time

    gl = _pick_gl()
    if stub:
        os.environ["RC_FLUX_STUB"] = "1"
    os.environ["RC_WEIGHTS_DIR"] = _weights_dir(export, overrides or {}) if not stub else "/tmp/none"
    from rceval.inproc import evaluate
    from rcpolicy.flux_policy import FluxPolicy

    t0 = time.time()
    policy = FluxPolicy()
    policy.load()
    load_s = time.time() - t0
    print(f"[eval] {task}: load {load_s:.0f}s, MUJOCO_GL={gl}", flush=True)
    rows = evaluate(policy, [task], seeds, profile=profile, log=lambda m: print(m, flush=True))
    for r in rows:
        r.update(export=export, overrides=overrides or {}, load_s=round(load_s, 1), gl=gl)
    if not stub:
        out = Path("/flux/evals") / export / f"{label or 'eval'}.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("a") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        flux.commit()
    return rows


@app.function(image=image, gpu="RTX-PRO-6000", cpu=8.0, memory=65536, timeout=3600, volumes={"/flux": flux})
def probe_task(export: str, tasks: list, seeds: list, every: int = 30) -> list:
    """rceval/probe.py: the policy's predictions on the expert's own observations (open loop)."""
    _pick_gl()
    os.environ["RC_WEIGHTS_DIR"] = _weights_dir(export, {})
    from rceval.probe import probe
    from rcpolicy.flux_policy import FluxPolicy

    policy = FluxPolicy()
    policy.load()
    rows = []
    for t in tasks:
        for s in seeds:
            rows += probe(policy, t, s, every=every, log=lambda m: print(m, flush=True))
    return rows


@app.function(image=image, cpu=1.0, memory=4096, timeout=14 * 3600, volumes={"/flux": flux})
def watch(run: str, tag: str, steps: list, tasks: list, seeds: list, configs: dict | None = None,
          kill_step: int = 0, train_call: str = "") -> list:
    """Unattended checkpoint evals: for each step, wait for /flux/runs/<run>-<tag>/step-<n>/COMPLETE, export it
    as <run>-<tag>-s<n> (rc-flux-train export), play `tasks` x `seeds` under every config in `configs`
    ({label: rc_policy overrides}) and write /flux/evals/<export>/summary.json. At `kill_step`, a run with 0
    successes so far is stopped (cancels FunctionCall `train_call`). Spawn it on the deployed app."""
    import time

    export_fn = modal.Function.from_name("rc-flux-train", "export")
    configs = configs or {"default": {}}
    ckpt_root = Path(f"/flux/runs/{run}-{tag}")
    history, any_success = [], False
    for step in steps:
        marker = ckpt_root / f"step-{step}" / "COMPLETE"
        while True:
            flux.reload()
            if marker.exists():
                break
            if train_call:
                try:
                    modal.FunctionCall.from_id(train_call).get(timeout=0)
                    flux.reload()
                    if not marker.exists():
                        print(f"[watch] training ended without step {step}", flush=True)
                        return history
                except (TimeoutError, modal.exception.TimeoutError):  # still running
                    pass
                except Exception as err:  # the training call failed or was cancelled
                    print(f"[watch] training call ended: {type(err).__name__}: {err}"[:300], flush=True)
                    flux.reload()
                    if not marker.exists():
                        return history
            time.sleep(60)
        name = f"{run}-{tag}-s{step}"
        t0 = time.time()
        export_fn.remote(run=run, step=step, tag=tag, name=name)
        flux.reload()
        summary = {"export": name, "step": step, "export_s": round(time.time() - t0), "configs": {}}
        for label, overrides in configs.items():
            args = [(name, t, seeds, "public", overrides, False, label) for t in tasks]
            rows = [r for res in eval_task.starmap(args, return_exceptions=True)
                    for r in (res if isinstance(res, list) else [{"error": repr(res)[:300]}])]
            ok = [r for r in rows if "score" in r]
            per_task = {t: {"success": sum(r["success"] for r in ok if r["task"] == t),
                            "n": sum(1 for r in ok if r["task"] == t),
                            "mean": round(sum(r["score"] for r in ok if r["task"] == t)
                                          / max(1, sum(1 for r in ok if r["task"] == t)), 2)} for t in tasks}
            summary["configs"][label] = {"success": sum(r["success"] for r in ok), "episodes": len(rows),
                                         "mean_score": round(sum(r["score"] for r in ok) / max(1, len(ok)), 2),
                                         "max_act_s": max((r["act_s"] for r in ok), default=0),
                                         "errors": len(rows) - len(ok), "per_task": per_task}
            any_success = any_success or summary["configs"][label]["success"] > 0
        out = Path("/flux/evals") / name / "summary.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=2))
        flux.commit()
        print("[watch] " + json.dumps(summary), flush=True)
        history.append(summary)
        if kill_step and step >= kill_step and not any_success and train_call:
            modal.FunctionCall.from_id(train_call).cancel()
            print(f"[watch] step {step}: still 0 successes, training cancelled", flush=True)
            break
    return history


def _seeds(text: str) -> list:
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out.extend(range(int(a), int(b) + 1) if b else [int(a)])
    return out


@app.local_entrypoint()
def main(export: str = "v1", tasks: str = "bolt_to_tray,bolt_and_nut_to_fixture", seeds: str = "0-3",
         profile: str = "public", chunk: int = 0, mode: str = "", lead: int = -1, stub: bool = False, label: str = "",
         steps: int = 0, guidance: float = -1.0, sampler: str = "", probe: bool = False):
    if probe:  # modal run modal_app/practice_eval.py --probe --export s1-st1 --tasks bolt_to_tray --seeds 0-1
        rows = probe_task.remote(export, tasks.split(","), _seeds(seeds))
        good = [r for r in rows if "err_pred" in r]
        print(json.dumps({"probes": len(good),
                          "err_pred_mean": round(sum(r["err_pred"] for r in good) / max(1, len(good)), 3),
                          "err_still_mean": round(sum(r["err_still"] for r in good) / max(1, len(good)), 3),
                          "cos_mean": round(sum(r["cos"] for r in good) / max(1, len(good)), 2)}), flush=True)
        return
    overrides = {k: v for k, v in (("chunk", chunk or None), ("mode", mode or None),
                                   ("lead", lead if lead >= 0 else None), ("steps", steps or None),
                                   ("guidance", guidance if guidance >= 0 else None), ("sampler", sampler or None))
                 if v is not None}
    args = [(export, t, _seeds(seeds), profile, overrides, stub, label) for t in tasks.split(",")]
    rows = [r for res in eval_task.starmap(args, return_exceptions=True)
            for r in (res if isinstance(res, list) else [{"error": repr(res)[:400]}])]
    ok = [r for r in rows if "score" in r]
    print(json.dumps({"episodes": len(rows), "success": sum(r["success"] for r in ok),
                      "mean_score": round(sum(r["score"] for r in ok) / max(1, len(ok)), 2),
                      "max_act_s": max((r["act_s"] for r in ok), default=0)}))
