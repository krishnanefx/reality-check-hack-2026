"""Open-loop probe: does the policy predict what the expert does next, on the expert's own observations?

The planner expert plays `task`/`seed` in the engine; every `every` steps its observation (encoded exactly as
/act carries it) is stored with the expert's next `horizon` commanded targets. The policy then predicts a
chunk from each stored observation. Reports per probe: joint error of the chunk end vs the expert's target
(rad, max over joints), the same for "stand still" (a baseline), the cosine between predicted and expert
displacement, and both gripper commands.
"""

from __future__ import annotations

import json

import numpy as np


def probe(policy, task_id: str, seed: int, *, every: int = 30, horizon: int = 16, profile: str = "public",
          log=print) -> list[dict]:
    from rc_engine.schema import encode_obs
    from rc_engine.tasks import tabletop as tt

    from datagen.mujoco_record import use_profile
    from expert.planner.rc_scene import run_episode
    from expert.planner.variants import task as lookup
    from rcpolicy.flux_policy import decode_views

    env = tt.TabletopEnv(lookup(task_id))
    use_profile(env, profile)
    env_step = env.step
    store, targets, grips, last = {}, [], [], {}

    def step(action):
        k = env.step_count
        if k % every == 0 and "obs" in last:
            store[k] = encode_obs(env.spec, k, last["obs"], 90)
        res = env_step(action)
        targets.append(np.asarray(env.target, dtype=float).copy())
        grips.append(float(action.gripper))
        last["obs"] = res.obs
        return res

    env.step = step
    orig_reset = env.reset

    def reset(seed_, *a, **kw):
        obs = orig_reset(seed_, *a, **kw)
        last["obs"] = obs
        return obs

    env.reset = reset
    r = run_episode(task_id, seed, env=env, render=True)
    log(json.dumps({"expert": {k: r[k] for k in ("success", "score", "steps")}}))
    rows = []
    for k, obs in sorted(store.items()):
        if k + horizon > len(targets):
            break
        q = np.asarray(obs["proprio"]["joint_pos"], dtype=float)
        state = list(q) + [float(obs["proprio"]["gripper"])]
        views = decode_views(obs["images"])
        pred = policy._run(lambda: policy._predict(policy._batch(views, state, obs["instruction"])))
        n = min(horizon, pred.shape[0])
        exp_end = targets[k + n - 1]
        T_k = targets[k - 1] if k else q
        d_pred, d_exp = pred[n - 1, :6] - T_k, exp_end - T_k
        cos = float(d_pred @ d_exp / (np.linalg.norm(d_pred) * np.linalg.norm(d_exp) + 1e-9))
        row = {"task": task_id, "seed": seed, "step": k, "err_pred": round(float(np.abs(pred[n - 1, :6] - exp_end).max()), 3),
               "err_still": round(float(np.abs(T_k - exp_end).max()), 3), "cos": round(cos, 2),
               "grip_pred": round(float(pred[n - 1, 6]), 2), "grip_exp": round(grips[k + n - 1], 2),
               "move_pred": round(float(np.abs(d_pred).max()), 3), "move_exp": round(float(np.abs(d_exp).max()), 3)}
        log(json.dumps(row))
        rows.append(row)
    return rows
