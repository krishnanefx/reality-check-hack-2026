"""Closed-loop test of policy/scripted_policy.py in the simulator with an ORACLE scene estimator
(ground-truth poses from the engine), i.e. the planner-in-policy path with perfect perception.

    PYTHONPATH=pack/reality-check-practice/engine:.:rc_sdk RC_WEIGHTS_DIR=weights_out \
        ~/.venvs/rc-engine/bin/python -m datagen.test_scripted_policy --tasks bolt_to_tray --seeds 0-9

Needs weights_out/planner/ (scripts/export_planner_assets.py). Headless (the oracle ignores images).
`--noise MM` adds Gaussian position noise (and DEG yaw noise) to the oracle to see how much
perception error the planner tolerates.
"""
from __future__ import annotations

import argparse
import collections
import math
import time
from types import SimpleNamespace

import numpy as np


class Oracle:
    def __init__(self, env, noise_mm: float = 0.0, noise_deg: float = 0.0, seed: int = 0) -> None:
        self.env = env
        self.noise = noise_mm / 1000.0
        self.noise_yaw = math.radians(noise_deg)
        self.rng = np.random.default_rng(seed)

    def _jitter(self, pos, R):
        pos = np.array(pos, float)
        if self.noise:
            pos[:2] += self.rng.normal(0, self.noise, 2)
        if self.noise_yaw:
            a = self.rng.normal(0, self.noise_yaw)
            c, s = math.cos(a), math.sin(a)
            R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ R
        return pos, R

    def estimate(self, images, proprio, obs):
        env = self.env
        fp = env.fixture_pose
        fx, fy = fp.x, fp.y
        fyaw = fp.yaw
        if self.noise:
            fx, fy = fx + self.rng.normal(0, self.noise), fy + self.rng.normal(0, self.noise)
        if self.noise_yaw:
            fyaw += self.rng.normal(0, self.noise_yaw)
        parts = []
        for name in [tp.name for tp in env.task.parts] + list(env.active_clutter):
            pos, R = self._jitter(*env.part_pose(name))
            parts.append(SimpleNamespace(name=name, part_id=env._parts[name].part.part_id, position=pos, rotation=R))
        return SimpleNamespace(fixture=(fx, fy, fyaw), parts=parts)

    def refine_part(self, images, proprio, part_id, prior_position, prior_rotation=None, max_dist=0.04):
        env = self.env
        names = [n for n in [tp.name for tp in env.task.parts] + list(env.active_clutter)
                 if env._parts[n].part.part_id == part_id]
        best = min(names, key=lambda n: np.linalg.norm(env.part_pose(n)[0][:2] - np.asarray(prior_position)[:2]),
                   default=None)
        if best is None or np.linalg.norm(env.part_pose(best)[0][:2] - np.asarray(prior_position)[:2]) > max_dist:
            return None
        return self._jitter(*env.part_pose(best))

    def estimate_part(self, images, proprio, part_id, prior):
        env = self.env
        names = [n for n in [tp.name for tp in env.task.parts] + list(env.active_clutter)
                 if env._parts[n].part.part_id == part_id]
        if not names:
            return None
        name = min(names, key=lambda n: np.linalg.norm(env.part_pose(n)[0][:2] - np.asarray(prior)[:2]))
        return self._jitter(*env.part_pose(name))


def _survey_part(name, part_id, xy, views=("left", "right"), confidence=0.9):
    kind, size = part_id.split("_m")
    return SimpleNamespace(name=name, part_id=part_id, kind=kind, size=int(size[:2]), position=np.array((*xy, 0.02)),
                           rotation=np.eye(3), confidence=confidence, views=views)


def _survey_policy(initial, wrist):
    from datagen.expert import JointDelta
    from policy.scripted_policy import RCScriptedPolicy

    seen = []

    def observe_wrist(image, _joint_pos):
        seen.append(int(image[0, 0]))
        return [], wrist[len(seen) - 1], None

    p = RCScriptedPolicy()
    p.world = SimpleNamespace(target=np.zeros(6), reset_episode=lambda *a, **kw: None, update=lambda _: None,
                              set_fixture=lambda *a: None, set_parts=lambda _: None, apply=lambda _: None,
                              seats={"tray": SimpleNamespace(xy=(0.6, 0.1))}, task=SimpleNamespace())
    p.estimator = SimpleNamespace(estimate=lambda *a: SimpleNamespace(parts=initial, fixture=(0.6, 0, 0)),
                                  observe_wrist=observe_wrist, _part_from_cluster=lambda parts, _: parts[0])
    p.safety = SimpleNamespace(safe_step=lambda _q, values: values)
    wait = JointDelta((0.0,) * 6, 1.0)
    picked = []

    def pick(*, sync):
        picked.append([(g.part, g.seat) for g in p.goals])
        return wait

    move = JointDelta((0.01, 0.0, 0.0, 0.0, 0.0, 0.0), 1.0)
    p.expert = SimpleNamespace(reset=lambda: None, _transit=lambda *_: iter([move]),
                               _hold=lambda _: iter([wait]), act=pick)
    p.chunk, p._episode = 16, None
    obs = {"episode_id": "four", "step": 0, "proprio": {"joint_pos": [0.0] * 6},
           "instruction": "Seat the short bolt and the large nut in their matching hole and pocket. "
                          "Put the longer bolt and the washer in the tray."}
    return p, obs, seen, picked


def test_wrist_survey_replans_before_the_first_pick():
    part = _survey_part
    initial = [part("short", "bolt_m16x50", (0.65, -0.43)), part("nut", "nut_m30", (0.72, 0.26)),
               part("washer", "washer_m33", (0.87, 0.04))]
    wrist = [[part("", "bolt_m16x50", (0.651, -0.43), ("wrist",)),
              part("", "bolt_m24x70", (0.86, -0.47), ("wrist",))],
             [part("", "nut_m36", (0.72, 0.26), ("wrist",), confidence=0.95)]]
    p, obs, seen, picked = _survey_policy(initial, wrist)
    for i in range(3):
        p.act({**obs, "step": i * 2, "images": {"wrist": [[i]]}})
    assert seen == [1, 2]
    assert picked[0] == [("short", "bore_m16"), ("nut", "hex_m36"),
                         ("wrist3_bolt_m24x70", "tray"), ("washer", "tray")]
    assert not p._needs_survey("Insert the M24 bolt and seat the M36 nut.", initial)


def test_wrist_survey_does_not_drop_confirmed_short_bolt_goal():
    part = _survey_part
    initial = [part("short", "bolt_m16x50", (0.65, -0.43)), part("long", "bolt_m24x70", (0.86, -0.47)),
               part("nut", "nut_m30", (0.72, 0.26)), part("washer", "washer_m33", (0.87, 0.04))]
    wrist = [[part("", "bolt_m24x70", (0.651, -0.43), ("wrist",), confidence=0.46)], []]
    p, obs, seen, picked = _survey_policy(initial, wrist)
    obs["instruction"] = obs["instruction"].replace("large nut", "M36 nut")
    for i in range(3):
        p.act({**obs, "step": i * 2, "images": {"wrist": [[i]]}})
    assert seen == [1, 2]
    assert picked[0] == [("short", "bore_m16"), ("nut", "hex_m30"), ("long", "tray"), ("washer", "tray")]


def test_wrist_survey_replaces_a_clutter_fallback_with_the_requested_nut():
    part = _survey_part
    initial = [part("short", "bolt_m16x50", (0.65, -0.43)), part("long", "bolt_m24x70", (0.86, -0.47)),
               part("clutter", "nut_m12", (0.72, 0.26)), part("washer", "washer_m33", (0.87, 0.04))]
    wrist = [[part("", "nut_m36", (0.79, 0.4), ("wrist",))], []]
    p, obs, seen, picked = _survey_policy(initial, wrist)
    obs["instruction"] = obs["instruction"].replace("large nut", "M36 nut")
    p.act({**obs, "images": {"wrist": [[0]]}})
    assert any(g.part == "clutter" for g in p.goals)
    for i in (1, 2):
        p.act({**obs, "step": i * 2, "images": {"wrist": [[i]]}})
    assert seen == [1, 2]
    assert picked[0] == [("short", "bore_m16"), ("wrist4_nut_m36", "hex_m36"),
                         ("long", "tray"), ("washer", "tray")]


def test_wrist_survey_corrects_a_nut_when_pose_estimates_differ():
    part = _survey_part
    initial = [part("short", "bolt_m16x50", (0.65, -0.43)), part("long", "bolt_m24x70", (0.86, -0.47)),
               part("nut", "nut_m30", (0.75, 0.4)), part("washer", "washer_m33", (0.87, 0.04))]
    wrist = [[part("", "nut_m36", (0.79, 0.4), ("wrist",), confidence=0.95)], []]
    p, obs, seen, picked = _survey_policy(initial, wrist)
    obs["instruction"] = obs["instruction"].replace("large nut", "M36 nut")
    for i in range(3):
        p.act({**obs, "step": i * 2, "images": {"wrist": [[i]]}})
    assert seen == [1, 2]
    assert picked[0] == [("short", "bore_m16"), ("nut", "hex_m36"), ("long", "tray"), ("washer", "tray")]


def test_wrist_survey_keeps_both_nuts_named_by_relative_size():
    part = _survey_part
    initial = [part("nut", "nut_m30", (0.75, 0.4)), part("bolt", "bolt_m24x70", (0.86, -0.47)),
               part("washer", "washer_m33", (0.87, 0.04))]
    wrist = [[part("", "nut_m36", (0.79, 0.4), ("wrist",), confidence=0.95)], []]
    p, obs, seen, picked = _survey_policy(initial, wrist)
    obs["instruction"] = "Seat the smaller nut and the larger nut in their matching pockets. Put the bolt and washer in the tray."
    for i in range(3):
        p.act({**obs, "step": i * 2, "images": {"wrist": [[i]]}})
    assert seen == [1, 2]
    assert picked[0] == [("nut", "hex_m30"), ("wrist3_nut_m36", "hex_m36"),
                         ("bolt", "tray"), ("washer", "tray")]


def test_complete_relative_size_plan_does_not_survey():
    part = _survey_part
    initial = [part("short", "bolt_m16x50", (0.65, -0.43)), part("long", "bolt_m24x70", (0.86, -0.47)),
               part("nut", "nut_m30", (0.72, 0.26)), part("washer", "washer_m33", (0.87, 0.04))]
    p, obs, seen, picked = _survey_policy(initial, [])
    p.act({**obs, "images": {"wrist": [[0]]}})
    assert p._survey is None
    assert seen == []
    assert picked[0] == [("short", "bore_m16"), ("nut", "hex_m30"), ("long", "tray"), ("washer", "tray")]


def test_wrist_survey_adds_a_distinct_nearby_bolt():
    part = _survey_part
    initial = [part("short", "bolt_m16x50", (0.65, -0.43)), part("nut", "nut_m36", (0.72, 0.26)),
               part("washer", "washer_m33", (0.87, 0.04))]
    wrist = [[part("", "bolt_m24x70", (0.665, -0.43), ("wrist",))], []]
    p, obs, seen, picked = _survey_policy(initial, wrist)
    for i in range(3):
        p.act({**obs, "step": i * 2, "images": {"wrist": [[i]]}})
    assert seen == [1, 2]
    assert picked[0] == [("short", "bore_m16"), ("nut", "hex_m36"),
                         ("wrist3_bolt_m24x70", "tray"), ("washer", "tray")]


def test_real_mode_actions_match_the_non_survey_path():
    import json

    initial = [_survey_part("short", "bolt_m16x50", (0.65, -0.43))]
    real, obs, seen, picked = _survey_policy(initial, [])
    baseline, _, _, baseline_picked = _survey_policy(initial, [])
    del baseline.estimator.observe_wrist
    estimate = real.estimator.estimate

    def estimate_real(*args):
        real.estimator.real_mode = True
        return estimate(*args)

    real.estimator.estimate = estimate_real
    for step in (0, 16):
        obs = {**obs, "step": step, "images": {"wrist": [[step]]}}
        assert json.dumps(real.act(obs)).encode() == json.dumps(baseline.act(obs)).encode()
    assert seen == []
    assert picked == baseline_picked


def test_retry_surveys_for_a_bolt_the_home_view_still_misses():
    part = _survey_part
    initial = [part("short", "bolt_m16x50", (0.65, -0.43)), part("nut", "nut_m36", (0.72, 0.26)),
               part("washer", "washer_m33", (0.87, 0.04))]
    missing = part("", "bolt_m24x70", (0.86, -0.47), ("wrist",))
    p, obs, seen, picked = _survey_policy(initial, [[missing], [], [missing], []])
    p._satisfied = lambda goal: False
    for i in range(3):
        p.act({**obs, "step": i * 16, "images": {"wrist": [[i]]}})
    first_plan = picked[0]
    pick = p.expert.act
    p.expert.failed, p.expert.reason = True, "grasp missed"
    p.expert.act = lambda **kw: None
    p.expert.start_recovery = lambda: None
    p.act({**obs, "step": 48, "images": {"wrist": [[3]]}})
    p.expert.act = pick
    for i in (4, 5):
        p.act({**obs, "step": i * 16, "images": {"wrist": [[i]]}})
    assert seen == [1, 2, 4, 5]
    assert picked[-1] == first_plan
    assert len(first_plan) == 4


PROFILE = {"profile": "public"}


def test_duplicate_bolt_class_in_ordered_holes():
    from policy.scripted_policy import RCScriptedPolicy

    parts = [
        SimpleNamespace(name=name, part_id=pid, class_probs=probs,
                        position=np.zeros(3), rotation=np.eye(3))
        for name, pid, probs in (
            ("long", "bolt_m30x100", {}),
            ("short", "bolt_m16x50", {"bolt_m16x50": 0.90, "bolt_m24x70": 0.06}),
            ("middle", "bolt_m16x50", {"bolt_m16x50": 0.55, "bolt_m24x70": 0.38}),
        )
    ]
    policy = RCScriptedPolicy()
    policy.estimator = SimpleNamespace(estimate=lambda *args: SimpleNamespace(parts=parts, fixture=(0, 0, 0)))
    policy.world = SimpleNamespace(
        set_fixture=lambda *args: None,
        set_parts=lambda values: setattr(policy.world, "parts", dict((p[0], p[1]) for p in values)),
        seats={"tray": SimpleNamespace(xy=(0, 0))},
        task=SimpleNamespace(),
    )
    for instruction in (
        "Populate the bolt holes from largest to smallest: each bolt goes in the bore made for it.",
        "Start with the longest bolt, follow with the middle one, and finish with the shortest; use their matching holes.",
    ):
        policy._plan_scene({"instruction": instruction, "proprio": {}, "episode_id": "test", "step": 0})
        assert [(g.part, g.seat) for g in policy.goals] == [
            ("long", "bore_m30"), ("middle", "bore_m24"), ("short", "bore_m16"),
        ]
        assert policy.world.parts["middle"] == "bolt_m24x70"
        assert parts[2].part_id == "bolt_m16x50"

    policy._plan_scene({"instruction": "Put all three bolts in the tray.", "proprio": {},
                        "episode_id": "test", "step": 0})
    assert policy.world.parts["middle"] == "bolt_m16x50"


def test_bolt_first_only_for_independent_public_fixture_goals():
    from policy.planner.instructions import Goal
    from policy.scripted_policy import _public_fixture_bolt_first

    bolt = Goal("bolt", "bore_m16")
    nut = Goal("nut", "hex_m30")
    public = "bolt_and_nut_to_fixture"
    assert _public_fixture_bolt_first(public, [nut, bolt]) == [bolt, nut]
    assert _public_fixture_bolt_first(public, [bolt, nut]) == [bolt, nut]
    for hidden in ("1", "2", "3", "4", "unknown", None):
        assert _public_fixture_bolt_first(hidden, [nut, bolt]) == [nut, bolt]
    dependent = Goal("nut", "hex_m30", on="bolt")
    assert _public_fixture_bolt_first(public, [dependent, bolt]) == [dependent, bolt]


def run_episode(env, policy, task_id: str, seed: int, max_steps: int = 1200) -> dict:
    from datagen.expert import JointDelta
    raw = env.reset(seed, dict(PROFILE))
    step, success, score = 0, False, 0.0
    t_policy = 0.0
    while step < max_steps:
        obs = {"episode_id": f"{task_id}-{seed}", "step": step, "task_id": task_id,
               "instruction": env.episode.instruction, "images": {},
               "proprio": {"joint_pos": list(raw.joint_pos), "joint_vel": list(raw.joint_vel),
                           "gripper": float(raw.gripper)}}
        t0 = time.perf_counter()
        out = policy.act(obs)
        t_policy += time.perf_counter() - t0
        acts = out["actions"] if out["type"] == "action_chunk" else [out]
        done = False
        for a in acts:
            res = env.step(JointDelta(tuple(a["values"]), a["gripper"]))
            raw = res.obs
            step += 1
            if res.done or step >= max_steps:
                success, score, done = bool(res.success), float(res.score), True
                stop = (getattr(res, "limits", None) or {}).get("protective_stop")
                if stop:
                    policy.expert.reason = f"PROTECTIVE STOP {stop['limit']}={stop['value']}"
                break
        if done:
            break
    return {"seed": seed, "success": success, "score": score, "steps": step, "policy_s": round(t_policy, 2),
            "reason": policy.expert.reason}


def main() -> None:
    from rc_engine.tasks.tabletop import TabletopEnv
    from datagen.eval_expert import parse_seeds
    from policy.scripted_policy import RCScriptedPolicy

    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="bolt_to_tray,bolt_and_nut_to_fixture")
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--noise", type=float, default=0.0, help="oracle position noise, mm (std)")
    ap.add_argument("--noise-deg", type=float, default=0.0, help="oracle yaw noise, degrees (std)")
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--profile", default="public", choices=["public", "wide"])
    args = ap.parse_args()
    if args.profile == "wide":
        from rc_engine.tasks import variation
        variation.load_eval_profile("datagen")  # before any env is built
        PROFILE.clear()
        PROFILE["profile"] = "eval"
    catalog = {}
    try:
        from datagen.tasks import task_catalog
        catalog = task_catalog()
    except Exception:
        pass
    for task_id in args.tasks.split(","):
        env = TabletopEnv(catalog.get(task_id, task_id))
        env.render = False
        pol = RCScriptedPolicy()
        pol.estimator = Oracle(env, args.noise, args.noise_deg)
        pol.load()
        res = [run_episode(env, pol, task_id, s) for s in parse_seeds(args.seeds)]
        ok = [r for r in res if r["success"]]
        print(f"{task_id}: {len(ok)}/{len(res)} success, mean score {np.mean([r['score'] for r in res]):.1f}, "
              f"mean steps {np.mean([r['steps'] for r in ok]) if ok else 0:.0f}, "
              f"policy time/ep {np.mean([r['policy_s'] for r in res]):.2f}s", flush=True)
        for reason, n in collections.Counter(r["reason"] for r in res if not r["success"]).most_common():
            print(f"    {n} x {reason or 'no success'}")
        if args.verbose:
            for r in res:
                print("   ", r)
        env.close()


if __name__ == "__main__":
    main()
