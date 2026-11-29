"""Exact H1 team benchmark, copied from origin/isaac-flux-pipeline:expert/planner/variants.py.

All M30; unlike sim_bolt_through_washer, this does not alternate bolt sizes.
No simulator is started by importing this module.
"""
from functools import lru_cache
from rc_engine.tasks import tabletop as tt

NEAR_T = {"xy": [0.70, -0.15], "jitter": [0.03, 0.015]}
FAR_T = {"xy": [0.70, -0.34], "jitter": [0.03, 0.015]}
NUT_CLUTTER = [{"part": "nut_m12"}, {"part": "nut_m16"}, {"part": "nut_m20"}]


def _spawn(region, pose=None):
    out = dict(region, yaw_deg=0, yaw_jitter_deg=30.0)
    if pose:
        out["pose"] = pose
    return out


def specification():
    return {
        "task_id": "var_bolt_through_washer", "kind": "tabletop", "visibility": "hidden", "wire_id": "3",
        "instructions": ["Place the washer over the hole that fits the bolt, then insert the bolt through the washer.",
                         "Put the washer on the bolt's hole and the bolt through it.",
                         "Lay the washer over the matching hole, then seat the bolt through it.",
                         "Insert the bolt through the washer into the hole that matches its size."],
        "clutter": NUT_CLUTTER, "ordered": True,
        "parts": [{"id": "bolt", "part": "bolt_m30x100", "spawn": _spawn(NEAR_T, pose={"lying": 7, "leaning": 3})},
                  {"id": "washer", "part": "washer_m33", "spawn": _spawn(FAR_T)}],
        "goals": [{"part": "washer", "seat": "bore_m30"}, {"part": "bolt", "seat": "bore_m30", "on": "washer"}]}


@lru_cache(maxsize=None)
def task(task_id="var_bolt_through_washer"):
    if task_id != "var_bolt_through_washer":
        raise ValueError(task_id)
    return tt.TableTask.from_json(specification(), default_visibility="hidden")
