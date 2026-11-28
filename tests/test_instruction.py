"""Tests for policy/instruction.py. Run: python -m pytest tests/test_instruction.py   (or python tests/test_instruction.py)

Accuracy floors on the phrasing sets in tests/ and the public/our task pools (dataset-based checks are skipped when
the dataset is not on this machine)."""
from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

import eval_instruction as E  # noqa: E402
from policy import instruction as ins  # noqa: E402


def _parse(text, codes, *, partial_scene=False, **kw):
    item = {"parts": [E.CODES[c] for c in codes.split()], "near": kw.get("near")}
    parts, seats = E.synth_scene(item, random.Random(0))
    return ins.parse(text, parts, seats, partial_scene=partial_scene,
                     expected_parts=parts if kw.get("inventory_known") else None)


def test_public_bolt_and_nut():
    plan = _parse("Insert the smaller bolt into the hole that matches its size, then seat the nut in the hex pocket "
                  "that matches its size.", "b16 b24 n30")
    assert E.key(plan.goals) == {("bolt_m16x50", "bore_m16", "", ""), ("nut_m30", "hex_m30", "", "")}
    assert plan.confidence > 0.9 and plan.ordered


def test_stack_and_order():
    plan = _parse("Put the washer over the largest hole, then insert the bolt through it.", "b30 w33")
    assert [(g.part, g.seat, g.on) for g in plan.goals] == [("washer_m33", "bore_m30", ""),
                                                            ("bolt_m30x100", "bore_m30", "washer_m33")]


def test_standing_and_washer_on_bolt():
    assert E.key(_parse("Place the bolt upright in the tray.", "b24").goals) == {("bolt_m24x70", "tray", "", "standing")}
    assert E.key(_parse("Slide the washer over the bolt.", "b30 w33").goals) == {("washer_m33", "", "bolt_m30x100", "")}


def test_unparseable_gives_low_confidence():
    assert _parse("Do something sensible with the parts.", "b16 n30").confidence < 0.5


def test_decoys_exclude_goal_parts():
    plan = _parse("Insert the smaller bolt into its matching hole.", "b16 b24")
    ids = [d.part for d in plan.decoys]
    assert "bolt_m24x70" in ids and "bolt_m16x50" not in ids


def test_comparison_waits_for_the_explicit_number_of_candidates():
    text = "Pick the smallest of the three bolts and put it in the tray."
    incomplete = _parse(text, "b16 b24", partial_scene=True)
    assert incomplete.missing_parts and not incomplete.goals
    complete = _parse(text, "b16 b24 b30", partial_scene=True)
    assert not complete.missing_parts
    assert [g.part for g in complete.goals] == ["bolt_m16x50"]


def test_position_cue_does_not_require_two_explicitly_sized_parts():
    text = "Insert the M24 bolt on the left into its matching hole."
    plan = _parse(text, "b16 b24 n30", partial_scene=True, inventory_known=True)
    assert not plan.missing_parts
    assert [(g.part, g.seat) for g in plan.goals] == [("bolt_m24x70", "bore_m24")]


def test_position_cue_waits_for_the_missed_same_size_bolt():
    text = "Insert the M24 bolt on the left into its matching hole."
    left = {"id": "left", "cls": "bolt_m24x70", "pos": [.55, .15, .02]}
    right = {"id": "right", "cls": "bolt_m24x70", "pos": [.55, -.15, .02]}
    for goal_parts in (None, [left, right]):
        incomplete = ins.understand(text, [right], {}, goal_parts=goal_parts, partial_scene=True)
        assert incomplete.missing_parts and not incomplete.goals
    complete = ins.understand(text, [right, left], {}, goal_parts=[left, right], partial_scene=True)
    assert not complete.missing_parts
    assert [(g.part, g.seat) for g in complete.goals] == [("left", "bore_m24")]


def test_sized_position_cue_uses_live_inventory_when_goal_detection_misses_bolt():
    text = "Insert the M24 bolt on the left into its matching hole."
    live = [{"id": "left", "cls": "bolt_m24x70", "pos": [.55, .15, .02]}]
    plan = ins.understand(text, live, {}, goal_parts=[], partial_scene=True)
    assert not plan.missing_parts
    assert [(g.part, g.seat) for g in plan.goals] == [("left", "bore_m24")]


def test_sized_position_cue_does_not_count_assigned_bolt_in_remaining_inventory():
    left = {"id": "left", "cls": "bolt_m24x70", "pos": [.55, .15, .02]}
    right = {"id": "right", "cls": "bolt_m24x70", "pos": [.55, -.15, .02]}
    for reference in ("M24 remaining bolt on the right", "remaining M24 bolt on the left"):
        text = f"Put the left M24 bolt in the tray, then insert the {reference} into its matching hole."
        plan = ins.understand(text, [left, right], {}, goal_parts=[left, right], partial_scene=True)
        assert plan.ordered and not plan.missing_parts
        assert [(g.part, g.seat) for g in plan.goals] == [("left", "tray"), ("right", "bore_m24")]

    text = "Put the M24 bolt in the tray, then insert the remaining M24 bolt on the right into its matching hole."
    plan = ins.understand(text, [left], {}, goal_parts=[left, right], partial_scene=True)
    assert plan.ordered and plan.missing_parts
    assert [(g.part, g.seat) for g in plan.goals] == [("left", "tray")]


def test_goal_image_does_not_reference_a_bolt_missing_from_start():
    start = [{"id": "start-washer", "cls": "washer_m33", "pos": [.7, -.08, .003]}]
    goal = [{"id": "goal-washer", "cls": "washer_m33", "pos": [.7, -.18, .018]},
            {"id": "goal-bolt", "cls": "bolt_m30x100", "pos": [.7, -.18, .06],
             "R": np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])}]
    goals, _, _ = ins.infer_from_goal_scene(start, goal, {})
    assert goals == []


def _floor(name, floor):
    ok, tot, _ = E.eval_paraphrases(REPO / "tests" / name, label=name)
    assert ok / tot >= floor, f"{name}: {ok}/{tot}"


def test_paraphrase_dev():
    _floor("paraphrases_dev.txt", 0.98)


def test_paraphrase_heldout():
    _floor("paraphrases_heldout.txt", 0.97)


def test_paraphrase_blind2():
    _floor("paraphrases_blind2.txt", 0.97)


def test_paraphrase_blind3():
    _floor("paraphrases_blind3.txt", 0.95)


def test_public_pools_on_dataset():
    if not (E.DATA / "pilot").exists():
        return
    ok, tot, _ = E.eval_pools("pilot", per_task=3)
    if tot:
        assert ok == tot


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
