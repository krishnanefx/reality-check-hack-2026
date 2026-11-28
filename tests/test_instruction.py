"""Tests for policy/instruction.py. Run: python -m pytest tests/test_instruction.py   (or python tests/test_instruction.py)

Accuracy floors on the phrasing sets in tests/ and the public/our task pools (dataset-based checks are skipped when
the dataset is not on this machine)."""
from __future__ import annotations

import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

import eval_instruction as E  # noqa: E402
from policy import instruction as ins  # noqa: E402
from policy.scene import Goal  # noqa: E402


def _parse(text, codes, **kw):
    item = {"parts": [E.CODES[c] for c in codes.split()], "near": kw.get("near")}
    parts, seats = E.synth_scene(item, random.Random(0))
    return ins.parse(text, parts, seats)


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


# ---- regressions from the independent review (each was wrong at confidence >= 0.8 before)
def _g(plan):
    return [(g.part, g.seat, g.on, g.pose) for g in plan.goals]


def test_order_words():
    t = "Seat the nut in its hex pocket after you insert the smaller bolt into its hole."
    assert [g[0] for g in _g(_parse(t, "b16 b24 n30"))] == ["bolt_m16x50", "nut_m30"]
    t = "Before seating the nut in its pocket, insert the smaller bolt in its hole."
    assert [g[0] for g in _g(_parse(t, "b16 b24 n30"))] == ["bolt_m16x50", "nut_m30"]
    t = "Put the nut in its pocket, and after that insert the smaller bolt in its hole."
    assert [g[0] for g in _g(_parse(t, "b16 b24 n30"))] == ["nut_m30", "bolt_m16x50"]
    t = "Finally, seat the nut in its pocket; start with the smaller bolt in its hole."
    assert [g[0] for g in _g(_parse(t, "b16 b24 n30"))] == ["bolt_m16x50", "nut_m30"]


def test_list_of_m_sizes():
    got = set(_g(_parse("Insert the M16, M24 and M30 bolts into their matching holes.", "b16 b24 b30")))
    assert got == {("bolt_m16x50", "bore_m16", "", ""), ("bolt_m24x70", "bore_m24", "", ""),
                   ("bolt_m30x100", "bore_m30", "", "")}


def test_pose_does_not_leak():
    got = set(_g(_parse("Put the smaller bolt in the tray and stand the larger bolt upright in the tray.", "b16 b24")))
    assert got == {("bolt_m16x50", "tray", "", ""), ("bolt_m24x70", "tray", "", "standing")}


def test_position_margin_caps_confidence():
    parts = [ins.P("bolt_m16x50", "bolt_m16x50", (0.80, 0.0), "bolt", 16, True),
             ins.P("bolt_m24x70", "bolt_m24x70", (0.81, 0.0), "bolt", 24, True)]
    seats = E.seats_for(E.NOMINAL)
    plan = ins.parse("Put the bolt nearer the tray in the tray.", parts, seats)
    assert plan.confidence <= 0.5


def test_negation_is_not_a_goal():
    for text in ("Insert only the smaller bolt into its hole; do not touch the larger bolt.",
                 "Put the smaller bolt in its hole and leave the larger bolt alone.",
                 "Insert the smaller bolt into its hole without moving the larger one."):
        assert set(_g(_parse(text, "b16 b24"))) == {("bolt_m16x50", "bore_m16", "", "")}, text
    assert set(_g(_parse("Put the bolt in the tray, but leave the washer where it is.", "b30 w33"))) == {
        ("bolt_m30x100", "tray", "", "")}
    # "leave X in the tray" is a goal, not a negation
    assert set(_g(_parse("Leave the bolt in the tray.", "b30"))) == {("bolt_m30x100", "tray", "", "")}


def test_no_empty_seat_goals_and_no_crash():
    for text in (None, 123, "", "Dance."):
        plan = ins.parse(text, [], {})
        assert plan.goals == [] and plan.confidence == 0.0
    plan = _parse("Put the washer on it.", "b30 w33")
    assert all(g.seat or g.on for g in plan.goals)


def test_middle_of_two_is_flagged():
    assert _parse("Put the middle bolt in the tray.", "b16 b24").confidence <= 0.5


def test_combiner_part_set_disagreement():
    text = _parse("Put the bolt in the tray, but leave the washer where it is.", "b30 w33")
    washer = Goal("washer_m33", "tray", "", "")
    img = [Goal("bolt_m30x100", "tray", "", "")]
    text.goals.append(washer)  # pretend the text wrongly added the washer
    out = ins.combine(text, img, 0.95, [p for p in _scene("b30 w33")], None, {"washer_m33": 0.0, "bolt_m30x100": 0.3})
    assert [g.part for g in out.goals] == ["bolt_m30x100"]
    # image-only part is added; a text-only part the goal scene does not show at all is kept
    out = ins.combine(_parse("Put the bolt in the tray.", "b30 w33"), [Goal("washer_m33", "tray", "", "")], 0.95,
                      _scene("b30 w33"), None, {})
    assert {g.part for g in out.goals} == {"bolt_m30x100", "washer_m33"}


def _scene(codes):
    return E.synth_scene({"parts": [E.CODES[c] for c in codes.split()], "near": None}, random.Random(0))[0]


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
