"""Task understanding: the instruction (and the goal views) -> the controller's goal list.

Two independent readers and a combiner:

* `parse(instruction, parts, seats)`: a rule-based reader of the plain-language instruction. It finds noun
  phrases that name parts (kind, size, "nearer the tray", "each", "both"), noun phrases that name seats (the
  tray, "the hole that matches its size", "the largest hole") and the glue between them (stacking words,
  ordering words, "standing"), and returns a `TaskPlan`.
* `infer_from_goal_scene(start_parts, goal_parts, seats)`: language-free. Compares where each part is in the
  finished scene with where it starts and reads off which part ends in which seat, on which part, in what pose.
* `combine(...)` / `understand(...)`: agree -> high confidence; otherwise per-goal rules (see `combine`).

Pure python + numpy, no simulator imports, offline. Parts are anything with `id`, `cls` (kit class such as
"bolt_m24x70") and an `xy` (or `pos`); dicts work too. Seats are `policy.scene.Seat`s, tuples or dicts with `xy`.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np

from .scene import Goal

# --------------------------------------------------------------------------------------------- the kit
# class -> (shape, M size, is a kit part (has a seat); clutter classes are M12-M20 nuts and washers)
_KIT = {
    "bolt_m16x50": ("bolt", 16), "bolt_m24x70": ("bolt", 24), "bolt_m30x100": ("bolt", 30),
    "nut_m24": ("nut", 24), "nut_m30": ("nut", 30), "nut_m36": ("nut", 36), "washer_m33": ("washer", 33),
}
_BORES = {16: "bore_m16", 24: "bore_m24", 30: "bore_m30"}
_HEXES = {24: "hex_m24", 30: "hex_m30", 36: "hex_m36"}
_BORE_MM = {20: "bore_m16", 28: "bore_m24", 35: "bore_m30"}
_HEX_MM = {41: "hex_m24", 51: "hex_m30", 60: "hex_m36"}


@dataclass
class P:
    """A detected part, normalised."""

    id: str
    cls: str
    xy: tuple[float, float]
    shape: str = ""
    size: int = 0
    kit: bool = False
    pos: np.ndarray | None = None
    R: np.ndarray | None = None


def _norm_part(p) -> P:
    get = (lambda k, d=None: p.get(k, d)) if isinstance(p, dict) else (lambda k, d=None: getattr(p, k, d))
    pid = get("id") or get("name") or get("part_id")
    cls = get("cls") or get("kit_class") or get("class") or get("part_id") or ""
    if not cls and get("spec") is not None:
        cls = get("spec").part_id
    pos = get("pos")
    xy = get("xy")
    if xy is None and pos is not None:
        xy = (float(pos[0]), float(pos[1]))
    R = get("R")
    shape, size = _KIT.get(cls, ("", 0))
    kit = cls in _KIT
    if not shape:
        m = re.match(r"(bolt|nut|washer)_m(\d+)", cls)
        if m:
            shape, size = m.group(1), int(m.group(2))
    return P(str(pid), cls, (float(xy[0]), float(xy[1])) if xy is not None else (0.0, 0.0), shape, size, kit,
             None if pos is None else np.asarray(pos, float), None if R is None else np.asarray(R, float))


def matching_seat(shape: str, size: int) -> str:
    if shape == "bolt":
        return _BORES.get(size, "")
    if shape == "nut":
        return _HEXES.get(size, "")
    if shape == "washer":
        return "bore_m30"  # the M33 washer lies over the biggest hole
    return ""


# --------------------------------------------------------------------------------------------- results
@dataclass
class Decoy:
    part: str
    not_in: tuple[str, ...]


@dataclass
class TaskPlan:
    goals: list[Goal]
    decoys: list[Decoy] = field(default_factory=list)
    ordered: bool = False
    confidence: float = 0.0
    source: str = "text"  # text | image | both | text+image
    notes: list[str] = field(default_factory=list)
    ambiguous: list[tuple[str, list[str]]] = field(default_factory=list)  # (what, candidate part ids)

    def key(self) -> frozenset:
        return frozenset((g.part, g.seat, g.on, g.pose) for g in self.goals)

    def as_dict(self) -> dict:
        return {"goals": [vars(g) for g in self.goals], "ordered": self.ordered, "confidence": self.confidence,
                "source": self.source, "notes": self.notes,
                "decoys": [{"part": d.part, "not_in": list(d.not_in)} for d in self.decoys]}


# --------------------------------------------------------------------------------------------- vocabulary
_KIND = {"bolt": "bolt", "bolts": "bolt", "screw": "bolt", "screws": "bolt", "nut": "nut", "nuts": "nut",
         "washer": "washer", "washers": "washer", "part": "any", "parts": "any", "piece": "any", "pieces": "any",
         "item": "any", "items": "any", "object": "any", "objects": "any", "component": "any",
         "components": "any", "thing": "any", "things": "any", "everything": "any", "fasteners": "any",
         "fastener": "any", "hardware": "any"}
_PLURAL = {"bolts", "screws", "nuts", "washers", "parts", "pieces", "items", "objects", "components", "things",
           "everything", "fasteners", "hardware"}
_DEST = {"tray": "tray", "trays": "tray", "bin": "tray", "container": "tray", "dish": "tray", "basin": "tray",
         "hole": "bore", "holes": "bore", "bore": "bore", "bores": "bore", "opening": "bore", "openings": "bore",
         "pocket": "hex", "pockets": "hex", "recess": "hex", "recesses": "hex", "cavity": "hex", "hex": "hex",
         "socket": "hex", "sockets": "hex"}
_GENERIC_DEST = {"places", "place", "spots", "spot", "positions", "position", "seats", "seat", "locations",
                 "slots", "slot", "homes", "spaces", "space", "sockets"}
_DEST_QUAL = {"matching", "match", "matches", "matched", "right", "correct", "proper", "corresponding", "respective",
              "own", "appropriate", "designated", "intended", "fitting", "its", "their", "his", "her"}
_MIN = {"smaller", "smallest", "small", "little", "lesser", "shorter", "shortest", "short", "tiny", "least", "thinner"}
_MAX = {"larger", "largest", "bigger", "biggest", "big", "large", "longer", "longest", "long", "greater",
        "greatest", "taller", "tallest", "huge"}
_MID = {"medium", "middle", "mid", "intermediate", "median", "midsize", "mid-sized", "medium-sized", "middling"}
_NEAR_MIN = {"nearer", "closer", "nearest", "closest", "near", "close"}
_NEAR_MAX = {"farther", "further", "farthest", "furthest", "far", "distant"}
_LEFT = {"left", "leftmost"}
_RIGHT = {"right", "rightmost"}
_REF_TRAY = {"tray", "fixture", "block", "bin"}
_REF_ROBOT = {"robot", "arm", "base", "gripper", "me", "us"}
_POSE = {"upright", "standing", "vertical", "vertically", "upend", "upended", "erect", "stand", "stands", "stood"}
_PREPS = {"into", "in", "inside", "within", "to", "onto", "on", "over", "above", "atop", "through", "around",
          "upon", "across", "toward", "towards", "unto", "at", "under", "onto", "down", "via", "across"}
_STACK_PREP = {"onto", "on", "over", "around", "through", "upon", "atop", "above", "into", "in", "inside", "to", "down",
               "along"}
_ORDER_WORDS = {"then", "first", "next", "afterwards", "afterward", "finally", "lastly", "followed", "before",
                "after", "second", "third", "begin", "start", "starting", "last", "once", "later", "subsequently",
                "initially", "finish", "finishing", "secondly", "thirdly", "firstly"}
_NEG_TRIG = {"not", "never", "without", "avoid", "avoiding", "ignore", "ignoring", "except", "excluding", "exclude",
             "skip", "skipping", "untouched"}
_LEAVE_NEG = {"alone", "untouched", "unmoved", "unchanged", "undisturbed", "be", "out"}
_FLUSH = {"then", "afterwards", "afterward", "finally", "lastly", "next", "later", "subsequently", ".", ";", "!", "?"}
_QUANT = {"each": "each", "every": "each", "all": "all", "both": "all", "either": "all", "any": "any"}
_NUMW = {"two": 2, "three": 3, "four": 4, "2": 2, "3": 3, "4": 4}
_FILLER = set("""the a an of and or please could you would can will i we want like need should must is are be was were
 that which who it its it's they them their this these those there here up down off out away from by with without
 as so too also just only then than when where while if still both either neither not do does did make sure
 table surface workspace scene board top side end head front back size sized sizes kind kinds type types one ones
 other another remaining rest next same way fits fit fitting suits suit belongs belong goes go sits sit lies lie
 rests rest stays stay finally lastly later left right whichever whatever what how its own made designed intended
 but yet however while whereas only instead anything something sensible nor neither meant for ready needs seated seating position positioned placed located called named labelled labeled marked
 stamped says reads where's matches matching match matched respectively accordingly accordingly""".split())
_VERBS = set("""put place insert seat drop move carry take pick lift set bring get fit push slot plug lay lower stand
 slide thread transfer deposit shift leave let grab hold mount install load deliver return hang rest cover balance
 position pass slip feed press tuck stick park store relocate fetch collect gather sort tray pour upend complete
 finish arrange organise organize assemble use do make ensure check release open close turn rotate flip spin
 start begin end go land throw toss dump stack mate match pair attach fasten secure drive screw bolt tighten
 situate sit stay keep lodge embed sink submit post file send pop snap click settle nestle""".split())
_KNOWN = (set(_KIND) | set(_DEST) | _GENERIC_DEST | _DEST_QUAL | _MIN | _MAX | _MID | _NEAR_MIN | _NEAR_MAX | _LEFT |
          _RIGHT | _REF_TRAY | _REF_ROBOT | _POSE | _PREPS | _ORDER_WORDS | set(_QUANT) | set(_NUMW) | _FILLER |
          _VERBS | {",", ".", ";", "!", "?", "'s", ":", "head", "its", "mm"})

_TOKEN = re.compile(r"m\d+(?:x\d+)?|\d+\s*mm|'s|[a-z]+(?:-[a-z]+)*|\d+|[,.;!?:]")


def _verbish(w: str) -> bool:
    """An inflected form of a known verb (moving, touched, moves)."""
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) > len(suf) + 2:
            stem = w[: -len(suf)]
            if stem in _VERBS or stem + "e" in _VERBS or (len(stem) > 2 and stem[-1] == stem[-2] and stem[:-1] in _VERBS):
                return True
    return False


def tokenize(text: str) -> list[str]:
    t = str(text or "").lower().replace("’", "'").replace("×", "x")
    t = re.sub(r"n't\b", " not", t)
    t = re.sub(r"\bm\s?(\d{2})\s?x\s?\d+", r"m\1", t)
    t = re.sub(r"\bm\s(\d{2})\b", r"m\1", t)
    t = re.sub(r"\b(\d+)\s*mm\b", r"mm\1", t)
    t = t.replace("(", ",").replace(")", ",").replace("\"", " ")
    out = []
    for tok in re.findall(r"mm\d+|m\d+|'s|[a-z]+(?:-[a-z]+)*|\d+|[,.;!?:]", t):
        if "-" in tok and not re.match(r"m\d", tok):
            out.extend(tok.split("-"))
        else:
            out.append(tok)
    return out


# --------------------------------------------------------------------------------------------- chunk records
@dataclass
class PartRef:
    kind: str  # bolt | nut | washer | any
    plural: bool = False
    quant: str = ""
    count: int = 0
    comp: str = ""  # min | max | mid
    msize: int = 0
    near: tuple[str, str] | None = None  # (min|max, tray|robot)
    side: str = ""
    pose: bool = False
    pos: int = 0
    pron: bool = False
    rest: bool = False  # "the other / next / remaining nut": not one already used
    note: str = ""


@dataclass
class DestRef:
    kind: str  # tray | bore | hex | any
    match: bool = False
    comp: str = ""
    msize: int = 0
    mm: int = 0
    ref: PartRef | None = None
    pos: int = 0
    plural: bool = False


@dataclass
class Unit:
    subjects: list[PartRef]
    dest: DestRef | None = None
    target: PartRef | str | None = None  # part (stacking) or "prev"
    target_prep: str = ""
    lo: int = 0  # token span (for pose cues)
    hi: int = 0
    first_order: str = ""  # "min"/"max": "smaller first"
    after_flag: bool = False


class _Chunker:
    """Walks the tokens once and builds `Unit`s."""

    def __init__(self, toks: list[str]):
        self.t = toks
        self.units: list[Unit] = []
        self.unknown = 0
        self.order_words: list[str] = []
        self.notes: list[str] = []
        self.pending: list[PartRef] = []
        self.pending_lo = 0
        self.target: PartRef | str | None = None
        self.target_prep = ""
        self.last_subjects: list[PartRef] = []
        self.stray_dest = 0
        self.leftover_parts = 0
        self.waiting_dest: DestRef | None = None
        self.pending_first = ""
        self.orphans: list[PartRef] = []
        self.coprep = False
        self.neg = False
        self.negated: list[PartRef] = []
        self.markers: list[tuple[str, int]] = []
        self.inherited = 0
        self.last_kind = "any"

    # -- helpers
    def _flush(self, hi: int) -> None:
        if self.pending and self.target is not None:
            self.units.append(Unit(self.pending, None, self.target, self.target_prep, self.pending_lo, hi))
        elif self.pending:
            self.orphans.extend(self.pending)  # named but never given a destination (unless "it" picks them up)
        if self.pending:
            self.last_subjects = self.pending
        self.pending, self.target, self.target_prep = [], None, ""

    def _skip_fill(self, i: int, words: set[str]) -> int:
        while i < len(self.t) and self.t[i] in words:
            i += 1
        return i

    def _read_near(self, i: int, direction: str, pr: PartRef) -> int:
        """After a near/far word at i-1: optional (to|from|than|the) then a reference noun."""
        j = i
        while j < len(self.t) and self.t[j] in {"to", "from", "than", "the", "toward", "towards", "of", "that", "is"}:
            j += 1
        if j < len(self.t) and (self.t[j] in _REF_TRAY or self.t[j] in _REF_ROBOT):
            ref = "tray" if self.t[j] in _REF_TRAY else "robot"
            pr.near = (direction, ref)
            return j + 1
        if pr.near is None:
            pr.near = (direction, "")
        return i

    # -- the main walk
    def run(self) -> None:
        t = self.t
        n = len(t)
        mods: list = []  # pending pre-modifiers
        quant, count = "", 0
        prep = ""
        prep_pos = -1
        i = 0
        while i < n:
            w = t[i]
            if self.neg and (w in {",", ";", ".", "then", "while", "but", "!", "?"} or
                             (w == "and" and i + 1 < n and (t[i + 1] in _VERBS or _verbish(t[i + 1])))):
                self.neg = False
            if w in _NEG_TRIG or (w in {"leave", "keep", "let"} and self._neg_lookahead(i)):
                self.neg = True
                self.notes.append("negation: the parts it names are not goals")
                mods, quant, count, prep = [], "", 0, ""
                i += 1
                continue
            if w == "neither" and False:
                pass
            if w in _QUANT and w != "any":
                quant = _QUANT[w]
                i += 1
                continue
            if w in _NUMW:
                count = _NUMW[w]
                i += 1
                continue
            if w in _MIN or w in _MAX or w in _MID:
                if w in _MIN and w in {"small", "little", "short", "least"} and False:
                    pass
                mods.append(("comp", "min" if w in _MIN else "max" if w in _MAX else "mid"))
                if i + 1 < n and t[i + 1] == "of":
                    mods.append(("single", True))  # "the smaller of the two bolts" picks one
                i += 1
                continue
            if w in _NEAR_MIN or w in _NEAR_MAX:
                mods.append(("near", "min" if w in _NEAR_MIN else "max", i))
                i += 1
                continue
            if w in _LEFT or w in _RIGHT:
                # "right hole" / "its right place" mean "correct"; sides only apply next to a part head
                mods.append(("side", "left" if w in _LEFT else "right"))
                i += 1
                continue
            if re.fullmatch(r"m\d+", w):
                mods.append(("msize", int(w[1:])))
                i += 1
                continue
            if re.fullmatch(r"mm\d+", w):
                mods.append(("mm", int(w[2:])))
                i += 1
                continue
            if w in {"other", "another", "remaining", "rest", "next", "last", "final"} and (
                    i + 1 < n and (t[i + 1] in _KIND or (t[i + 1] in {"of", "one"}))
                    or (i + 2 < n and t[i + 1] in {"two", "three"} and t[i + 2] in _KIND)):
                mods.append(("rest", True))
                i += 1
                continue
            if w in {"where", "wherever"} and i + 2 < n and t[i + 2] in {"fit", "fits", "belong", "belongs", "go",
                                                                          "goes", "match"}:
                d = DestRef("any", match=True, pos=i)  # "where they fit"
                i += 3
                self._on_dest(d, i)
                mods, quant, count, prep = [], "", 0, ""
                continue
            if w in _POSE:
                mods.append(("pose", True))
                i += 1
                continue
            if w == "its" or w == "their" or w in _DEST_QUAL:
                mods.append(("matchq", True))
                i += 1
                continue
            if w in _KIND and not (w in {"part", "parts", "piece", "pieces", "item", "items", "object", "objects",
                                         "thing", "things"} and self._is_noun_context(i)):
                pass
            comps = [m[1] for m in mods if m[0] == "comp"]
            msizes = [m[1] for m in mods if m[0] == "msize"]
            if w in _KIND and len(set(msizes)) > 1:
                for ms in dict.fromkeys(msizes):  # "the M16, M24 and M30 bolts"
                    self._on_part(PartRef(_KIND[w], False, "", 0, msize=ms, pos=i), prep, i + 1)
                mods, quant, count, prep = [], "", 0, ""
                i += 1
                continue
            if w in _KIND and len(set(comps)) > 1:
                for c in comps:
                    self._on_part(PartRef(_KIND[w], False, "", 0, comp=c, pos=i), prep, i + 1)
                mods, quant, count, prep = [], "", 0, ""
                i += 1
                continue
            if w in _KIND:
                pr = PartRef(_KIND[w], w in _PLURAL, quant, count, pos=i)
                for m in mods:
                    if m[0] == "comp":
                        pr.comp = m[1]
                    elif m[0] == "msize":
                        pr.msize = m[1]
                    elif m[0] == "near":
                        i2 = self._read_near_pre(m, pr)
                    elif m[0] == "side":
                        pr.side = m[1]
                    elif m[0] == "pose":
                        pr.pose = True
                    elif m[0] == "single":
                        pr.plural, pr.quant, pr.count = False, "", 0
                    elif m[0] == "rest":
                        pr.rest = True
                mods, quant, count = [], "", 0
                i += 1
                # post-modifiers
                i = self._post_part(i, pr)
                self._on_part(pr, prep, i)
                prep = ""
                continue
            if w in _DEST or w in _GENERIC_DEST:
                generic = w in _GENERIC_DEST and w not in _DEST
                if generic and not any(m[0] == "matchq" for m in mods) and not (
                        i > 0 and t[i - 1] in {"matching", "their", "its", "own", "right", "correct", "proper"}) \
                        and not (i + 1 < n and t[i + 1] in {"that", "which"} and t[i - 1] in {"the", "a"}):
                    # a verb ("place the nut") or an unrelated word
                    i += 1
                    mods = []
                    continue
                kind = "any" if generic else _DEST[w]
                if kind == "hex" and w == "hex" and i + 1 < n and t[i + 1] in _DEST:
                    i += 1  # "hex pocket": the head is the next word
                    continue
                d = DestRef(kind, pos=i, plural=w.endswith("s") and w not in {"bus"})
                for m in mods:
                    if m[0] == "comp":
                        d.comp = m[1]
                    elif m[0] == "msize":
                        d.msize = m[1]
                    elif m[0] == "mm":
                        d.mm = m[1]
                    elif m[0] in {"matchq", "side"}:
                        d.match = True  # "its matching hole", "the right hole"
                    elif m[0] == "near":
                        pass
                mods, quant, count = [], "", 0
                i += 1
                i = self._post_dest(i, d)
                self._on_dest(d, i)
                prep = ""
                continue
            if w == "there" and any(u.dest is not None for u in self.units):
                prev = [u for u in self.units if u.dest is not None][-1].dest
                i += 1
                self._on_dest(DestRef(prev.kind, prev.match, prev.comp, prev.msize, prev.mm, prev.ref, i, prev.plural), i)
                mods, quant, count, prep = [], "", 0, ""
                continue
            if w in {"one", "ones"}:
                pr = PartRef(self.last_kind, w == "ones", quant, count, pos=i)
                for m in mods:
                    if m[0] == "comp":
                        pr.comp = m[1]
                    elif m[0] == "msize":
                        pr.msize = m[1]
                    elif m[0] == "rest":
                        pr.rest = True
                mods, quant, count = [], "", 0
                i += 1
                self._on_part(pr, prep, i)
                prep = ""
                continue
            if w in {"it", "them", "they"}:
                pr = PartRef("any", w == "them" or w == "they", pron=True, pos=i)
                i += 1
                self._on_part(pr, prep, i)
                prep = ""
                mods, quant, count = [], "", 0
                continue
            if w in {"along", "together", "alongside", "besides", "plus"} and i + 1 < n and t[i + 1] == "with":
                self.coprep = True
                i += 2
                continue
            if w == "as" and i + 2 < n and t[i + 1] == "well" and t[i + 2] == "as":
                self.coprep = True
                i += 3
                continue
            if w in _PREPS:
                prep = w
                prep_pos = i
                mods = [m for m in mods if m[0] in ()]
                quant, count = "", 0
                i += 1
                continue
            if w in _ORDER_WORDS or w in {"once", "when", "whenever"}:
                nxt = t[i + 1] if i + 1 < n else ""
                if w == "first" and i > 0 and t[i - 1] in (_MIN | _MAX):
                    # "smaller first": sorts the unit just built or pending
                    self.order_words.append(w)
                    direction = "min" if t[i - 1] in _MIN else "max"
                    if self.pending:
                        self.pending_first = direction
                    elif self.units:
                        self.units[-1].first_order = direction
                    mods = [m for m in mods if m[0] != "comp"]
                elif w in {"first", "firstly", "initially"} or (w in {"start", "begin", "starting", "beginning"}
                                                                 and nxt in {"with", "by", "off", ","}):
                    self.order_words.append("first")
                    self.markers.append(("front", i))
                elif w in {"finally", "lastly", "last"} or (w in {"finish", "finishing", "end", "ending", "conclude"}
                                                           and nxt in {"with", "by"}):
                    self.order_words.append("finally")
                    self.markers.append(("back", i))
                    self._flush(i)
                elif w in {"after", "once", "when", "whenever"} and nxt not in {"that", "this", "which", "all"}:
                    self.order_words.append(w)
                    self._flush(i)
                    self.markers.append(("after", i))
                elif w == "before":
                    self.order_words.append(w)
                    self._flush(i)
                    self.markers.append(("before", i))
                else:
                    self.order_words.append(w)
                    if w in _FLUSH:
                        self._flush(i)
                prep = ""
                i += 1
                continue
            if w in _FLUSH:
                self._flush(i)
                prep = ""
                mods, quant, count = [], "", 0
                i += 1
                continue
            if w in {",", ":", "and", "or"} or w in {"&", "plus"}:
                i += 1
                continue
            if w in _VERBS or _verbish(w):
                mods = []
                quant, count = "", 0
                prep = ""
                i += 1
                continue
            if w in _FILLER or w in _KNOWN:
                if w in {"that", "which", "is", "are", "the", "a", "an", "of", "and", "also", "to", "so", "as"}:
                    pass
                i += 1
                continue
            self.unknown += 1
            mods = [] if w not in {"sized"} else mods
            i += 1
        self._flush(n)
        if self.orphans:
            keep = []
            for o in self.orphans:
                prev = [u for u in self.units if u.hi <= o.pos and u.dest is not None and u.target is None]
                if prev and (prev[-1].dest.kind == "tray" or prev[-1].dest.match):
                    self.units.append(Unit([o], prev[-1].dest, None, "", o.pos, o.pos + 1))
                    self.inherited += 1
                else:
                    keep.append(o)
            self.orphans = keep
            self.units.sort(key=lambda u: u.lo)
        if self.waiting_dest is not None:
            self.stray_dest += 1
            self.notes.append("destination with no part")

    def _is_noun_context(self, i: int) -> bool:
        return True

    def _neg_lookahead(self, i: int) -> bool:
        """'leave X alone / where it is', 'keep X out of ...' (but not 'leave X in the tray')."""
        t = self.t
        j = i + 1
        while j < len(t) and t[j] not in {",", ";", ".", "then", "and"}:
            j += 1
        seg = t[i + 1:j]
        if t[i] == "keep":
            return "out" in seg or "away" in seg
        if any(x in _LEAVE_NEG for x in seg) or "where" in seg or ("as" in seg and ("is" in seg or "it" in seg)):
            return True
        return any(seg[k] == "in" and k + 1 < len(seg) and seg[k + 1] == "place" for k in range(len(seg)))

    def _read_near_pre(self, m, pr: PartRef):
        pr.near = (m[1], "")
        return None

    def _post_part(self, i: int, pr: PartRef) -> int:
        """Modifiers after the head: 'nearer the tray', 'labelled M30', 'standing', 'on the left'."""
        t = self.t
        n = len(t)
        while i < n:
            j = i
            while j < n and t[j] in {"that", "which", "is", "are", "sits", "sit", "lies", "lie", "stands", "located",
                                     "positioned", "placed", "currently", "being", "the", "on", "at", "in", "with",
                                     "of", "its", "size", "marked", "labelled", "labeled", "called", "named",
                                     "stamped", "reading"} and j - i < 6:
                j += 1
            if (j < n and (t[j] in _MIN or t[j] in _MAX) and 0 < j - i <= 3 and t[i] in {"that", "which"}
                    and (j + 1 >= n or t[j + 1] not in _KIND and t[j + 1] not in _DEST)):
                pr.comp = "min" if t[j] in _MIN else "max"
                i = j + 1
                continue
            if j < n and t[j] == "neither":  # "the bolt that is neither the smallest nor the largest"
                k, excl = j + 1, set()
                while k < n and (t[k] in _MIN or t[k] in _MAX or t[k] in {"the", "nor", "a", "an", "one", "bolt", "nut"}):
                    if t[k] in _MIN:
                        excl.add("min")
                    elif t[k] in _MAX:
                        excl.add("max")
                    k += 1
                if excl == {"min", "max"}:
                    pr.comp = "mid"
                    i = k
                    continue
            if j < n and (t[j] in _NEAR_MIN or t[j] in _NEAR_MAX):
                direction = "min" if t[j] in _NEAR_MIN else "max"
                i = self._read_near(j + 1, direction, pr)
                continue
            if j < n and re.fullmatch(r"m\d+", t[j]) and j > i:
                pr.msize = int(t[j][1:])
                i = j + 1
                continue
            if j < n and t[j] in _POSE and j == i or (j < n and t[j] in {"upright", "standing", "vertical"} and
                                                   t[i] in {"that", "which", "is", "standing"}):
                pr.pose = True
                i = j + 1
                continue
            if j < n and (t[j] in _LEFT or t[j] in _RIGHT) and j > i and t[i] in {"on", "at", "to", "the"} and \
                    t[j - 1] in {"the", "on", "at"}:
                pr.side = "left" if t[j] in _LEFT else "right"
                i = j + 1
                continue
            # a pending near modifier waiting for its reference: "the closest bolt to the tray"
            if pr.near is not None and pr.near[1] == "" and i < n and t[i] in {"to", "from", "than"}:
                k = self._read_near(i, pr.near[0], pr)
                if k > i:
                    i = k
                    continue
            break
        return i

    def _post_dest(self, i: int, d: DestRef) -> int:
        """'that matches its size', 'for the biggest bolt', 'sized for it', "that fits the bolt"."""
        t = self.t
        n = len(t)
        # an mm size: "20 mm hole" is handled as a pre-mod; "the hole of 28 mm" is rare
        j = i
        trig = {"that", "which", "matching", "matches", "match", "fits", "fit", "for", "sized", "made", "designed",
                "intended", "suited", "suits", "suit", "belonging", "meant", "corresponding", "to", "of"}
        if j < n and t[j] in trig:
            k = j
            seen_match = False
            while k < n and t[k] in trig | {"is", "are", "its", "their", "the", "a", "it", "size", "them", "own",
                                            "was", "were", "be", "fits", "fit", "exactly", "perfectly", "right",
                                            "correctly", "properly", "just", "also", "can", "will", "would", "could"}:
                if t[k] in {"that", "which", "matching", "matches", "match", "fits", "fit", "sized", "made", "for",
                            "designed", "intended", "suited", "suits", "suit", "belonging", "meant",
                            "corresponding"}:
                    seen_match = True
                k += 1
            if seen_match:
                d.match = True
                # an explicit referent: "for the biggest bolt"
                m2 = k
                mods: list = []
                while m2 < n and (t[m2] in _MIN | _MAX | _MID | {"the", "a", "an", "this", "that"} or
                                  re.fullmatch(r"m\d+", t[m2])):
                    mods.append(t[m2])
                    m2 += 1
                if m2 < n and t[m2] in _KIND and t[m2] not in _PLURAL | {"everything"}:
                    pr = PartRef(_KIND[t[m2]], pos=m2)
                    for mm in mods:
                        if mm in _MIN:
                            pr.comp = "min"
                        elif mm in _MAX:
                            pr.comp = "max"
                        elif mm in _MID:
                            pr.comp = "mid"
                        elif mm.startswith("m"):
                            pr.msize = int(mm[1:])
                    d.ref = pr
                    return self._post_part(m2 + 1, pr) if False else m2 + 1
                return k
        # possessive: "the bolt's hole" is handled by the caller via the 's token
        return i

    # -- events
    def _on_part(self, pr: PartRef, prep: str, end: int) -> None:
        if self.neg:
            if not pr.pron:
                self.negated.append(pr)
            return
        if prep == "through" and not self.pending and self.units and self.units[-1].target is None \
                and self.units[-1].dest is not None and not pr.pron:
            self.units[-1].target = pr  # "put the bolt in the hole through the washer"
            self.units[-1].target_prep = prep
            return
        if not pr.pron and pr.kind != "any":
            self.last_kind = pr.kind
        if self.coprep and not pr.pron:
            self.coprep = False
            if self.units and not self.pending and self.units[-1].dest is not None:
                self.units[-1].subjects.append(pr)  # "in the tray along with the nut"
                return
        if pr.pron:
            if prep and prep not in {"in", "into", "to"} or (prep and self.pending):
                # "through it", "onto it": the referent is the previous unit's subject
                if self.pending or self.units or self.last_subjects:
                    self.target = "prev"
                    self.target_prep = prep
                return
            # "place it in the tray": the subject again
            if not self.pending and self.last_subjects:
                self.pending = list(self.last_subjects)
                self.pending_lo = pr.pos
                self.orphans = [o for o in self.orphans if o not in self.last_subjects]
            return
        if prep and self.pending and prep in _STACK_PREP and self.target is None:
            # a part as the object of a preposition: "washer on the bolt", "bolt through the washer"
            self.target = pr
            self.target_prep = prep
            return
        if self.pending and self.target is not None:
            self._flush(end)
        if self.waiting_dest is not None and not self.pending:
            self.units.append(Unit([pr], self.waiting_dest, None, "", pr.pos, end))
            self.last_subjects = [pr]
            self.waiting_dest = None
            return
        if not self.pending:
            self.pending_lo = pr.pos
        self.pending.append(pr)

    def _on_dest(self, d: DestRef, end: int) -> None:
        if self.neg:
            return
        if self.orphans and any(w in {"each", "every", "respectively"} for w in self.t[max(0, d.pos - 4):d.pos]):
            self.pending = self.orphans + self.pending  # "A first, then B, each in its pocket"
            self.orphans = []
        if self.pending:
            self.units.append(Unit(self.pending, d, self.target, self.target_prep, self.pending_lo, end))
            self.last_subjects = self.pending
            self.pending, self.target, self.target_prep = [], None, ""
            if getattr(self, "pending_first", ""):
                self.units[-1].first_order = self.pending_first
                self.pending_first = ""
        elif self.units and self.units[-1].dest is None and self.units[-1].target is not None:
            self.units[-1].dest = d
            self.units[-1].hi = end
        elif self.units and self.units[-1].dest is not None and d.kind == self.units[-1].dest.kind == "tray":
            pass
        else:  # destination first ("Cover the largest hole with the washer", "Tray both parts"): wait for the part
            self.waiting_dest = d


# --------------------------------------------------------------------------------------------- resolving
def _seat_xy(seats, key: str):
    s = seats.get(key) if hasattr(seats, "get") else None
    if s is None:
        return None
    if isinstance(s, dict):
        return tuple(s["xy"])
    if hasattr(s, "xy"):
        return tuple(s.xy)
    return tuple(s)


class _Resolver:
    def __init__(self, parts: list[P], seats):
        self.parts = parts
        self.seats = seats
        self.kit = [p for p in parts if p.kit]
        self.tray_xy = _seat_xy(seats, "tray")
        self.notes: list[str] = []
        self.ambiguous: list[tuple[str, list[str]]] = []
        self.penalty = 0.0
        self.used: set[str] = set()
        self.cap = 1.0

    def cands(self, pr: PartRef) -> list[P]:
        pool = self.kit if self.kit else self.parts
        if pr.kind != "any":
            c = [p for p in pool if p.shape == pr.kind]
            if not c:  # no kit part of that kind: clutter classes may be named
                c = [p for p in self.parts if p.shape == pr.kind]
                if c:
                    self.notes.append(f"no kit {pr.kind}, using clutter")
            return c
        return list(pool)

    def resolve(self, pr: PartRef, ctx_seat: str = "") -> list[P]:
        c = self.cands(pr)
        if not c:
            self.penalty += 0.4
            self.notes.append(f"no part for {pr.kind}")
            return []
        if pr.rest:
            left = [p for p in c if p.id not in self.used]
            if left:
                c = left
        if pr.msize:
            f = [p for p in c if p.size == pr.msize]
            if f:
                c = f
            else:
                self.penalty += 0.2
                self.notes.append(f"no M{pr.msize} {pr.kind}")
        multi = pr.plural or pr.quant in {"each", "all"}
        if pr.near and pr.near[1]:
            ref = self.tray_xy if pr.near[1] == "tray" else (0.0, 0.0)
            if ref is not None and len(c) > 1:
                d = [math.hypot(p.xy[0] - ref[0], p.xy[1] - ref[1]) for p in c]
                k = int(np.argmin(d) if pr.near[0] == "min" else np.argmax(d))
                srt = sorted(d)
                gap = (srt[1] - srt[0]) if pr.near[0] == "min" else (srt[-1] - srt[-2])
                if gap < 0.03:
                    self.cap = min(self.cap, 0.5)
                    self.penalty += 0.15
                    self.notes.append("position phrase within 3 cm margin")
                c = [c[k]]
        elif pr.near and not pr.near[1] and len(c) > 1:
            self.penalty += 0.3
            self.notes.append("near/far with no reference")
        if pr.side and len(c) > 1:
            k = int(np.argmax([p.xy[1] for p in c]) if pr.side == "left" else np.argmin([p.xy[1] for p in c]))
            c = [c[k]]
            self.penalty += 0.15
            self.notes.append("left/right guessed in the robot frame")
        if pr.comp and len(c) > 1 and not multi:
            c = sorted(c, key=lambda p: p.size)
            if pr.comp == "min":
                c = [c[0]]
            elif pr.comp == "max":
                c = [c[-1]]
            else:
                if len(c) % 2 == 0:
                    self.cap = min(self.cap, 0.5)
                    self.notes.append("'middle' of an even number of parts")
                c = [c[len(c) // 2]]
        elif pr.comp and multi:
            c = sorted(c, key=lambda p: p.size)
            if pr.count and 0 < pr.count < len(c) and pr.comp in {"min", "max"}:
                c = c[:pr.count] if pr.comp == "min" else c[-pr.count:]
        if multi or (pr.kind == "any" and (pr.quant or pr.plural)):
            if pr.count and len(c) != pr.count:
                self.notes.append(f"said {pr.count}, found {len(c)}")
                self.penalty += 0.1
            return sorted(c, key=lambda p: (p.shape, p.size))
        if len(c) > 1:
            if ctx_seat:  # a destination that only one candidate fits ("the nut" -> hex_m36)
                f = [p for p in c if matching_seat(p.shape, p.size) == ctx_seat]
                if len(f) == 1:
                    return f
            self.ambiguous.append((pr.kind, [p.id for p in c]))
            self.penalty += 0.45
            self.notes.append(f"'{pr.kind}' is ambiguous among {len(c)} parts")
            return [c[0]]
        return c

    def seat_for(self, d: DestRef, part: P, ref_part: P | None = None) -> str:
        if d.kind == "tray":
            return "tray"
        fam = d.kind
        if fam == "any":
            fam = {"bolt": "bore", "washer": "bore", "nut": "hex"}.get(part.shape, "bore")
        if fam == "bore" and part.shape == "nut" or fam == "hex" and part.shape in {"bolt", "washer"}:
            if not (d.comp or d.msize or d.mm or d.ref):
                self.penalty += 0.2
                self.notes.append(f"{part.shape} sent to a {fam}; using its matching seat")
                return matching_seat(part.shape, part.size)
        table = _BORES if fam == "bore" else _HEXES
        if d.mm:
            m = (_BORE_MM if fam == "bore" else _HEX_MM).get(d.mm)
            if m:
                return m
        if d.msize:
            s = table.get(d.msize)
            if s:
                return s
            self.penalty += 0.2
        if d.ref is not None:
            if ref_part is not None:
                return matching_seat(ref_part.shape, ref_part.size)
        if d.comp:
            order = [table[k] for k in sorted(table)]
            return order[0] if d.comp == "min" else order[-1] if d.comp == "max" else order[len(order) // 2]
        s = matching_seat(part.shape, part.size)
        if fam == "bore" and part.shape == "washer" and not d.match:
            self.penalty += 0.1
            self.notes.append("washer over an unqualified hole: assuming the biggest")
        if not s:
            self.penalty += 0.3
        return s


# --------------------------------------------------------------------------------------------- parse
def parse(instruction: str, parts, seats) -> TaskPlan:
    """The instruction -> goals over concrete part ids. `parts`: detected parts; `seats`: seat id -> Seat/xy."""
    instruction = instruction if isinstance(instruction, str) else str(instruction or "")
    plist = [_norm_part(p) for p in parts]
    toks = tokenize(instruction)
    ch = _Chunker(toks)
    ch.run()
    rs = _Resolver(plist, seats)
    goals: list[Goal] = []
    notes = list(ch.notes)
    unit_goals: list[list[Goal]] = []

    def part_by_id(pid):
        return next(p for p in plist if p.id == pid)

    prev_subject: list[P] = []
    by_lo = sorted(range(len(ch.units)), key=lambda k: ch.units[k].lo)
    cut: dict[int, int] = {}
    for r, k in enumerate(by_lo):
        u = ch.units[k]
        if r + 1 < len(by_lo):
            nxt = ch.units[by_lo[r + 1]].lo
            bounds = [j for j in range(max(u.hi, u.lo), nxt) if toks[j] in {"and", "then", ",", ";", "."}]
            cut[k] = bounds[-1] if bounds else nxt
        else:
            cut[k] = len(toks)
    for ui, u in enumerate(ch.units):
        ug: list[Goal] = []
        # destination first, so a "the nut" with several candidates can use it
        subjects: list[P] = []
        ctx = ""
        if u.dest is not None and u.dest.kind in {"bore", "hex"} and (u.dest.comp or u.dest.msize or u.dest.mm):
            ctx = rs.seat_for(u.dest, P("", "", (0, 0), "bolt" if u.dest.kind == "bore" else "nut", 0))
        for sref in u.subjects:
            subjects += [s for s in rs.resolve(sref, ctx) if s not in subjects]
        if u.first_order:
            subjects.sort(key=lambda p: p.size, reverse=(u.first_order == "max"))
        target_part: P | None = None
        if u.target is not None:
            if u.target == "prev":
                target_part = prev_subject[0] if prev_subject else None
            else:
                tc = rs.resolve(u.target)
                target_part = tc[0] if tc else None
            if target_part is None:
                rs.penalty += 0.3
        for s in subjects:
            if target_part is not None:
                if s.shape == "washer" and target_part.shape == "bolt":
                    ug.append(Goal(s.id, "", target_part.id, ""))
                elif s.shape == "bolt" and target_part.shape == "washer":
                    seat = ""
                    if u.dest is not None:
                        seat = rs.seat_for(u.dest, s)
                    seat = seat or matching_seat(s.shape, s.size)
                    ug.append(Goal(s.id, seat, target_part.id, ""))
                else:
                    rs.penalty += 0.3
                    notes.append(f"unsupported stacking {s.cls} on {target_part.cls}")
            elif u.dest is not None:
                ref_part = None
                if u.dest.ref is not None:
                    rr = rs.resolve(u.dest.ref)
                    ref_part = rr[0] if rr else None
                seat = rs.seat_for(u.dest, s, ref_part)
                ug.append(Goal(s.id, seat, "", ""))
            else:
                rs.penalty += 0.2
                notes.append(f"no destination for {s.id}")
        # a bolt stood in the tray
        if u.dest is not None and u.dest.kind == "tray":
            # this unit's own words: from the last boundary before it to the last boundary before the next unit
            r = by_lo.index(ui)
            start = max(0, u.lo - 4)
            if r > 0:
                start = max(start, cut[by_lo[r - 1]] + 1)
            window = toks[start:cut[ui]]
            cue = any(w in _POSE for w in window) or "on its head" in " ".join(window) or \
                "head down" in " ".join(window) or "on end" in " ".join(window) or \
                any(s.pose for s in u.subjects)
            if cue:
                for g in ug:
                    if part_by_id(g.part).shape == "bolt":
                        g.pose = "standing"
        unit_goals.append(ug)
        rs.used |= {x.id for x in subjects}
        prev_subject = subjects or prev_subject

    # negated parts ("leave the washer alone", "do not touch the larger bolt") are never goals
    negated: set[str] = set()
    for nr in ch.negated:
        negated |= {x.id for x in rs.resolve(nr)}
    if negated:
        notes.append(f"negated parts: {sorted(negated)}")
    # ordering words: "A after B", "before A, B", "start with A", "finally A"
    ordered_units = [unit_goals[k] for k in _unit_order(ch.units, ch.markers)]
    for ug in ordered_units:
        ug = [g for g in ug if g.part not in negated]
        for g in ug:
            if any(x.part == g.part for x in goals):
                notes.append(f"{g.part} has two goals")
                rs.penalty += 0.2
                continue
            goals.append(g)

    # stacking: a bolt through a washer needs the washer over the bolt's hole first
    ordered_extra = False
    for g in list(goals):
        if g.on and g.seat:
            wg = next((x for x in goals if x.part == g.on), None)
            if wg is None:
                wg = Goal(g.on, g.seat, "", "")
                goals.insert(goals.index(g), wg)
                notes.append("washer goal added for the stack")
            if wg.seat != g.seat:
                notes.append(f"washer seat {wg.seat} -> {g.seat} (it must lie over the bolt's hole)")
                wg.seat = g.seat
            if goals.index(wg) > goals.index(g):
                goals.remove(wg)
                goals.insert(goals.index(g), wg)
            ordered_extra = True

    bad_goals = [g for g in goals if not g.seat and not g.on]
    if bad_goals:  # a goal with no seat is not in the schema
        goals = [g for g in goals if g.seat or g.on]
        rs.cap = min(rs.cap, 0.45)
        notes.append(f"dropped goals with no seat: {[g.part for g in bad_goals]}")
    ordered = bool(ch.order_words) or ordered_extra
    # confidence
    conf = 0.97
    conf -= min(0.4, 0.05 * ch.unknown)
    conf -= min(0.6, rs.penalty)
    conf -= 0.3 * ch.stray_dest
    conf -= 0.12 * ch.inherited
    if ch.orphans:
        conf -= 0.5
        plan_note = "a part is named but never given a destination"
        notes.append(plan_note)
    if not goals:
        conf = 0.0
    elif ch.pending:
        conf -= 0.2
    conf = min(conf, rs.cap)
    plan = TaskPlan(goals, [], ordered, max(0.0, round(conf, 3)), "text", notes + rs.notes)
    plan.ambiguous = rs.ambiguous
    plan.decoys = make_decoys(plan.goals, plist, seats)
    return plan


def _unit_order(units: list, markers: list) -> list[int]:
    """Execution order of the units: text order, then "A after B" (B first), a leading "before A, B" (B first),
    "start with A" / "A first" (A to the front), "finally A" / "A last" (A to the back)."""
    lst = sorted(range(len(units)), key=lambda k: units[k].lo)
    rank = {k: 0 for k in lst}
    for kind, m in markers:
        before = [k for k in lst if units[k].hi <= m]
        after = [k for k in lst if units[k].lo >= m]
        if kind == "after" and before and after:
            f, p = after[0], before[-1]
            if f != p:
                lst.remove(f)
                lst.insert(lst.index(p), f)
        elif kind == "before" and not before and len(after) >= 2:
            x = after[0]
            lst.remove(x)
            lst.insert(max(lst.index(k) for k in after[1:]) + 1, x)
        elif kind in {"front", "back"}:
            tgt = None
            span = [k for k in lst if units[k].lo < m < units[k].hi]  # "seat the nut first in its pocket"
            if span:
                tgt = span[0]
            elif before and m - units[before[-1]].hi <= 0 and m > 0:
                tgt = before[-1]
            elif after:
                tgt = after[0]
            if tgt is not None:
                rank[tgt] = -1 if kind == "front" else 1
    return sorted(lst, key=lambda k: (rank[k], lst.index(k)))


def make_decoys(goals: list[Goal], parts: list[P], seats=None) -> list[Decoy]:
    """Every part that is not a goal part must stay out of the goals' seats (and out of every hole/pocket of
    the families the goals use, as the public tasks' decoys do)."""
    used = {g.part for g in goals} | {g.on for g in goals if g.on}
    fams: set[str] = set()
    for g in goals:
        if g.seat.startswith("bore"):
            fams |= set(_BORES.values())
        elif g.seat.startswith("hex"):
            fams |= set(_HEXES.values())
        elif g.seat:
            fams.add(g.seat)
    not_in = tuple(sorted(fams | {g.seat for g in goals if g.seat}))
    return [Decoy(p.id, not_in) for p in parts if p.id not in used]


# --------------------------------------------------------------------------------------------- goal image
def _rel_frame(seat, xy) -> tuple[float, float]:
    """xy in the seat's (the fixture's) local frame."""
    c, s = math.cos(seat.yaw), math.sin(seat.yaw)
    dx, dy = xy[0] - seat.xy[0], xy[1] - seat.xy[1]
    return c * dx + s * dy, -s * dx + c * dy


def _axis_z(p: P) -> float | None:
    """Vertical component of a bolt's body +x (toward the head): <-0.8 head down (standing), >0.8 head up."""
    return None if p.R is None else float(p.R[2, 0])


def relation(p: P, scene: list[P], seats) -> tuple | None:
    """Where one part is in a scene: ("seat", id), ("tray", pose), ("on", bolt id) or None.
    Thresholds are loose on purpose (the seats are 7+ cm apart and a part resting in the table plane is 8+ cm
    below a seated one), so a centimetre or two of perception error does not change the answer."""
    if p.pos is None:
        return None
    x, y, z = p.pos
    az = _axis_z(p)
    best = None
    for sid, s in seats.items():
        if s.kind == "tray":
            continue
        d = math.hypot(x - s.xy[0], y - s.xy[1])
        cand = None
        if s.kind == "hole_vertical" and p.shape == "bolt":
            if d < 0.04 and (az is None or az > 0.6) and z > s.top_z - 0.09:
                cand = (d, ("seat", sid))
        elif s.kind == "hole_vertical" and p.shape == "washer":
            if d < 0.04 and s.top_z - 0.035 < z < s.top_z + 0.06:
                cand = (d, ("seat", sid))
        elif s.kind == "hex_pocket" and p.shape == "nut":
            if d < 0.045 and s.floor_z - 0.03 < z < s.top_z + 0.03:
                cand = (d, ("seat", sid))
        if cand and (best is None or cand[0] < best[0]):
            best = cand
    if best:
        return best[1]
    if p.shape == "washer":  # around a standing bolt, resting on its head
        for b in scene:
            if b.shape != "bolt" or b.pos is None or b.id == p.id:
                continue
            baz = _axis_z(b)
            if baz is not None and baz > -0.7:
                continue
            if math.hypot(x - b.pos[0], y - b.pos[1]) < 0.035 and z < b.pos[2] + 0.06 and z > 0.0:
                return ("on", b.id)
    tray = seats.get("tray")
    if tray is not None:
        lx, ly = _rel_frame(tray, (x, y))
        if abs(lx) < tray.half[0] + 0.015 and abs(ly) < tray.half[1] + 0.015 and z < tray.top_z + 0.09:
            pose = "standing" if (p.shape == "bolt" and az is not None and az < -0.85) else ""
            return ("tray", pose)
    return None


def infer_from_goal_scene(start_parts, goal_parts, seats) -> tuple[list[Goal], float, list[str]]:
    """Goals read off the finished scene: every part whose relation to the seats changed between the start
    scene and the goal scene. Parts are matched by class (nearest first when a class repeats).
    Returns (goals, confidence, notes)."""
    goals, conf, notes, _ = infer_with_matches(start_parts, goal_parts, seats)
    return goals, conf, notes


def infer_with_matches(start_parts, goal_parts, seats):
    """As `infer_from_goal_scene`, plus the set of start part ids that were found again in the goal scene
    (a part that was matched and did not move is evidence it is not a goal; an unmatched one is no evidence)."""
    S = [_norm_part(p) for p in start_parts]
    G = [_norm_part(p) for p in goal_parts]
    notes: list[str] = []
    match: dict[str, P] = {}  # start id -> goal part
    for cls in {p.cls for p in S}:
        ss = [p for p in S if p.cls == cls]
        gg = [p for p in G if p.cls == cls]
        used = set()
        for s in ss:
            if not gg:
                continue
            order = sorted([g for g in gg if g.id not in used],
                           key=lambda g: math.hypot(g.xy[0] - s.xy[0], g.xy[1] - s.xy[1]))
            if order:
                match[s.id] = order[0]
                used.add(order[0].id)
    goals: list[Goal] = []
    rel_g = {sid: relation(g, G, seats) for sid, g in match.items()}
    rel_s = {s.id: relation(s, S, seats) for s in S}
    gid_to_sid = {g.id: sid for sid, g in match.items()}
    for s in S:
        g = match.get(s.id)
        if g is None:
            continue
        rg, rs_ = rel_g[s.id], rel_s[s.id]
        if rg is None or rg == rs_:
            continue
        if rg[0] == "seat":
            goals.append(Goal(s.id, rg[1], "", ""))
        elif rg[0] == "tray":
            goals.append(Goal(s.id, "tray", "", rg[1]))
        elif rg[0] == "on":
            goals.append(Goal(s.id, "", gid_to_sid.get(rg[1], rg[1]), ""))
    # a bolt through a washer: the washer lies over the same hole as the bolt
    for g in goals:
        if g.seat.startswith("bore") and g.part:
            sp = next(p for p in S if p.id == g.part)
            if sp.shape == "bolt":
                for w in goals:
                    wp = next(p for p in S if p.id == w.part)
                    if wp.shape == "washer" and w.seat == g.seat and not w.on:
                        g.on = w.part
    goals.sort(key=lambda g: (0 if (g.seat and not g.on and not g.pose) else 1))
    # washers first when something sits on them
    goals.sort(key=lambda g: 1 if g.on else 0)
    conf = 0.95 if goals else 0.0
    if len(match) < len(S):
        notes.append(f"{len(S) - len(match)} start parts have no goal-scene match")
        conf *= 0.9
    moved = {sid: math.hypot(g.xy[0] - next(p for p in S if p.id == sid).xy[0],
                             g.xy[1] - next(p for p in S if p.id == sid).xy[1]) for sid, g in match.items()}
    return goals, conf, notes, moved


# --------------------------------------------------------------------------------------------- combine
_COMPAT = {"bolt": lambda seat: seat.startswith("bore") or seat == "tray",
           "nut": lambda seat: seat.startswith("hex") or seat == "tray",
           "washer": lambda seat: seat.startswith("bore") or seat == "tray" or seat == ""}


def _g_key(g: Goal):
    return (g.seat, g.on, g.pose)


TRUST_TEXT = 0.8  # a text plan at or above this confidence keeps its seats and poses when the image disagrees


def combine(text_plan: TaskPlan, image_goals: list[Goal], image_conf: float, parts, image_notes=None,
            matched: dict[str, float] | None = None) -> TaskPlan:
    """Rules (text confidence t, image goals I; `matched` = start part id -> xy distance it moved, for parts found again in the goal scene):
    1. text and image agree                         -> the plan, confidence 0.99, source "both".
    2. text found nothing / t < 0.5                 -> the image goals (source "image"); when both name the same
       parts the text's goal order and `ordered` are kept.
    3. the image found nothing                      -> the text plan, confidence x0.85 (unconfirmed).
    4. they differ and t >= TRUST_TEXT:
       a. same parts, different seat/pose          -> the text plan, confidence capped at 0.6, difference noted
          (text is exact on every phrasing tried; goal-scene inference degrades with perception noise);
       b. the image adds or omits a whole part     -> the image decides membership: a text-only part is dropped only if
          the goal scene shows it did not move (matched, within 4 cm of its start), kept if the goal scene
          does not show it at all; an image-only part is added. Seats/poses of shared parts come from the text.
    5. they differ and 0.5 <= t < TRUST_TEXT        -> per part: the image's goal if it is compatible with the part
       (bolts: own bore or tray; nuts: pocket or tray; washers: bore, tray or on a bolt), else the text's; a part
       only the text names is kept only if t >= 0.6; a part only the image shows moved is added."""
    P_ = {p.id: p for p in (_norm_part(x) for x in parts)}
    I = {g.part: g for g in image_goals}
    notes = list(text_plan.notes)
    tset = {g.part for g in text_plan.goals}
    iset = set(I)
    if not text_plan.goals or text_plan.confidence < 0.5:
        if image_goals:
            out = list(image_goals)
            ordered = any(g.on for g in image_goals)
            if tset == iset:  # same parts: the words still know the order
                out = [I[g.part] for g in text_plan.goals]
                ordered = text_plan.ordered
            plan = TaskPlan(out, [], ordered, round(image_conf * 0.9, 3), "image",
                            notes + ["text unusable; goals from the goal image"])
            plan.decoys = make_decoys(plan.goals, list(P_.values()))
            return plan
        return text_plan
    if not image_goals:
        text_plan.confidence = round(text_plan.confidence * 0.85, 3)
        text_plan.notes.append("no goal-image evidence")
        return text_plan
    if text_plan.key() == frozenset((g.part, g.seat, g.on, g.pose) for g in image_goals):
        text_plan.confidence = 0.99
        text_plan.source = "both"
        return text_plan
    diff = f"text {sorted(text_plan.key())} vs image {sorted((g.part, g.seat, g.on, g.pose) for g in image_goals)}"
    if text_plan.confidence >= TRUST_TEXT:
        if tset == iset:
            text_plan.confidence = round(min(text_plan.confidence, 0.6), 3)
            text_plan.notes.append("DISAGREE, kept text: " + diff)
            return text_plan
        out = []
        for g in text_plan.goals:
            if g.part in I or matched is None or g.part not in matched or matched[g.part] > 0.04:
                out.append(g)  # the image shows it moved, or does not show it
            else:
                notes.append(f"{g.part}: dropped (the goal scene shows it did not move)")
        for ig in image_goals:
            if ig.part not in tset:
                out.append(ig)
                notes.append(f"{ig.part}: only the image shows it moved; added")
        out.sort(key=lambda g: 1 if g.on else 0)
        plan = TaskPlan(out, [], text_plan.ordered or any(g.on for g in out), round(min(text_plan.confidence, 0.6), 3),
                        "text+image", notes + ["DISAGREE on the part set: " + diff])
        plan.decoys = make_decoys(out, list(P_.values()))
        return plan
    out: list[Goal] = []
    for g in text_plan.goals:
        ig = I.get(g.part)
        if ig is None:
            if text_plan.confidence >= 0.6:
                out.append(g)
                notes.append(f"{g.part}: text only")
        elif _g_key(ig) == _g_key(g):
            out.append(g)
        else:
            ok = _COMPAT.get(P_[g.part].shape, lambda s_: True)(ig.seat) if g.part in P_ else True
            out.append(ig if ok else g)
            notes.append(f"{g.part}: image {_g_key(ig)} vs text {_g_key(g)}; took the {'image' if ok else 'text'}")
    for ig in image_goals:
        if ig.part not in tset:
            out.append(ig)
            notes.append(f"{ig.part}: only the image shows it moved; added")
    out.sort(key=lambda g: 1 if g.on else 0)
    plan = TaskPlan(out, [], text_plan.ordered or any(g.on for g in out),
                    round(min(text_plan.confidence, image_conf, 0.7), 3), "text+image", notes + ["DISAGREE: " + diff])
    plan.decoys = make_decoys(out, list(P_.values()))
    return plan


def understand(instruction: str, parts, seats, start_parts=None, goal_parts=None) -> TaskPlan:
    """Instruction text plus (optionally) the start and goal scenes -> one plan."""
    t = parse(instruction, parts, seats)
    if goal_parts is None:
        return t
    ig, ic, inotes, matched = infer_with_matches(start_parts if start_parts is not None else parts, goal_parts, seats)
    return combine(t, ig, ic, parts, inotes, matched)
