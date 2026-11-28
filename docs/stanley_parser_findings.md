# Stress test of the planner's instruction parser (policy/planner/instructions.py @ 89e960d)

Read-only test. His file is untouched: it is copied to `tools/stanley_instructions.py` on branch `parser-stress`
(cut from `origin/instruction-reader`). Nothing here was pushed or applied to a shared branch.

* Harness: `tools/eval_stanley_parser.py` (single process, pure Python). It runs his `parse(instruction, parts, tray_xy)`
  on exactly the scenes `tools/eval_instruction.py` builds (same per-file seed and draw order, `near:` items on 3 scenes)
  and converts his goals to (part, seat, on, pose). Scoring is the harness' own: set equality of goals, plus part order
  where the label is ordered (`o`). Our parser (`policy/instruction.py`) runs on the same scenes in the same loop.
* Raw data: `docs/stanley_parser_results/stanley_parser_results.json` (every item: expected, his, ours, class),
  `docs/stanley_parser_wrong_answers.txt` (every wrong answer of his, instruction / expected / got),
  `docs/stanley_parser_summary.txt`.
* Fixes, ready to apply to `policy/planner/instructions.py`: `docs/stanley_parser_fixes.diff` (one unified diff,
  `patch -p1`), and the same change split by category below (apply in order, or just apply the combined one).
  The patched copy is `tools/stanley_instructions_patched.py`.

## 1. Accuracy (633 scored items = 550 distinct instructions, `near:` ones repeated on 3 scenes)

| set | items | his parser | our parser |
|---|---|---|---|
| paraphrases_dev | 122 | 109 (89.3%) | 122 (100.0%) |
| paraphrases_heldout | 113 | 85 (75.2%) | 112 (99.1%) |
| paraphrases_blind2 | 103 | 86 (83.5%) | 103 (100.0%) |
| paraphrases_blind3 | 113 | 91 (80.5%) | 112 (99.1%) |
| paraphrases_review150_dev | 91 | 61 (67.0%) | 91 (100.0%) |
| paraphrases_review150_heldout | 91 | 65 (71.4%) | 86 (94.5%) |
| **all** | **633** | **497 (78.5%)** | **626 (98.9%)** |

Caveats on reading this table:

* Our parser was developed against dev, heldout, blind2, blind3 and the review150 dev half (fixes were made after
  looking at their failures), so its numbers are optimistic. His parser was written against the public pools only,
  so every set here is novel to him. On the public pools themselves (269 phrasings on real pilot scenes) both
  parsers are 269/269 (`--pools`), so the public pools are not where the risk is: it is novel phrasing.
* `tests/paraphrases_stanley_fresh.txt` (35 items, written after the fixes below were tuned, so it checks they generalise;
  `--fresh`): his 12/35 (34%), ours 28/35 (80%), his patched copy 35/35. Our 7 misses there are real bugs on our side
  (see section 6).

## 2. Wrong answers by kind: silent vs empty/partial

| class | items | meaning |
|---|---|---|
| empty | 40 | no goals returned (caller can fall back to goal image / ours) |
| partial | 30 | fewer goals than the instruction has (caller cannot tell) |
| **silent** | **66** | at least as many goals as expected, but wrong: looks like a normal full plan |

Of the 66 silent items, 9 have the right goals in the wrong order (ordered tasks), 27 are on labels flagged
questionable below, so **39 silent errors on solid labels** (about 40 distinct instructions overall are silent).
The silent ones are the ones that cost score: the arm executes a confident wrong plan (wrong bolt, extra decoy part moved,
bolt not stood up, washer in the tray instead of on the bolt, order reversed).
Silent-error sources, by count: "nearer/farther" (the parser silently ignores the position phrase, 39), ordering words
(9), negation / decoy (7), M-size notation (3), pose (3), washer stacking (2), plurals (2).

## 3. Questionable labels (not counted as his errors in the "excluding" figures)

Under RULES.md "Instructions" phrasings name parts "by kind, size or position (the smaller bolt, the bolt nearer the
tray)" and hidden tasks "may tell parts apart by size alone". A label is questionable when it needs something the rules
do not promise. Flagged by `QUESTIONABLE` in the harness (78 items, 38 wrong for him):

* **"nearer / nearest / closest to the robot"** (54 items, 17 distinct instructions, 27 of them wrong for him). The only position reference RULES shows is the tray.
  Our harness puts the robot at the origin and his parser has no robot reference at all. If the judges' profile does use
  the robot as reference, he silently picks the wrong bolt (this is the biggest single silent group). Not counted as his
  error, but worth a one-line confirmation of the robot-base frame (the patch takes `robot_xy`, default the origin).
* Out-of-pool vocabulary: "container", "cavity", "screw", "35 mm hole", "28 mm hole" (hole diameters in mm).
* "everything", "both parts", "all the parts": our label lists the kit parts only; the scene also has up to two clutter
  parts, which "everything" arguably includes, and the schema (extra part in a seat scores 0) makes that a bad instruction.

Excluding those, his parser: **457/555 (82.3%)** vs ours 548/555 (98.7%).

Other label notes (not excluded, I checked them against `_parse_goal` / `_check_stacks`): washer-only "over the hole"
is labelled bore_m30 (the only hole an M33 washer fits over: `bolt.diameter < washer.hole < bolt.across_flats`);
"washer on a bolt" labels need that bolt to start standing, which the harness' `with_poses` provides. Decoys are not part of
the label format, so negation items are scored on the goals only (a "do not move X" parse that still moves X would break the
decoy rule in the engine but shows as an extra goal here).

## 4. Failure categories (his parser), with the minimal fix

Counts are scored items (not distinct instructions) among his 136 wrong. Category is the first matching keyword group.

| category | wrong | silent | example (instruction -> he returns) |
|---|---|---|---|
| nearer / farther / position | 42 | 39 | "Put the bolt that is nearest the tray in the tray." -> M24 bolt (ignores "that is", reference `robot`, "farther") |
| plurals / lists / quantifiers | 24 | 2 | "Put all the nuts in their matching hex pockets." -> 2 of 3 nuts ("all the" is not a quantifier; "the nuts" = two) |
| ordering words | 18 | 9 | "Put the nut in its pocket after you put the smaller bolt in its hole." -> nut first |
| washer / stacking | 18 | 2 | "Put the washer on the bolt." / "Hang ..." / "slide it down the bolt" -> nothing; "over the bolt nearer the tray" -> washer in the tray |
| synonyms / vocabulary | 14 | 1 | "Put the small bolt in the tray." -> nothing ("small", "little", "lesser", "large", "big", bare "Nut into its pocket") |
| negation / decoys | 9 | 7 | "Insert only the smaller bolt into its hole; do not touch the larger bolt." -> both bolts; "carry the bolt across and leave it in the tray" -> nothing |
| M-size notation | 8 | 3 | "Put the nut labelled M30 in its matching pocket." -> the M36 nut; "Insert the M24x70 bolt" -> nothing |
| pose (stand / upend) | 3 | 3 | "Upend the bolt in the tray." -> bolt without `pose: standing`; "put the smaller bolt in the tray and stand the larger one upright" -> both stood |

Also seen: "socket" for a nut maps to a bolt hole, so the nut is dropped ("press the bigger nut into its hex socket"); "pocket"
for a bolt likewise; `leave` anywhere cuts the whole rest of the instruction (the "leave it in the tray" bug above);
the global "stand/upright" regex stands every bolt that goes to the tray.

Below, one unified diff per category against `policy/planner/instructions.py` at 89e960d. They apply in order
(each is against the previous result; `patch -p1` sequence checked, final file == `tools/stanley_instructions_patched.py`).
The last diff, "stacking, pose and follow-ups", also carries small corrections to earlier categories found while
re-running (e.g. "after that" must not be read as "A after B"; "the bolt that is not the longer one"; "the largest of the nuts").
Accuracy after each step on the 633 items + 35 fresh (his parser):

| after | 633-item accuracy | fresh 35 |
|---|---|---|
| original | 497 (78.5%) | 12 |
| 1 negation | 506 (79.9%) | 13 |
| 2 plurals/lists | 528 (83.4%) | 17 |
| 3 M-size | 540 (85.3%) | 20 |
| 4 vocabulary | 567 (89.6%) | 25 |
| 5 position | 606 (95.7%) | 28 |
| 6 ordering | 612 (96.7%) | 30 |
| 7 stacking/pose/follow-ups | 633 (100.0%) | 35 |

(After step 7 the patched parser gets every item of the six sets and the fresh set. The six sets were used to write the fixes, so treat 100% there as "fixes work", not as a held-out score; the fresh set is the generalisation check.)

### 1. Negation / decoys / the 'leave' bug

A parse split at the first 'leave'/'without', so 'leave it in the tray' returned nothing, and 'do not touch X', 'avoid X', 'ignore X', 'but not X', 'X stays put' were not recognised (X was moved: silent). Now the negated clause is dropped, not the rest of the text.

```diff
--- a/policy/planner/instructions.py
+++ b/policy/planner/instructions.py
@@ -98,6 +98,23 @@
     t = sub(r"\b(?:through (?:the washer|it)|so (?:that )?its head rests on the washer|onto the washer|on the washer)\b",
             "through_washer", {}, t)
     return t, out
+
+
+_NEG_TAIL = re.compile(
+    r"\b(?:do not|don't|never|avoid|ignore|leave(?! (?:it|them|that|this)\b)|leaving|without|keep(?:ing)? the|"
+    r"but not|except)\b[^.;]*")
+_NEG_CLAUSE = re.compile(r"[^.;]*\b(?:stays? put|stays? where|untouched|left alone|remains? (?:where|in place))\b[^.;]*")
+_OPPOSITE = {"larger": "smaller", "longer": "shorter", "bigger": "smaller", "wider": "narrower", "thicker": "thinner",
+             "smaller": "larger", "shorter": "longer", "thinner": "thicker"}
+
+
+def _drop_negated(t: str) -> str:
+    """Parts the instruction says to leave alone are not goals: drop "do not touch ...", "avoid ...", "but not ...",
+    "... stay put" up to the end of the clause (the old split dropped everything after "leave", even "leave it in the tray")."""
+    t = re.sub(r"\bthe (bolt|nut|washer) that (?:is not|isn't) the (larger|longer|bigger|wider|thicker|smaller|shorter|thinner)"
+               r"(?: one)?", lambda m: f"the {_OPPOSITE[m.group(2)]} {m.group(1)}", t)
+    t = _NEG_CLAUSE.sub(" ", t)
+    return _NEG_TAIL.sub(" ", t)
 
 
 def _mentions(text: str) -> list[_Mention]:
@@ -109,8 +126,7 @@
         kinds = re.findall(r"\b(bolt|nut|washer)s?\b", t[:m.start()])
         return f"the {m.group(1)} {kinds[-1]}" if kinds else m.group(0)
     t = re.sub(r"\bthe (\S+) one\b", _one, t)
-    # Anything after "leave"/"without" describes parts to leave alone.
-    t = re.split(r"\b(?:leave|leaving|without|keep(?:ing)? the)\b", t)[0]
+    t = _drop_negated(t)
     t, specials = _special_seats(t)
     ms: list[_Mention] = []
     for m in _PART_RE.finditer(t):
```

### 2. Plurals, lists, quantifiers, generic nouns

'all the nuts' / 'each of the nuts' were not quantifiers (matched 'the nuts' = 2 of 3); 'the bolts' means every bolt; 'the M16, M24 and M30 bolts' and 'the smallest and the largest bolt(s)' are lists; 'both parts' / 'everything' mean every main part.

```diff
--- a/policy/planner/instructions.py
+++ b/policy/planner/instructions.py
@@ -51,12 +51,14 @@
     "wider": "max", "widest": "max", "thicker": "max",
     "medium-sized": "mid", "middle-sized": "mid", "medium": "mid", "middle": "mid", "mid-sized": "mid",
 }
-_QUANT = r"(?:both|all three|all two|all|each|every|the two|the three|the|a|one)"
+_QUANT = (r"(?:both|all three|all two|all of the|all the|all|each of the|each|every one of the|every|the two|the three|"
+          r"the|a|one|whichever|any)")
+_GENERIC = ("part", "piece", "item")  # "both parts", "all the parts": every main part, whatever its kind
 _ADJ = r"(?:(?:" + "|".join(sorted(map(re.escape, _SIZE_WORDS), key=len, reverse=True)) + r"|m\d\d|other|remaining)\s+)?"
 _PART_RE = re.compile(
     r"\b(?P<q>" + _QUANT + r")\s+" + r"(?P<adj>" + _ADJ + r")"
     r"(?P<of>of the (?:two|three)\s+)?(?:(?P<adj2>" + _ADJ + r"))?"
-    r"(?P<kind>bolt|nut|washer)(?P<pl>s)?\b"
+    r"(?P<kind>bolt|nut|washer|part|piece|item)(?P<pl>s)?\b"
     r"(?P<pos>\s+(?:nearer|nearest|closer to|closest to|next to)\s+the\s+tray)?")
 _SEAT_RE = re.compile(r"\b(?P<seat>tray|bin|holes?|bores?|openings?|sockets?|pockets?|recess(?:es)?|slots?)\b")
 
@@ -108,6 +110,18 @@
              "smaller": "larger", "shorter": "longer", "thinner": "thicker"}
 
 
+_LIST_WORDS = "|".join(w for w, r in _SIZE_WORDS.items() if r != "mid")
+
+
+def _expand_lists(t: str) -> str:
+    """"the M16, M24 and M30 bolts" / "the smallest and the largest bolt(s)" -> one noun phrase per part."""
+    def sizes(m: re.Match) -> str:
+        return " and ".join(f"the {s} {m.group('k')}" for s in re.findall(r"m\d\d", m.group(0)))
+    t = re.sub(r"\b(?:m\d\d(?:x\d+)?)(?:,? (?:and )?m\d\d(?:x\d+)?)+\s+(?P<k>bolt|nut|washer)s\b", sizes, t)
+    return re.sub(r"\b(?:the )?(" + _LIST_WORDS + r") and (?:the )?(" + _LIST_WORDS + r") (bolt|nut|washer)s?\b",
+                  r"the \1 \3 and the \2 \3", t)
+
+
 def _drop_negated(t: str) -> str:
     """Parts the instruction says to leave alone are not goals: drop "do not touch ...", "avoid ...", "but not ...",
     "... stay put" up to the end of the clause (the old split dropped everything after "leave", even "leave it in the tray")."""
@@ -126,7 +140,7 @@
         kinds = re.findall(r"\b(bolt|nut|washer)s?\b", t[:m.start()])
         return f"the {m.group(1)} {kinds[-1]}" if kinds else m.group(0)
     t = re.sub(r"\bthe (\S+) one\b", _one, t)
-    t = _drop_negated(t)
+    t = _drop_negated(_expand_lists(re.sub(r"\beverything(?: on the table)?\b", "all the parts", t)))
     t, specials = _special_seats(t)
     ms: list[_Mention] = []
     for m in _PART_RE.finditer(t):
@@ -151,10 +165,13 @@
 
 def _select(m: _Mention, parts: list[ScenePart], used: set[str], tray_xy) -> list[ScenePart]:
     kind = m.data["kind"]
-    cands = [p for p in parts if p.kind == kind and p.size in MAIN_SIZES[kind]]
+    if kind in _GENERIC:
+        cands = [p for p in parts if p.size in MAIN_SIZES[p.kind]]
+    else:
+        cands = [p for p in parts if p.kind == kind and p.size in MAIN_SIZES[kind]]
+        if not cands:
+            cands = [p for p in parts if p.kind == kind]
     if not cands:
-        cands = [p for p in parts if p.kind == kind]
-    if not cands:
         return []
     cands.sort(key=lambda p: p.size)
     q, adj = m.data["q"], m.data["adj"]
@@ -163,10 +180,10 @@
         count = 2
     elif q in ("all three", "the three"):
         count = 3
-    elif q in ("all", "each", "every"):
+    elif q.split()[0] in ("all", "each", "every"):
         count = len(cands)
     elif m.data["plural"]:
-        count = 2
+        count = 2 if adj else len(cands)  # "the bolts" is every bolt; "the smaller bolts" stays two
     count = min(count, len(cands))
     if m.data["near_tray"]:
         cands.sort(key=lambda p: math.hypot(p.xy[0] - tray_xy[0], p.xy[1] - tray_xy[1]))
```

### 3. M-size notation

'M24x70', 'the nut labelled/marked/sized M30', 'over the M30 hole', '35 mm hole', 'the hole sized for the M30 bolt'.

```diff
--- a/policy/planner/instructions.py
+++ b/policy/planner/instructions.py
@@ -75,13 +75,20 @@
     embedded part words as parts to move."""
     out: list[_Mention] = []
 
-    def sub(pattern: str, kind: str, data: dict, text: str) -> str:
+    def sub(pattern: str, kind: str, data, text: str) -> str:
         def repl(m: re.Match) -> str:
             token = f" §{len(out)}§ "
-            out.append(_Mention(-1, "seat", kind, dict(data)))
+            out.append(_Mention(-1, "seat", kind, dict(data(m) if callable(data) else data)))
             return token
         return re.sub(pattern, repl, text)
 
+    # "over the M30 hole" / "the 35 mm hole" / "the hole sized for the M30 bolt": the hole by its metric size.
+    mm = {"20": 16, "28": 24, "35": 30}
+    t = sub(r"\b(?:over|on top of|across|onto|on|above)\s+the (?:m(\d\d)|(20|28|35) ?mm) hole(?: on the fixture)?",
+            "washer_hole", lambda m: {"hole": int(m.group(1)) if m.group(1) else mm[m.group(2)]}, t)
+    t = sub(r"\b(?:over|on top of|across|onto|on|above)\s+the hole (?:sized |made )?(?:for|that fits|that takes|matching) "
+            r"the m(\d\d) bolt", "washer_hole", lambda m: {"hole": int(m.group(1))}, t)
+
     # "cover <hole> with the washer" -> "put the washer over <hole>"
     t = re.sub(r"\bcover (the [^,.]*?holes?(?: on the fixture)?) with the washer", r"put the washer over \1", t)
     big_hole = (r"(?:(?:the )?(?:largest|biggest|widest|big|large|wide)(?:st)? hole(?: on the fixture)?|"
@@ -113,6 +120,13 @@
 _LIST_WORDS = "|".join(w for w, r in _SIZE_WORDS.items() if r != "mid")
 
 
+def _norm_sizes(t: str) -> str:
+    """"M24x70" -> "m24"; "the nut labelled M30" / "the bolt marked M24" / "the nut sized M30" -> "the m30 nut"."""
+    t = re.sub(r"\bm(\d\d)x\d+\b", r"m\1", t)
+    return re.sub(r"\b(bolt|nut|washer)s?\s+(?:that is |which is )?(?:labell?ed|marked|sized|stamped|numbered|called|named|rated)"
+                  r"\s+(m\d\d)\b", r"\2 \1", t)
+
+
 def _expand_lists(t: str) -> str:
     """"the M16, M24 and M30 bolts" / "the smallest and the largest bolt(s)" -> one noun phrase per part."""
     def sizes(m: re.Match) -> str:
@@ -140,6 +154,7 @@
         kinds = re.findall(r"\b(bolt|nut|washer)s?\b", t[:m.start()])
         return f"the {m.group(1)} {kinds[-1]}" if kinds else m.group(0)
     t = re.sub(r"\bthe (\S+) one\b", _one, t)
+    t = _norm_sizes(t)
     t = _drop_negated(_expand_lists(re.sub(r"\beverything(?: on the table)?\b", "all the parts", t)))
     t, specials = _special_seats(t)
     ms: list[_Mention] = []
@@ -261,6 +276,8 @@
                     size = bolt.size if bolt is not None else 30
                 elif m.data.get("hole") == "max":
                     size = 30
+                else:
+                    size = m.data["hole"]  # metric size named in the text
                 g = Goal(p.name, f"bore_m{size}")
                 washer_goal = g
             elif m.text == "washer_on_bolt":
```

### 4. Vocabulary: size adjectives, kinds, seats, bare noun phrases

small/little/lesser/large/big, 'next nut', 'medium sized', screw, hex nut, container, cavity, 'matching place' / 'where it fits'; a bare 'Nut into its pocket, smaller bolt into its hole' (no determiner); and the seat word no longer decides the kind: 'socket'/'hole' for a nut gives its hex pocket, 'pocket' for a bolt its bore, and a plain 'washer on the hole' is the M30 hole.

```diff
--- a/policy/planner/instructions.py
+++ b/policy/planner/instructions.py
@@ -49,24 +49,32 @@
     "smaller": "min", "smallest": "min", "shorter": "min", "shortest": "min", "thinner": "min",
     "larger": "max", "largest": "max", "bigger": "max", "biggest": "max", "longer": "max", "longest": "max",
     "wider": "max", "widest": "max", "thicker": "max",
+    "small": "min", "little": "min", "lesser": "min", "tiny": "min", "large": "max", "big": "max",
     "medium-sized": "mid", "middle-sized": "mid", "medium": "mid", "middle": "mid", "mid-sized": "mid",
 }
 _QUANT = (r"(?:both|all three|all two|all of the|all the|all|each of the|each|every one of the|every|the two|the three|"
           r"the|a|one|whichever|any)")
 _GENERIC = ("part", "piece", "item")  # "both parts", "all the parts": every main part, whatever its kind
-_ADJ = r"(?:(?:" + "|".join(sorted(map(re.escape, _SIZE_WORDS), key=len, reverse=True)) + r"|m\d\d|other|remaining)\s+)?"
+_ADJ = r"(?:(?:" + "|".join(sorted(map(re.escape, _SIZE_WORDS), key=len, reverse=True)) + r"|m\d\d|other|remaining|next)\s+)?"
 _PART_RE = re.compile(
-    r"\b(?P<q>" + _QUANT + r")\s+" + r"(?P<adj>" + _ADJ + r")"
+    r"(?:\b(?P<q>" + _QUANT + r")\s+)?" + r"(?P<adj>" + _ADJ + r")"
     r"(?P<of>of the (?:two|three)\s+)?(?:(?P<adj2>" + _ADJ + r"))?"
     r"(?P<kind>bolt|nut|washer|part|piece|item)(?P<pl>s)?\b"
     r"(?P<pos>\s+(?:nearer|nearest|closer to|closest to|next to)\s+the\s+tray)?")
-_SEAT_RE = re.compile(r"\b(?P<seat>tray|bin|holes?|bores?|openings?|sockets?|pockets?|recess(?:es)?|slots?)\b")
+_SEAT_RE = re.compile(r"\b(?P<seat>tray|bin|containers?|holes?|bores?|openings?|sockets?|pockets?|cavit(?:y|ies)|"
+                      r"recess(?:es)?|slots?)\b")
+# "its matching place", "where it fits": the seat that fits the part, whichever kind of seat that is
+_MATCH_SEAT = (r"(?:(?:matching|own|right|proper|correct|respective) (?:seats?|places?|spots?)|"
+               r"(?:places?|spots?|seats?) (?:that|which) (?:match(?:es)?|fit(?:s)?|suit(?:s)?)(?: its size| their size)?|"
+               r"where (?:it|they) (?:fits?|belongs?|belong|go(?:es)?))")
 
 
 def _norm(text: str) -> str:
     t = " " + text.lower().replace("’", "'").replace("-", "-") + " "
     t = re.sub(r"\s+", " ", t)
-    return t
+    t = re.sub(r"\b(medium|middle|mid) sized\b", r"\1-sized", t)
+    t = re.sub(r"\bscrew(s?)\b", r"bolt\1", t)
+    return re.sub(r"\bhex(?:agonal)? (nut|bolt)", r"\1", t)
 
 
 def _special_seats(t: str) -> tuple[str, list[_Mention]]:
@@ -102,6 +110,7 @@
     standing = (r"(?:the (?:standing|upright) bolt(?:'s shank)?|the bolt (?:that is )?standing(?: on its head)?|"
                 r"the bolt(?:'s shank)? standing on its head)(?:,? around its shank)?")
     t = sub(r"\b(?:over|onto|on|around|down)\s+" + standing, "washer_on_bolt", {}, t)
+    t = sub(r"\b" + _MATCH_SEAT + r"\b", "match", {}, t)
     t = sub(r"\b(?:over|onto|on to|around|down over)\s+the\s+(?:upright\s+|standing\s+)?bolt(?:'s shank)?\b(?!'s)",
             "washer_on_bolt", {}, t)
     t = sub(r"\b(?:through (?:the washer|it)|so (?:that )?its head rests on the washer|onto the washer|on the washer)\b",
@@ -160,7 +169,7 @@
     ms: list[_Mention] = []
     for m in _PART_RE.finditer(t):
         ms.append(_Mention(m.start(), "part", m.group(0), {
-            "q": m.group("q"), "adj": (m.group("adj") or m.group("adj2") or "").strip(),
+            "q": m.group("q") or "a", "adj": (m.group("adj") or m.group("adj2") or "").strip(),
             "kind": m.group("kind"), "plural": bool(m.group("pl")) and not m.group("of"),
             "near_tray": bool(m.group("pos"))}))
     near_spans = [(m.start("pos"), m.end("pos")) for m in _PART_RE.finditer(t) if m.group("pos")]
@@ -168,7 +177,7 @@
         if any(a <= m.start() < b for a, b in near_spans):
             continue  # "the bolt nearer the tray": a position, not a seat
         word = m.group("seat")
-        seat = ("tray" if word in ("tray", "bin") else
+        seat = ("tray" if word.startswith(("tray", "bin", "container")) else
                 "hole" if word.startswith(("hole", "bore", "opening", "socket")) else "pocket")
         ms.append(_Mention(m.start(), "seat", seat))
     for m in re.finditer(r"§(\d+)§", t):
@@ -213,7 +222,7 @@
         return cands[-count:]
     if rule == "mid":
         return [cands[len(cands) // 2]]
-    if adj in ("other", "remaining"):
+    if adj in ("other", "remaining", "next"):
         rest = [p for p in cands if p.name not in used]
         return rest[:count]
     if count >= len(cands):
@@ -257,14 +266,16 @@
         for p in targets:
             if m.text == "tray":
                 g = Goal(p.name, "tray")
-            elif m.text == "hole":
-                if p.kind != "bolt":
+            elif m.text in ("hole", "pocket", "match"):
+                # the seat that fits the part, whatever the instruction calls it ("socket" for a nut, "pocket" for a bolt)
+                if p.kind == "bolt":
+                    g = Goal(p.name, f"bore_m{p.size}")
+                elif p.kind == "nut":
+                    g = Goal(p.name, f"hex_m{p.size}")
+                elif p.kind == "washer" and m.text == "hole":  # "put the washer on the hole": the M30 hole
+                    g = washer_goal = Goal(p.name, "bore_m30")
+                else:
                     continue
-                g = Goal(p.name, f"bore_m{p.size}")
-            elif m.text == "pocket":
-                if p.kind != "nut":
-                    continue
-                g = Goal(p.name, f"hex_m{p.size}")
             elif m.text == "washer_hole":
                 if p.kind != "washer":
                     continue
@@ -297,8 +308,9 @@
     # "Put the washer in the tray, then the bolt": a trailing part takes the last seat named.
     if pending and last_seat is not None:
         for p in pending:
-            seat = {"tray": "tray", "hole": f"bore_m{p.size}" if p.kind == "bolt" else "",
-                    "pocket": f"hex_m{p.size}" if p.kind == "nut" else ""}.get(last_seat, "")
+            seat = ("tray" if last_seat == "tray" else
+                    f"bore_m{p.size}" if p.kind == "bolt" and last_seat in ("hole", "pocket", "match") else
+                    f"hex_m{p.size}" if p.kind == "nut" and last_seat in ("hole", "pocket", "match") else "")
             if seat and not any(g.part == p.name for g in goals):
                 goals.append(Goal(p.name, seat))
     # "Stand the bolt on its head in the tray" / "upright in the tray": the tray goal asks for it standing.
```

### 5. Position: nearer / nearest / closer / farther, tray or robot

The position phrase only matched 'nearer|nearest|closer to|closest to|next to the tray' glued to the noun, so 'the bolt that is nearest the tray', 'whichever bolt is closer to the tray', 'farther from the tray', 'nearer the robot' all fell through to 'the largest bolt' (silent). Adds 'farther', the robot reference (new keyword argument robot_xy, default the origin: check that your caller's frame has the robot base there, or pass it) and 'that is/sits'.

```diff
--- a/policy/planner/instructions.py
+++ b/policy/planner/instructions.py
@@ -60,7 +60,9 @@
     r"(?:\b(?P<q>" + _QUANT + r")\s+)?" + r"(?P<adj>" + _ADJ + r")"
     r"(?P<of>of the (?:two|three)\s+)?(?:(?P<adj2>" + _ADJ + r"))?"
     r"(?P<kind>bolt|nut|washer|part|piece|item)(?P<pl>s)?\b"
-    r"(?P<pos>\s+(?:nearer|nearest|closer to|closest to|next to)\s+the\s+tray)?")
+    r"(?P<pos>\s+(?:(?:that|which)\s+)?(?:(?:is|sits|lies|stands)\s+)?"
+    r"(?P<dir>nearer|nearest|closer|closest|next|farther|farthest|further|furthest)\s+(?:to\s+|from\s+)?the\s+"
+    r"(?P<ref>tray|robot))?")
 _SEAT_RE = re.compile(r"\b(?P<seat>tray|bin|containers?|holes?|bores?|openings?|sockets?|pockets?|cavit(?:y|ies)|"
                       r"recess(?:es)?|slots?)\b")
 # "its matching place", "where it fits": the seat that fits the part, whichever kind of seat that is
@@ -171,7 +173,7 @@
         ms.append(_Mention(m.start(), "part", m.group(0), {
             "q": m.group("q") or "a", "adj": (m.group("adj") or m.group("adj2") or "").strip(),
             "kind": m.group("kind"), "plural": bool(m.group("pl")) and not m.group("of"),
-            "near_tray": bool(m.group("pos"))}))
+            "near": (m.group("dir"), m.group("ref")) if m.group("pos") else None}))
     near_spans = [(m.start("pos"), m.end("pos")) for m in _PART_RE.finditer(t) if m.group("pos")]
     for m in _SEAT_RE.finditer(t):
         if any(a <= m.start() < b for a, b in near_spans):
@@ -187,7 +189,7 @@
     return ms
 
 
-def _select(m: _Mention, parts: list[ScenePart], used: set[str], tray_xy) -> list[ScenePart]:
+def _select(m: _Mention, parts: list[ScenePart], used: set[str], tray_xy, robot_xy=(0.0, 0.0)) -> list[ScenePart]:
     kind = m.data["kind"]
     if kind in _GENERIC:
         cands = [p for p in parts if p.size in MAIN_SIZES[p.kind]]
@@ -209,8 +211,10 @@
     elif m.data["plural"]:
         count = 2 if adj else len(cands)  # "the bolts" is every bolt; "the smaller bolts" stays two
     count = min(count, len(cands))
-    if m.data["near_tray"]:
-        cands.sort(key=lambda p: math.hypot(p.xy[0] - tray_xy[0], p.xy[1] - tray_xy[1]))
+    if m.data["near"]:  # "the bolt nearer the tray / the robot", "whichever bolt is farther from the tray"
+        way, ref = m.data["near"]
+        x0, y0 = tray_xy if ref == "tray" else robot_xy
+        cands.sort(key=lambda p: math.hypot(p.xy[0] - x0, p.xy[1] - y0), reverse=way.startswith(("far", "furth")))
         return cands[:count]
     if adj.startswith("m") and adj[1:].isdigit():
         exact = [p for p in cands if p.size == int(adj[1:])]
@@ -232,7 +236,7 @@
     return rest[-count:]
 
 
-def parse(instruction: str, parts: list[ScenePart], tray_xy=(0.0, 0.0)) -> list[Goal]:
+def parse(instruction: str, parts: list[ScenePart], tray_xy=(0.0, 0.0), robot_xy=(0.0, 0.0)) -> list[Goal]:
     ms = _mentions(instruction)
     by_name = {p.name: p for p in parts}
     goals: list[Goal] = []
@@ -243,7 +247,7 @@
     last_seat: str | None = None
     for m in ms:
         if m.kind == "part":
-            sel = _select(m, parts, used, tray_xy)
+            sel = _select(m, parts, used, tray_xy, robot_xy)
             pending += [p for p in sel if p not in pending]
             continue
         targets = pending or last  # "... and place it in the tray"
```

### 6. Ordering words

The goals run in text order, so 'A after B', 'A once B', 'before B, A', 'A; start with B' were executed backwards (silent). Clauses are put in execution order first; 'largest first / smallest last / from largest to smallest' reverses a multi-part list.

```diff
--- a/policy/planner/instructions.py
+++ b/policy/planner/instructions.py
@@ -145,6 +145,18 @@
     t = re.sub(r"\b(?:m\d\d(?:x\d+)?)(?:,? (?:and )?m\d\d(?:x\d+)?)+\s+(?P<k>bolt|nut|washer)s\b", sizes, t)
     return re.sub(r"\b(?:the )?(" + _LIST_WORDS + r") and (?:the )?(" + _LIST_WORDS + r") (bolt|nut|washer)s?\b",
                   r"the \1 \3 and the \2 \3", t)
+
+
+_DESC = re.compile(r"\b(?:largest|biggest|longest|larger|bigger|longer) first\b|\b(?:smallest|shortest|smaller|shorter) last\b|"
+                   r"\b(?:largest|biggest|longest) to (?:smallest|shortest)\b|\bdescending\b")
+
+
+def _reorder(t: str) -> str:
+    """The goals run in the order the text lists them, so put the clauses in execution order first:
+    "A after B" / "A once B" -> "B, then A"; "before B, A" -> "A, then B"; "A; start with B" -> "B, then A"."""
+    t = re.sub(r"^\s*before (?:you |i )?(.+?),\s*(.+?)\s*$", r" \2, then \1 ", t)
+    t = re.sub(r"^\s*(?!after\b)(.+?),?\s+\b(?:after|once|as soon as)\b\s+(.+?)\s*$", r" \2, then \1 ", t)
+    return re.sub(r"^\s*(.+?)[;,.]\s*(?:and )?(?:start|begin)(?:ning)? with (.+?)\s*$", r" \2, then \1 ", t)
 
 
 def _drop_negated(t: str) -> str:
@@ -167,6 +179,7 @@
     t = re.sub(r"\bthe (\S+) one\b", _one, t)
     t = _norm_sizes(t)
     t = _drop_negated(_expand_lists(re.sub(r"\beverything(?: on the table)?\b", "all the parts", t)))
+    t = _reorder(t)
     t, specials = _special_seats(t)
     ms: list[_Mention] = []
     for m in _PART_RE.finditer(t):
@@ -238,6 +251,7 @@
 
 def parse(instruction: str, parts: list[ScenePart], tray_xy=(0.0, 0.0), robot_xy=(0.0, 0.0)) -> list[Goal]:
     ms = _mentions(instruction)
+    desc = bool(_DESC.search(_norm(instruction)))
     by_name = {p.name: p for p in parts}
     goals: list[Goal] = []
     used: set[str] = set()
@@ -248,6 +262,8 @@
     for m in ms:
         if m.kind == "part":
             sel = _select(m, parts, used, tray_xy, robot_xy)
+            if desc and len(sel) > 1:  # "all three bolts, the largest first"
+                sel = sel[::-1]
             pending += [p for p in sel if p not in pending]
             continue
         targets = pending or last  # "... and place it in the tray"
```

### 7. Washer stacking, pose, and follow-ups

'on/down/along the bolt' (was only over/onto/around), the bolt picked by size or position ('onto the larger bolt', 'over the bolt nearer the tray'), 'put the washer on it' after a stood-up bolt, 'through its centre'; pose: upend/invert/on end, and with several bolts going to the tray only the bolt whose own clause says stand is stood; plus the follow-up corrections listed above.

```diff
--- a/policy/planner/instructions.py
+++ b/policy/planner/instructions.py
@@ -58,10 +58,10 @@
 _ADJ = r"(?:(?:" + "|".join(sorted(map(re.escape, _SIZE_WORDS), key=len, reverse=True)) + r"|m\d\d|other|remaining|next)\s+)?"
 _PART_RE = re.compile(
     r"(?:\b(?P<q>" + _QUANT + r")\s+)?" + r"(?P<adj>" + _ADJ + r")"
-    r"(?P<of>of the (?:two|three)\s+)?(?:(?P<adj2>" + _ADJ + r"))?"
+    r"(?P<of>of the (?:(?:two|three)\s+)?)?(?:(?P<adj2>" + _ADJ + r"))?"
     r"(?P<kind>bolt|nut|washer|part|piece|item)(?P<pl>s)?\b"
     r"(?P<pos>\s+(?:(?:that|which)\s+)?(?:(?:is|sits|lies|stands)\s+)?"
-    r"(?P<dir>nearer|nearest|closer|closest|next|farther|farthest|further|furthest)\s+(?:to\s+|from\s+)?the\s+"
+    r"(?P<dir>nearer|nearest|closer|closest|next|farther|farthest|further|furthest)\s+(?:away\s+)?(?:to\s+|from\s+)?the\s+"
     r"(?P<ref>tray|robot))?")
 _SEAT_RE = re.compile(r"\b(?P<seat>tray|bin|containers?|holes?|bores?|openings?|sockets?|pockets?|cavit(?:y|ies)|"
                       r"recess(?:es)?|slots?)\b")
@@ -113,9 +113,15 @@
                 r"the bolt(?:'s shank)? standing on its head)(?:,? around its shank)?")
     t = sub(r"\b(?:over|onto|on|around|down)\s+" + standing, "washer_on_bolt", {}, t)
     t = sub(r"\b" + _MATCH_SEAT + r"\b", "match", {}, t)
-    t = sub(r"\b(?:over|onto|on to|around|down over)\s+the\s+(?:upright\s+|standing\s+)?bolt(?:'s shank)?\b(?!'s)",
+    # "onto the larger bolt", "over the bolt nearer the tray": the bolt is picked like any other part mention
+    t = sub(r"\b(?:over|onto|on to|on|around|down over|down)\s+(?P<np>the (?:(?:" + "|".join(_SIZE_WORDS) + r"|m\d\d)\s+)?bolt"
+            r"(?:\s+(?:(?:that|which)\s+)?(?:(?:is|sits|lies)\s+)?(?:nearer|nearest|closer|closest|farther|farthest|further|"
+            r"furthest)\s+(?:away\s+)?(?:to\s+|from\s+)?the\s+(?:tray|robot))?)(?!'s)", "washer_on_bolt",
+            lambda m: {"np": m.group("np")}, t)
+    t = sub(r"\b(?:over|onto|on to|on|around|down over|down)\s+the\s+(?:upright\s+|standing\s+)?bolt(?:'s shank)?\b(?!'s)",
             "washer_on_bolt", {}, t)
-    t = sub(r"\b(?:through (?:the washer|it)|so (?:that )?its head rests on the washer|onto the washer|on the washer)\b",
+    t = sub(r"\b(?:onto|on to|on|over) (?:it|top of it)\b", "washer_on_bolt", {}, t)  # "stand the bolt ..., put the washer on it"
+    t = sub(r"\b(?:through (?:the washer|it|its (?:centre|center|middle|hole))|so (?:that )?its head rests on the washer|onto the washer|on the washer)\b",
             "through_washer", {}, t)
     return t, out
 
@@ -134,6 +140,8 @@
 def _norm_sizes(t: str) -> str:
     """"M24x70" -> "m24"; "the nut labelled M30" / "the bolt marked M24" / "the nut sized M30" -> "the m30 nut"."""
     t = re.sub(r"\bm(\d\d)x\d+\b", r"m\1", t)
+    t = re.sub(r"\b(bolt|nut|washer)s? (?:with|of) the (" + "|".join(_SIZE_WORDS) + r") (?:size|diameter|length)\b",
+               r"\2 \1", t)
     return re.sub(r"\b(bolt|nut|washer)s?\s+(?:that is |which is )?(?:labell?ed|marked|sized|stamped|numbered|called|named|rated)"
                   r"\s+(m\d\d)\b", r"\2 \1", t)
 
@@ -147,6 +155,8 @@
                   r"the \1 \3 and the \2 \3", t)
 
 
+_STAND = re.compile(r"\b(standing|stand|stands|upright|upend(?:ed)?|invert(?:ed)?|on its head|head down|on end|"
+                    r"vertical(?:ly)?)\b")
 _DESC = re.compile(r"\b(?:largest|biggest|longest|larger|bigger|longer) first\b|\b(?:smallest|shortest|smaller|shorter) last\b|"
                    r"\b(?:largest|biggest|longest) to (?:smallest|shortest)\b|\bdescending\b")
 
@@ -155,7 +165,7 @@
     """The goals run in the order the text lists them, so put the clauses in execution order first:
     "A after B" / "A once B" -> "B, then A"; "before B, A" -> "A, then B"; "A; start with B" -> "B, then A"."""
     t = re.sub(r"^\s*before (?:you |i )?(.+?),\s*(.+?)\s*$", r" \2, then \1 ", t)
-    t = re.sub(r"^\s*(?!after\b)(.+?),?\s+\b(?:after|once|as soon as)\b\s+(.+?)\s*$", r" \2, then \1 ", t)
+    t = re.sub(r"^\s*(?!after\b)(.+?),?\s+\b(?:after(?! that| this| which)|once|as soon as)\b\s+(.+?)\s*$", r" \2, then \1 ", t)
     return re.sub(r"^\s*(.+?)[;,.]\s*(?:and )?(?:start|begin)(?:ning)? with (.+?)\s*$", r" \2, then \1 ", t)
 
 
@@ -163,12 +173,17 @@
     """Parts the instruction says to leave alone are not goals: drop "do not touch ...", "avoid ...", "but not ...",
     "... stay put" up to the end of the clause (the old split dropped everything after "leave", even "leave it in the tray")."""
     t = re.sub(r"\bthe (bolt|nut|washer) that (?:is not|isn't) the (larger|longer|bigger|wider|thicker|smaller|shorter|thinner)"
-               r"(?: one)?", lambda m: f"the {_OPPOSITE[m.group(2)]} {m.group(1)}", t)
-    t = _NEG_CLAUSE.sub(" ", t)
-    return _NEG_TAIL.sub(" ", t)
+               r"(?: (?:one|bolt|nut|washer))?", lambda m: f"the {_OPPOSITE[m.group(2)]} {m.group(1)}", t)
+    return _NEG_CLAUSE.sub(" ", _NEG_TAIL.sub(" ", t))
 
 
-def _mentions(text: str) -> list[_Mention]:
+def _part_data(m: re.Match) -> dict:
+    return {"q": m.group("q") or "a", "adj": (m.group("adj") or m.group("adj2") or "").strip(),
+            "kind": m.group("kind"), "plural": bool(m.group("pl")) and not m.group("of"),
+            "near": (m.group("dir"), m.group("ref")) if m.group("pos") else None}
+
+
+def _mentions(text: str) -> tuple[list[_Mention], str]:
     t = _norm(text)
     t = re.sub(r"\bthe (bolt|nut) that is neither the \w+ nor the \w+", r"the medium-sized \1", t)
 
@@ -183,10 +198,7 @@
     t, specials = _special_seats(t)
     ms: list[_Mention] = []
     for m in _PART_RE.finditer(t):
-        ms.append(_Mention(m.start(), "part", m.group(0), {
-            "q": m.group("q") or "a", "adj": (m.group("adj") or m.group("adj2") or "").strip(),
-            "kind": m.group("kind"), "plural": bool(m.group("pl")) and not m.group("of"),
-            "near": (m.group("dir"), m.group("ref")) if m.group("pos") else None}))
+        ms.append(_Mention(m.start(), "part", m.group(0), _part_data(m)))
     near_spans = [(m.start("pos"), m.end("pos")) for m in _PART_RE.finditer(t) if m.group("pos")]
     for m in _SEAT_RE.finditer(t):
         if any(a <= m.start() < b for a, b in near_spans):
@@ -199,7 +211,7 @@
         sm = specials[int(m.group(1))]
         ms.append(_Mention(m.start(), "seat", sm.text, sm.data))
     ms.sort(key=lambda x: x.pos)
-    return ms
+    return ms, t
 
 
 def _select(m: _Mention, parts: list[ScenePart], used: set[str], tray_xy, robot_xy=(0.0, 0.0)) -> list[ScenePart]:
@@ -250,7 +262,9 @@
 
 
 def parse(instruction: str, parts: list[ScenePart], tray_xy=(0.0, 0.0), robot_xy=(0.0, 0.0)) -> list[Goal]:
-    ms = _mentions(instruction)
+    ms, t_n = _mentions(instruction)
+    text_n = _norm(instruction)
+    first_pos: dict[str, int] = {}
     desc = bool(_DESC.search(_norm(instruction)))
     by_name = {p.name: p for p in parts}
     goals: list[Goal] = []
@@ -261,9 +275,11 @@
     last_seat: str | None = None
     for m in ms:
         if m.kind == "part":
-            sel = _select(m, parts, used, tray_xy, robot_xy)
+            sel = _select(m, parts, used | {p.name for p in pending}, tray_xy, robot_xy)
             if desc and len(sel) > 1:  # "all three bolts, the largest first"
                 sel = sel[::-1]
+            for p in sel:
+                first_pos.setdefault(p.name, m.pos)
             pending += [p for p in sel if p not in pending]
             continue
         targets = pending or last  # "... and place it in the tray"
@@ -314,7 +330,15 @@
             elif m.text == "washer_on_bolt":
                 if p.kind != "washer":
                     continue
-                bolt = next((q for q in parts if q.kind == "bolt"), None)
+                bolt = None
+                if m.data.get("np"):  # the bolt is named by size or position
+                    pm = _PART_RE.search(m.data["np"])
+                    sel_b = _select(_Mention(0, "part", pm.group(0), _part_data(pm)), parts, set(), tray_xy, robot_xy) if pm else []
+                    bolt = sel_b[0] if sel_b else None
+                if bolt is None:  # else the bolt this instruction stood up in the tray, else any bolt
+                    bolt = next((by_name[x.part] for x in goals if x.pose == "standing" or (x.seat == "tray"
+                                 and by_name[x.part].kind == "bolt" and _STAND.search(text_n))), None)
+                    bolt = bolt or next((q for q in parts if q.kind == "bolt"), None)
                 g = Goal(p.name, "", on=bolt.name if bolt else "")
             else:
                 continue
@@ -334,10 +358,16 @@
             if seat and not any(g.part == p.name for g in goals):
                 goals.append(Goal(p.name, seat))
     # "Stand the bolt on its head in the tray" / "upright in the tray": the tray goal asks for it standing.
-    if re.search(r"\b(standing|stand|upright|on its head|head down|vertical(?:ly)?)\b", _norm(instruction)):
-        for g in goals:
-            if g.seat == "tray" and by_name.get(g.part) is not None and by_name[g.part].kind == "bolt":
-                g.pose = "standing"
+    tray_bolts = [g for g in goals if g.seat == "tray" and by_name.get(g.part) is not None and by_name[g.part].kind == "bolt"]
+    if _STAND.search(text_n):
+        for g in tray_bolts:
+            if len(tray_bolts) > 1:  # several bolts to the tray: only the one whose own clause says "stand"
+                at = first_pos.get(g.part, 0)
+                lo = max([k.end() for k in re.finditer(r"[,;.]| and | then | but ", t_n[:at])] or [0])
+                hi = min([at + k.start() for k in re.finditer(r"[,;.]| and | then | but ", t_n[at:])] or [len(t_n)])
+                if not _STAND.search(t_n[lo:hi]):
+                    continue
+            g.pose = "standing"
     # A bolt standing on a washer: "...stand the bolt in that hole through the washer".
     if washer_goal is not None:
         for g in goals:
```

## 5. Verification of the patch

* `"$PY" tools/eval_stanley_parser.py --parser tools/stanley_instructions_patched.py --fresh`: six sets 633/633, fresh 35/35.
* Public pools on real pilot scenes (`--pools`), original and patched: 269/269 both (no regression on what the judges are known to use).
* The sequential `patch -p1` of the seven diffs reproduces `tools/stanley_instructions_patched.py` byte for byte; `docs/stanley_parser_fixes.diff` applies to 89e960d cleanly.
* Limits: regex growth is brittle (each fix is a keyword list); the negation fix only drops the negated parts, it cannot output decoys (his `Goal` has no decoy field), so a decoy-aware planner still needs the decoy parts passed on; `robot_xy` assumes the origin unless his caller passes it; 'stand' per-clause logic only kicks in with 2+ bolts to the tray. Only the planner file changed; no other module was touched or run.

## 6. Notes for our own parser (found on the way)

On the six sets ours misses 7 items (5 of them the same ordering/"next nut"/"not the longer one"/washer-through-centre style cases his patched
copy now gets right): "Before you seat the nut, insert the bolt into its hole.", "Seat the smallest nut first, then the next nut, then the largest nut",
"Do the bolts first, from smallest to largest, then the nuts ...", "Place the washer flat on top of the largest hole, then push the bolt through its centre.",
"The bolt that is not the longer one ...", and two where his is right and ours is wrong: "First the bolt, then the nut: ..." (ours puts the nut first) and
"Put the washer over the biggest hole and the bolt through it." (ours picks the M16 hole). On the fresh set ours misses "The smaller bolt stays where it is."
(returns the smaller bolt too, silent), "Insert the larger hex nut in its pocket." (returns `nut_m24 -> hex_m36`, an invalid mixed answer), "farther away from the tray"
(wrong bolt), "Before seating the nut, put the bolt in its hole." and "Invert the bolt in the tray." (no standing pose).
