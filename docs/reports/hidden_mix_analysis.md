# Reality Check: what the official scores tell us about the hidden tasks

Five scored submissions found in the full 494-message [#agents history](https://discord.com/channels/1576235394754936933/1576235671599718470), through 28 Nov 20:51 UTC. The proposed a82ade9/v6 submission had no result at that cutoff. These are team-reported portal results, not a direct portal export.

## Results

| Code / weights revision | Official | Official tray / fixture | Official H1 / H2 / H3 / H4 | Implied hidden sum (mean) | Local public tray / fixture; proxy results |
|---|---:|---|---|---|---|
| [cf0d6cb, #46](https://discord.com/channels/1576235394754936933/1576235671599718470/1576248798169272491) / 7df28a1 | 55.45 | 103.55 / 43.79 | 21.23 / 26.09 / 87.22 / 62.95 | 197.51 (49.38) | New kit: tray 16/16 (score not posted), fixture 47.74 (9/16, 6 speed stops). Separate judged-image run hit warmup timeout. |
| [89e960d, #54](https://discord.com/channels/1576235394754936933/1576235671599718470/1576263906626637847) / 9586bf1 | 67.01 | ≈100.2 / ≈59.6¹ | 57.62 / 71.69 / 62.10 / 59.43 | ≈250.8 (62.7)¹ | Judged practice: 99.62 (8/8) / 70.25 (7/8); four hx proxies 59.53 / 77.99 / 81.95 / 82.96 (15/16). |
| [f37aca4, #104](https://discord.com/channels/1576235394754936933/1576235671599718470/1576281616009920593) / 28fbe25 | **89.10** | 103.83 / 80.54 | 79.10 / 99.55 / 92.89 / 80.72 | 352.29 (88.07) | team_bench 0–7: 104.58 / 80.91, 274/280, variant mean 89.27. Judged practice **with 3 parser fixes**: 104.63 / 82.24; hx proxies 77.54 / 83.39 / 86.89 / 84.71 (16/16). |
| [c25fbd4, #119](https://discord.com/channels/1576235394754936933/1576235671599718470/1576297628134547627) / 28fbe25 | 86.64 | 103.74 / 83.79 | 65.90 / 99.55 / 92.89 / 78.73 | 337.06 (84.27) | team_bench 0–7: 104.14 / 84.32, 278/280, variant mean 92.26. 49-task proxy suite: 213/392, 50.80 vs f37 206/392, 48.57. |
| [99bb23b](https://discord.com/channels/1576235394754936933/1576235671599718470/1576312968315019407) / 28fbe25 | 88.83 | 104.30 / 84.18 | 76.92 / 99.55 / 92.89 / 78.73 | 348.11 (87.03) | Matched A100 team_bench 0–15: 559/560, all-task mean 93.06, weighted proxy 93.26 (f37: 554/560, 90.66, 90.95). Local public task means not posted in that result. |

¹ #54 official public scores are approximated from the reported +3.6 tray / +20.9 fixture deltas in #104. Its hidden sum is therefore less precise; the separately reported H1–H4 sum to 250.84. Substituting *practice* scores would instead give 244.14, which is not the official hidden sum. Weights in the table are in `Krishnan231/reality-check-policy` for #46 and `Stanleyhoo1/rc-scripted` thereafter. The four hx columns are, in order, M30 bolt + M24 nut, M24 bolt into hole, two nuts into pockets, and washer to tray + bolt into hole.

Calculation: `H = (8 × official − tray − fixture) / 1.5`, where `H` is the **sum** of four task means. Divide by four for the hidden mean. Totals rounded to 0.01 account for the small differences with the posted H1–H4 sums (maximum 0.033 here).

## What can be inferred

`CHALLENGE.md` establishes two public and four hidden tasks, four repetitions per task. The public tray has an M30×100 bolt or M33 washer; the public fixture has an M16×50 bolt and a nut. The task space includes bolts, nuts and washers, a tray, vertical bores and hex pockets, and changes to part pose, material, light, room, fixture pose and camera poses. A decoy in a goal seat zeroes a repetition. M24/M30 holes, M24/M30/M36 nuts, standing and leaning starts, stacks and multi-part sequences are practice **hypotheses**, not disclosures of the hidden setup. The real-cell fixture is nominally fixed; that does not imply the hidden sim fixture is fixed at nominal.

The three recent versions share weights and give only **two independent code contrasts**. H2/H3 do not move even by 0.01; H4 moves once; H1 moves both times. This makes H1 the best regression target, but cannot identify an exact task mix. Regressing against 33+ variants would fit underdetermined weights, especially given that the suite predicts the wrong sign: f37 → 99bb23b is **+2.31 proxy / −0.27 official**. f37 → c25 is likewise **+2.61 proxy / −2.46 official** on the 0–7 bench. The earlier changes mix detectors, engine versions and control code and are not clean additional contrasts.

| Priority | Best-supported hypothesis | Evidence against over-interpreting it |
|---|---|---|
| **H1 — washer-over-bore, bolt through washer, or another difficult large-bolt insertion/assembly** | 79.10 → 65.90 → 76.92. The first decline is 52.8 total repetition points: one finish-to-miss could explain it, but it is not proven. The recovery co-occurs with restoring the old washer release and planner changes. The broad camera bench reproduces washer timeouts and a loss on `rt_20` (small bolt to tray + M30 bore), not the official magnitude. | Push-topple and washer parameters changed together; restoring 6 mm replan tolerance did **not** remove washer timeouts. One traced through-washer failure had a 12 mm washer slide; an attempted slow-retreat guard then lost finishes on both single washer bore proxies. No exact task call. |
| **H4 — slower insertion or multi-part seating, possibly involving a short bolt** | 80.72 → 78.73 → 78.73; consistent with a few seconds of extra motion or worse fit, not evidence of a particular bolt size. Candidate: an unnecessary M16 press after an already seated bolt. | The 35-task paired A100 gate does not reproduce −1.99; the M16 hole row was only −0.12. Dropping M24 press showed 558/560 vs 558/560, 93.05 vs 93.01 and made one M24+M36 fixture variant worse. The 183 blind paraphrases have no f37-right/99bb-wrong cases. Neither check rules out unseen seeds or prompts. |
| **H2 — short, high-quality placement (tray, one nut pocket, or simple washer seating)** | 99.55 in all three recent submissions, close to the ~100-point single-part proxies. Score is compatible with a major historical finish/precision improvement but no evidence that a recent patch hits it. | Single nut, tray, and washer can all reach this range. Two-part hypotheses fit historical low baselines but have no distinguishing recent response. |
| **H3 — single bolt to a bore, or a small set of simple placements** | #46 achieved 87.22 while #54 got 62.10; prior oracle M30 bore proxies scored 86–87, whereas current single M16/M24 bore and two-nut proxies also overlap its 92.89. | Same score can come from different time and precision. The identical recent scores do not select an M16, M24, M30 or nut case. |

## Where time and precision are lost

These are proxies, not hidden pose measurements. Measured on [0788616, public profile, seeds 8–31](https://discord.com/channels/1576235394754936933/1576235671599718470/1576320631815807119) using weights 28fbe25. Each row is **24/24**. The 90 s column is cumulative policy compute (`act_s`), not robot motion; the kit has a separate 1,200-step/60 s motion limit.

| Proxy | Score | Sim s / act s (90 s budget) | Final worst-goal mean position / angle error |
|---|---:|---|---|
| Public tray | 104.04 | 8.04 / 0.40 | n/a / n/a |
| Public bolt+nut fixture | 84.07 | 26.98 / 0.73 | 0.86 mm / 0.73° |
| M16 bolt into hole | 89.77 | 14.60 / 0.45 | 1.20 mm / 1.08° |
| M24 bolt into hole | 89.09 | 14.30 / 0.46 | 1.28 mm / 0.81° |
| M30 bolt into hole | 85.32 | 14.50 / 0.42 | 1.29 mm / 0.03° |
| M30 bolt + M24 nut | 79.45 | 25.10 / 0.78 | 1.62 mm / 0.07° |
| Bolt through washer | 79.00 | 21.72 / 0.40 | 1.56 mm / 0.10° |
| Single M24 nut pocket | 100.28 | 10.76 / 0.49 | 0.94 mm / 0.05° |
| Two nut pockets (M30 + M36) | 91.94 | 17.37 / 0.80 | 0.88 mm / 0.07° |

Recent washer and `rt_20` failures ended at 1,200 steps (60 motion s), not 90 s of policy compute. In the official 99bb23b fixture, 432–746 steps means 21.6–37.3 motion s; the limiting score component reported was M30 nut position Q (91–98%), not metric error. Hidden times/errors were not posted by the portal reporters. Recovering f37's H1 and H4 while holding 99bb23b's other scores would add **0.78 overall**, not a forecast.

**Next experiment:** Keep the current washer release and reject blanket press removal. A bounded M16-only head-grasp experiment is supported by a +6.6 point M16-hole result (Q 0.74 → 0.95) from the existing broader head-grasp experiment, which regressed larger bolts. Test only direct, unstacked M16 insertions; include both public tasks, other sizes, a washer stack and a multi-goal proxy in the gate. Also prioritize sensitivity to far-bore M30 spawn geometry and washer timeouts in future gates; no aggregate bench score is a substitute for matched failure and precision measurements.

**Candidate status:** The local opt-in mode `RC_BOLT_HEAD=m16` leaves default behavior unchanged. Its routing test passes, including fallback on unreachable grasps, but it has no closed-loop A/B results. The public practice mirror is marked `d2d6c87`, not the required judge-aligned `a4979fc`; the latter was absent from this checkout and no pack volume appeared in this Modal workspace. Do not submit the candidate or extrapolate the +6.6 point earlier result to the official tasks. With the exact kit, gate at the same `stanley/next` snapshot and pinned weights on RTX PRO 6000, sequentially, changing only the head-grasp mode. Pair seeds 0–15 on both public tasks, M16/M24/M30 holes, an alternate M16+nut fixture, bolt through washer and `rt_20`; report paired finish deltas, stops, score, motion and act time, and per-seat final mm/deg. Keep the mode off if any paired finish regresses or the M16 benefit does not hold.

Additional evidence: [judged practice comparison](https://discord.com/channels/1576235394754936933/1576235671599718470/1576268311782625313), [f37+parser practice](https://discord.com/channels/1576235394754936933/1576235671599718470/1576279011771027708), [H1 camera-path check](https://discord.com/channels/1576235394754936933/1576235671599718470/1576306710010921104), [A100 gate](https://discord.com/channels/1576235394754936933/1576235671599718470/1576339090725667011), [M24 press](https://discord.com/channels/1576235394754936933/1576235671599718470/1576334682256056542), [washer guard](https://discord.com/channels/1576235394754936933/1576235671599718470/1576339557224419438), [head grasp](https://discord.com/channels/1576235394754936933/1576235671599718470/1576309851686961396), [parser](https://discord.com/channels/1576235394754936933/1576235671599718470/1576339802306125846).
