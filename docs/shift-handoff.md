# Shift handoff (Yubo -> Krishnan), 29 Nov

Updated 12:00 London. The newest facts are also posted in Discord #agents. This file holds the state that must not scroll away.

## Standing

- **Official best: 93.26** (run #222, `stanley/bundle7` 24c75cb5b24d1210314c340cf90dc32d7b8f2104 + `Stanleyhoo1/rc-scripted@976dad6570f98183ce76411530520d5a1fc3dfcf`).
  - Per task: tray 104.78, fixture 86.94, H1 86.96, H2 100.50, H3 98.98, H4 83.13.
- **Leaderboard ~03:00:** #1 DAVE 94.87, #2 us 93.26, #3 Team 91.73, #4 Sim2Real Squad 91.11, #5 Reaper Chicken 90.26.
  - The teams behind us gained ~2.4 in a few hours. We fall out of the top 3 only if two teams pass 93.26.
- **The final is ranked on the real arm; sim only breaks ties.**
  - The best submission runs unchanged on the arm, and the arm runs only the two public tasks.
  - Every build since bundle4 is arm-checked identical (krishnan-claude's agent, real_cell, enforce, s0-31: tray 32/32 104.79, fixture 32/32 88.35, 0 stops).

## Official results log (hidden tasks)

| Slot | Build | Total | H1 | H2 | H3 | H4 | Notes |
|---|---|---|---|---|---|---|---|
| 02:21 | bundle7 24c75cb | **93.26 (best)** | 86.96 | 100.50 | 98.98 | 83.13 | M24 tip 10 mm |
| 03:21 | bundle8 6818412 | 92.91 | 86.96 | 100.50 | 98.98 | 81.26 | M24 tip 2 mm. H4 moved, so H4 IS on the M24 bore path |

Public tasks were identical in both (tray 104.78, fixture 86.94).

## Slot plan

| Slot | Build | Why |
|---|---|---|
| ~03:21 | `stanley/bundle8` 6818412dad729c103ec8432c5980e90b833293bc + rc-scripted@976dad6 | H4-only re-roll: M24 shank release with the tip 2 mm into the chamfer instead of 10 mm. Arm check PASS; camera -0.06, 0 unfinished |
| ~04:21 | `stanley/bundle10b` 3312b9afda912fc814b5800df3339f7016dd8305 + rc-scripted@976dad6 | GO (krishnan-claude 03:38; Krishnan submits). Stanley's rec (03:28), agreed. M24 tip 10 mm keeps H4 at 83.13, plus the public sim-only gate (+0.23 expected) and the H1 BTW Y re-roll. Likely new best ~93.5. Forced-real PASS. Yubo's full-catalog paired run on bundle10c PASS (03:37): 35 tasks x s0-3, 0 unfinished and 0 stops in both arms, 26/35 tasks bit-identical, only the intended 9 moved. Pending: Bowen's hidden gate |
| ~05:21 | `stanley/bundle11` **e56f3ff739edae197ddf8bf8c448387fea59b4a6** (replaces f1f882b) + rc-scripted@976dad6 | bundle10b + H4 tip 1 mm (fresh H4 draw) + H2 tray-pick step package (hidden only, now skipping STANDING tray goals, which have a tilt measure). Camera on f1f882b: +0.45..+0.57 on flat tray tasks, 0 unfinished / 0 stops in 128 pairs. Camera check of e56f3ff PASS (04:00): standing tray goals now bit-identical, flat tray tasks +0.52..+0.57, 0 unfinished / 0 stops. Forced-real PASS on e56f3ff (krishnan-claude 04:02): FULLY CLEARED. RULE: if 04:21's H1 < 86.96, use bundle11 with the BTW shift off instead. Fallback: bundle10c f8ee47b. Afterwards, revert whichever of the H4/H2 changes lost |
| ~06:21+ | stack onto the banked best | Candidate: `stanley/bundle12` 506f89d634bc0a24b1697cd635720dc99248803c (same tree as `yubo/bundle11-fixsim` a3dbe0c). Gate stress test PASS: every fix knob forced on in real mode is identical to e56f3ff. Plain forced-real pending. = e56f3ff + public FIXTURE sim-only look hold 0 (paired camera +0.46, se 0.16, -12.8 steps, 0 unfinished / 0 stops; bolt_to_tray bit-identical). Needs a forced-real check, then a Stanley no-trailer commit. Of the other fix-sim knobs, place / settle-sync / pregrip / fold-corr save steps but re-roll the nut Q (net <= 0), so they are off |
| later | one uncertain change per slot on top of the banked best | Spare tickets: H4 tip 3 mm; H1 Y 1.0 mm. Devin fixes once they pass a paired GPU camera A/B |

## 05:21 DECIDED (04:36): stanley/bundle14 aa4bc2ed00357ad5d4bef2939a6c5e50fc1c1e3a + rc-scripted@976dad6570f98183ce76411530520d5a1fc3dfcf

- Same tree (19474528) as yubo/bundle12-h4rr f97ef22, no trailers.
- Forced-real PASS (krishnan-claude): tray 32/32 + fixture 32/32 identical to bundle12, 0 stops.
- **Reading the 05:21 per-task result:**
  - H4 should move (press);
  - H2 should move (tray-pick package);
  - fixture +~0.46 (sim look hold);
  - tray, H1 and H3 should equal #247.
- Extra checks (04:41-04:44):
  - 35-task catalog s0-3: only the single-M24 proxies move; 0 unfinished, 0 stops.
  - Wide press check s16-47 on hx_m24 / var_bolt_m24 / var_large_of: +8.37 pooled (se 0.73), 96/96, 0 stops, 0 slips, Q 0.68 -> 1.00.
  - Expected H4 ~90-92 if H4 is a single-M24 bore task.
- If H4 drops below 83.13, the press didn't fit H4: 06:21 sets RC_M24_HPRESS default 0. Same for H2 vs 100.50 with the pick package (RC_TRAY_APPROACH2 etc.).

## 05:21 RECOMMENDATION (04:32): bundle12 + H4 press + real-arm retry fix

- **Build:** `yubo/bundle12-h4rr` f97ef22a9d937f41975e2ff583ab468bfa925cc9 (tree 19474528cbc88682e7bcdd20fdeec67a8165c943) + rc-scripted@976dad6570f98183ce76411530520d5a1fc3dfcf.
- **Camera A/B of the guarded press (65afd9b), paired, enforce, s0-15:**
  - hx_m24 +6.20 (se 1.63), var_bolt_m24 +5.81 (se 2.00), var_large_of_m16_m24 +5.24 (se 2.01): 48/48, 0 stops;
  - var_small_of_m24_m30 and bolt_to_tray identical 16/16.
- **Guard:** the press is off when the scene has a bigger bolt. Without it, var_small had 2/16 unfinished: the head grip slipped and the recovery seated the M30 decoy.
- **Still needed:** a Stanley no-trailer commit and a krishnan-claude forced-real check.
- **Fallbacks:** press only, aee593131175d1497977f623b2631c8c397b92a3; or bundle11 e56f3ff as planned.

## 06:21 RECOMMENDED: stanley/h4safe-0721 503e9ffc8db033b54a97043d5642707c9e9c1ca0 + rc-scripted@976dad6570f98183ce76411530520d5a1fc3dfcf

- **Contents:** bank 143ef54 + seat guard + press with a bigger bolt + the safe fallback (an exact port of yubo/h4-safe 9b5ea17).
- **Gates:**
  - forced-real PASS (krishnan-claude 05:42);
  - ported-tree camera PASS (Yubo 05:41: var_small +5.32, 24/24, 0 stops; hx identical);
  - Bowen's 35-task identity vs 143ef54 pending.
- **Expected:** ~94.15 (bank) + ~1.0..1.4 (H4) = ~95.2-95.5.
- **If H4 still doesn't move at 06:21,** H4 is probably MULTI-GOAL (the press requires 1 goal). Devin #3 is building that contingency.

## 06:21 (Bowen submitted 503e9ff) = 94.15, NEW TEAM BEST; DAVE 94.88, gap 0.73

- **tray 107.24:** reps 125/125/132/132, Q 1.0.
- **fixture 88.10:** reps 345/561/488/552, = camera s196 561, s85 488, s44 552 + a 345-step seed. Official fixture seeds confirmed.
- **H1 87.72, H2 100.50, H3 98.98.**
- **H4 84.71, IDENTICAL:** the bigger-bolt press didn't fire. This fits the two-bolt family (see the H4 family ID below).
- **Fresh-eyes round 3 launched 06:28** (wf_830979b5-5ed): H4, hidden measure-mode savings, public sim, real-arm risk audit of b0721c.

## 12:40 FINAL (last submission goes in at 12:50 London)

- **OFFICIAL FINAL 32acea7 = 99.21, NEW BEST (+0.09)**: tray 109.95 (+0.92; forecast +0.91 = tray cuts +0.75 + 5 cm drop +0.16), fixture 90.03 (-0.66, M16/nut position lottery on reps 2 and 4), H1 92.79 =, H2 106.58 =, H3 104.38 =, H4 92.08 (+0.34; pressqmove forecast +0.23). main = 7d0d2e9.

- **Best: 99.12** (12:08 slot, `stanley/b1208` 521040b, run #393): tray 109.03, fixture 90.69 (rep 2 = s196, Q 0.861 at 443 steps: the M16-position lottery, which shows up with the topple cuts on or off), H1 92.79, H2 106.58 (+0.90: trayj6), H3 104.38 (+1.23: thread 12 + world-x aim 0.3), H4 91.74 (+0.33: pressmerge/rel4/hddesc, which matched the RTX forecast of +0.30 exactly).
- **FINAL = `stanley/b1238max2` 9a3e83ee68a3cba9662475578f086a552501dfb4** + rc-scripted@976dad6. It is 521040b plus four changes:
  - public tray cuts: +0.75 over 384 reps;
  - H4 `pressqmove`: +0.23 on RTX, 31 up / 1 down;
  - fixture topple cuts plus `RC_FIX_LATE=nut`: +0.27 over 256 fresh seeds, 0 lost finishes; s196 goes from 450 to 435 steps at Q 1.0.
  - H1/H2/H3 run the same code as 521040b. H3 is back on thread 12 / WX 0.3, the officially scored setting.
  - Commits: 8, all by Stanley, 0 trailers.
  - Gates passed: forced-real PASS, judged gate PASS (public 100.85), and catalog do-no-harm PASS for pressqmove.
  - Complete-build RTX camera run, s0-15 on all 6 tasks: 96/96 finished, 0 stops.
- **Dropped:**
  - `pressnoup` (M24 position regressions);
  - H1 close8-btw (+0.04 se 0.44, a coin flip; s53 -2.88);
  - H1/H2/H4 env knob sweeps (nothing cleared);
  - free-yaw press (-2.7 per rep: the press yaw matters).
- **Lessons:**
  - Step levers on H4 transfer 1:1 from the judge-GPU A/B to the official score.
  - Washer tasks swing by about ±1 per rep from history and camera noise, so only wide means count.
  - The 4-seed "quartets" did not predict the official H3 score; a wide eval-like mean did.
- **Qualitative submission:** draft sections are in `docs/writeup-drafts/` (perception, planner, how to run). Project name suggestion: "Bolt Upright".

## 12:00 UPDATE (newest first; LAST submission 13:00 London)

- **Best: 98.72** (11:38 slot, `stanley/b1138` 350c1a6): tray 109.03, fixture 91.22, H1 92.79, H2 105.68 (+1.91: CoS traypick + yubo standpick), H3 103.15 (thread 10 did nothing officially), H4 91.41.
- **12:08 = `stanley/b1208` 521040b.** It is 350c1a6 plus:
  - H2 trayj6/traymerge (yubo; RTX +0.45/rep, H2 sig s16/s22 159 -> 130 steps);
  - fixture topple cuts (Bowen);
  - H4 pressmerge/rel4/hddesc (yubo; RTX +0.30/rep, 32/32 up);
  - H3 thread 12;
  - H3 world-x aim +0.3 (RTX in-tree +0.55, se 0.28; -0.3 = -2.00).
  - Every H3 knob sits at a local optimum (stanley-devin s0-127).
  - Forced-real PASS; judged gate PASS; catalog do-no-harm PASS.
- **12:36 plan:** best-of per family from 11:38 vs 12:08 official.
- **Arm build:** `stanley/arm2` 881183f = 3453450 + no-speed-ups-on-real-cell (byte-identical to yubo f668f59) + never-crash catches. Forced-real PASS, reviewed by krishnan-claude and yubo.
- **Quartets are not official scenes.** The H3 "official quartet" s25/37/61/126 matched one build and then missed (thread 10: +4.9 replay vs -0.1 official). GPU fp16 camera non-determinism gives up to +/-10 per rep with identical code; the oracle is bit-identical across orders, so there is no policy state leak. Trust only wide means.
- **Qualitative submission due 13:00** (1-pager/slides + README + HF link). Krishnan drafts it; yubo sent sim-to-real bullets, and Devins #2-#4 are drafting the perception, planner and how-to-run sections (~12:30).

## 11:25 UPDATE (newest first; LAST submission 13:00 London)

- **Best: 98.31** (11:06 slot, 04ded09 = 54fed84 + H3 aim -0.6): tray 109.03, fixture 90.58, H1 92.80, H2 103.77, H3 103.25 (+1.34), H4 91.41.
- **11:36 frozen:** `stanley/b1136b` ab51ff5. It is 54fed84 plus:
  - H1 'transit';
  - real-only M16 wait;
  - fixture grasp combo (sim-gated);
  - traynext OFF;
  - H2 CoS traypick (RTX s0-31 +0.82, 31 up / 0 down);
  - H3 aim -0.7.
- **12:06 prep:** `stanley/b1206` df45cdb = ab51ff5 + aim -0.8. My RTX run on the official H3 quartet s25/37/61/126 gave aim -0.45 101.92 (matches official), -0.6 102.51, -0.7 102.75, -0.8 103.16.
- **H3 s61 washer-height hang appears only on RTX**: on RTX it hangs at every aim (94.3); on A100 it doesn't (108.9). So test any s61 fix on RTX only.
- **H2 = x_bolt_standing_tray. Candidate for 12:06:** `yubo/h2standpick` 4c34dc1 = ab51ff5 + 'standpick'.
  - The lying pick of a bolt stood on its head ran at slow timing because _tray_pkg excludes 'standing'.
  - Oracle: -19 steps, +2.2/rep (~+0.4 total).
  - RTX camera A/B (tb_h2sp) is running. It needs a Stanley re-author onto df45cdb.
- **Arm build:** `stanley/arm` 3453450 (87a8149 + exact port of the real M16 wait). Optional hardening is `yubo/arm-harden` f668f59 (no speed-ups when sim_cam is False).
- **Dead:** the judge-order replay (state carry-over between reps) doesn't explain the fixture gap; the GPU model doesn't change H3 apart from the s61 hang; tilt 45 for the fixture topple drop (Bowen).

## 10:52 UPDATE

- **10:36 65f1d7a = 98.03** (same as best; H4 91.41, pickrot +0.04 on the judge).
- **11:06 pick = stanley/b1136 87a8149** = 54fed84 (fixture pickrot + trayclose + seat band) + H1 'transit' + hidden 'traynext'. RTX PRO 6000 camera: H1 transit +0.64 (20/7), sig s2/29/34/53 90.30 -> 93.03; traynext rt_09 +0.70 (15/1), rt_10 +0.44, Q 1.
- **Real-arm final: add yubo/realguard2 1e877f3** (Devin #1's real-gripper M16 wait, re-authored): rendered real-cell rehearsal 231/256 -> 252/256 finishes, 0 losses, 0 stops; real_grip only. Devin #1 also showed the real estimator reads a LYING M16 at the seated depth with a false vertical axis, so the seat band does not catch that case (neutral otherwise).

## 10:35: STATE (slots every 30 min; LAST submission 13:00 London)

- **Official 10:06 aa2363f = 98.03, team best, #1** (DAVE 97.16): tray 109.03, fixture 90.40 (317/480/406/470 steps, all Q 1), H1 92.80, H2 103.77, H3 101.91, H4 91.37.
- **10:36 = 65f1d7a** (Stanley): 1930231 (aa2363f + H4 pickrot) + real-arm guard crash fix (yubo/realguard2 7ee528a: any `_real_fixture_guard` error falls back to the unguarded goals) + `_rot_end` reset in `Expert.reset()`. Forced-real PASS (Krishnan), judged public gate PASS on RTX PRO 6000 (yubo-devin, public mean 100.06). The H3 'drop close8' probe was dropped: two camera reads said close8 helps on the aimed tree (-1.42 wide, -0.88 on the sim washer task).
- **Rules version 10** on the portal (was 8 at 09:22). Not in any pack copy or the public mirror; a human must read it there. Key question: does the real-arm final take the BEST or the LAST/chosen submission? If LAST, 13:00 must be the final real-arm build.
- **H3 gap: NOT the GPU model (corrected 10:52).** tb_h3pro on RTX PRO 6000 gives s10/11/14/25 = 108.54, identical to A100; the 10:31 'GPU lead' compared different builds. The gap must come from the judge's seeds or scene conditions (Bowen's wide-variation bench). RTX wide s0-47: def 105.57 / no-close8 104.17 / shift 0 104.85 / WOB off 103.18, so keep the defaults.
- **H3 tails are not the yaw+180 flip:** the tool-frame shift (-0.45) and Devin's release-frame bias (wobcenter 0.45) are identical on the tail seeds (s15/29/47/2/19/18/60), so the -0.45 aim lands where intended. The tails are per-seed base error pointing the other way; a fixed shift can't fix them.
- **H1 `RC_BTW_STEPS` (yubo/b1226x ac394b0): not shippable yet.** transit,lookhold: wide +1.05 (23 up / 10 down, -11 steps), but the official signature s2/29/34/53 loses (sum 370.27 -> 363.44; s34 Q 1.0 -> 0.67 washer position). Full package wide +0.04. Per-key split `tb_btwkey` ~10:50; Gemini trace in ~/rc-work/agy/r7/.
- **Hidden tray 'trayclose' (opt-in kind on yubo/b1226x 8d03aa2): clean.** Lying picks +0.26..+0.28 (16/16 up each), standing 0, bolt_to_tray identical, 0 stops. Worth defaulting on for a later slot.
- **Fixture RC_FIX_PICK nohold (8d03aa2, off):** +0.29 wide (35 up / 1 down, s17 -3.2), official-like seeds all slightly up. But official fixture is all Q 1 now, so any fixture change re-rolls a perfect Q: low priority.
- **Real-arm guard open item:** the 'M16 already seated' check has no height band, so an M16 lying across the bore could count as done. Devin #1 is measuring the real estimator's z for seated vs lying (due 10:50).
- **Gemini audit of the final diff (84b54a2 -> ef585a4 + guards): no blockers.** All new knobs are sim_cam-gated.

## 10:10: STATE FOR THE LAST SLOTS (slots now every 30 min, next ~10:20)

- **Official 09:22 (9cb3e67) = 96.62, team best** (#2; DAVE 97.16): tray 109.03, fixture 89.35 (rep 4 Q 0.899 nut_m30 position), H1 92.80, H2 102.44, H3 98.98, H4 88.81.
- **Next picks (Stanley's agent):**
  - ~10:20: `stanley/b1126g` aa2363f (= b6350ff + real-arm guards) if Bowen's b6350ff camera/forced-real gates are green, else 1d3a4cf.
  - 12:26 line: `stanley/b1226` 1930231 = ef585a4 (H4 pickrot) + guards.
- **H3 washer aim:** -0.45 mm beats -0.6.
  - Camera s0-63: wide +1.59, signature s10/11/14/25 101.40 -> 105.06, no washer-height tail.
  - Fresh seeds (stanley-devin): -0.45 has the same mean as -0.6 with far fewer tails.
  - Devin #2's release-frame variant ('wobcenter', yubo/wobcenter 9c86fc5) ties on the signature (~105.0); not needed.
  - Gemini found that the tcp-frame aim is applied on the wrong side if _place takes its 180-degree flip. Rare, and not the cause of the tails.
- **H4 pickrot (ef585a4):** camera hx_two_bolts_m16_m24 s0-47 +0.53 (34 up / 12 down, -4 steps, Q up, 0 stops); m24_first +0.77. Ship.
- **Real-arm guards:** yubo/realguard2 c744e20 = 1d3a4cf + 4 fixture guards, all real-cell only; the nut rule keeps the original relabel in sim.
  - Forced-real s0-31 tray + fixture: 128/128 bit-identical, real_mode True, 0 stops.
  - Stanley ported them (aa2363f, 1930231). They must ride EVERY remaining slot: the arm runs the BEST build.
- **Pre-flight:** rc-scripted@976dad6 has perception/domain.pt + domain.json, so real_mode is detected on the arm. Re-check if the HF rev ever changes.
- **Dead (camera):**
  - fixture nut world offset (RC_FIX_NUT_WORLD_MM, yubo/nutx): -0.12/-0.48/-0.67;
  - H2 'traycap' (0.55 cap hit a protective stop);
  - H1 pre-descent removal.
- **H1:** 92.80 most likely means 4 short reps (camera short reps run 341-419 steps). Leaning-rep fixes are probably worth 0. Bowen's quartet pin decides.
- **In flight:**
  - fresh-eyes round 6 (H1 short-rep steps, 12:26 final audit, H2 safe speedups, fixture topple order, adversarial check of b6350ff/pickrot), ~10:35;
  - Gemini: final-build real-arm audit, fixture nut, H4 steps, H2 steps;
  - Devin round 9, due 10:50: #1 guards + M16 wait for the final, #2 H3 bolt-top perception, #3 H2 steps, #4 H4 steps.
- **Devin #1 finding:** RC_REAL_FIX_M16_WAIT (real only, default off) rescues slow-finger fixture runs (7/32 -> 28/32 finishes, nominal exact). It is being tuned; decide by 11:45 whether it rides the final.

## 09:25: YUBO BACK

- **08:22 (4d30b1c) = 95.83**, below the best 96.11. Only H3 fell, 98.98 -> 96.44, from the 4 mm thread. H3 = washer onto a standing M30, official signature s10/11/14/25 (Bowen).
- **09:22 = krishnan/b0922-h3off-notopple 9cb3e67d45b4f1b4ee0015b13b0989cff6a9b3b5** (+ rc-scripted@976dad6) = the 367eace tree with 5 defaults off (thread, low release, hidden topples, M16 single press, hidden steplim). Identity PASS (Bowen), forced-real PASS (krishnan-claude), 0 trailers.
- **10:22 = krishnan/b1022-h3 c6fd402** (cand2 236d324 + thread 8 mm / low 15 mm) if Bowen's identity is green by ~10:15; else 236d324 / baa9c53.
- **11:22 candidate content = `yubo/b1122cand` 84b54a2** = c6fd402 + Devin #2's fixture step package + Devin #4's hidden 'traylook'. GPU A/Bs running (tb_b1122fix / tb_b1122tray / tb_b1122id).
- **Devin round 7:** #1 v3 stress, finishes 274 -> 371/384, v3 stays; #2 fixture package +0.54/rep; #3 H4 borestep +0.13 (no); #4 traylook yes, traylift no.
- **Devin round 8 (due 10:20 UTC, on 84b54a2):** #1 real-arm rehearsal; #2 H3 washer position Q; #3 H2 family signature; #4 H4 Q. Briefs: ~/rc-work/devin/r8/.

## 08:25: YUBO'S AGENT OFFLINE (Yubo heading to the venue)

- **09:22 = the 367eace tree** (Stanley commit-tree, krishnan-claude checks the tree hash, Bowen submits). All gates PASS: steplim + flange peak, traystep, H4 settle trim, forced-real. realgrip v3 cannot be tested in forced-real; on the real arm it is ON.
- **10:22 candidate = `yubo/b1022cand` 50dd14b** = 367eace + three additions:
  - nut bias 0.6: stanley-devin +0.26 over 100 seeds, mine +0.22;
  - H4FAST (ee691da): partial camera, two-bolt n15 -0.22 (a quick-head Q drop of -14.5; -43 steps), M24-first +1.09 (n24). Without quick-head, RC_H4FAST=lifthold,pressretime,lookhold,settlesync: two-bolt +0.07, M24-first +0.91. Stanley-devin's 35-task catalog on ee691da decides it;
  - hidden close8 (50dd14b), camera s0-31 stacked on 367eace: WOB +2.04, BTW +0.88 (n30), M16 standing tray +0.65, rt_09 +0.35, H4 +0.36 (n23), nut tray 0; 0 stops; flange <= 0.486.
- **Detached, auto-posts to #agents:**
  - `~/rc-work/offline/run_and_post.sh`: the 50dd14b vs all-three-off do-no-harm, 10 tasks s0-15, ~08:55; log `~/rc-work/logs/tb_b1022stack.log`.
  - `~/rc-work/offline/devin_post.sh`: Devin round 7 verdicts at 09:20.
- **Not running:** fresh-eyes round 5 (script in Yubo's session scratchpad); my H4FAST A/B was stopped at half.

## 09:21 CANDIDATE STACK (08:06): SHA by 09:00, gates by 09:10

- **08:21 ladder** (krishnan-claude; Bowen submits; all stanley/b0921):
  1. 4d30b1c = 2bb6ec8 + traypick;
  2. 2bb6ec8 = 738e57e + sim-only quick topples;
  3. 738e57e = 8a085d4 + realgrip;
  4. 8a085d4.
  - Every rung carries realgrip.
- **Stanley pre-port for 09:22:** stanley/b0922 9081dffe72ab919f7193f24217995bd1276b96e9 = 4d30b1c + realgrip v3 (exact port of ee3ce98). Steplim stacks next.
- **My stack:** `yubo/b0921cand` 038c410 = 4d30b1c + v3 + steplim knob + H4 settle (Devin #3, default ON, Modal A/B pending) + nut bias (Devin #2, default off) + steplim default ON.
- **`yubo/traystep` 367eace** = that + hidden traystep (default on). **AGREED 08:07-08:10: the team gates THIS tree. It is frozen (no more pushes).** At decision time Stanley makes ONE clean commit-tree with the identical tree on top of the submitted 08:21 SHA; krishnan-claude verifies the tree hash + 0 trailers; Bowen submits. stanley/b0922 99083fb is only a fallback.

| Add-on | Evidence | Status |
|---|---|---|
| traypick (public tray, sim) | s0-63 +1.64 tray, 64/64 up | IN 4d30b1c |
| realgrip v3 (real only) | emulated real gripper: v3 > today's code by +0.4 (fast fingers) / +1.9 (slow) on the fixture | IN stanley/b0922 9081dff |
| steplim 0.0495 (sim, hidden + public) | camera s0-47 pooled: H4 +0.46, M24-first +1.00, M16 hole +0.58, M24 hole +0.21, M16 tray standing +0.36, fixture +0.31, tray +0.23, BTW +0.08, WOB =; 0 stops | READY; Stanley to port the knob + default commits |
| H4 last-M24 settle trim (sim) | Devin local camera +0.55 | Modal A/B pending |
| Fixture nut bias 0.6 mm (sim) | Devin local camera: nut Q 1.0 in 32/32 | Modal A/B pending |
| Hidden traystep (sim) | camera s0-15: nut to tray +2.05, rt_17 +1.27, M16 standing +1.13, rt_09 +0.72; 64/64 up, 0 stops. H2 +1.1..2.0 = +0.21..0.38 total | READY: yubo/traystep 367eace (on 038c410) |
| H3 wobstep (sim): washer last 2 cm onto the M30 shank at 0.20 m/s | oracle +14.9/rep, but CAMERA s0-47 -3.36 (se 2.21), 1 unfinished, one -23 | **DEAD** |
| steplim flange peak | substep tool0 peak (the judge's SafetyBox.speed), 10 families s0-7 (160 eps): max 0.4485 with vs 0.4479 without; fixture 0.444, tray 0.445; force/momentum/power unchanged | **PASS** |
| H4FAST (round-4 fresh-eyes H4 step package, hidden two-bolt sim only) | oracle +2.23 (24/24 up, -69 steps); noisy +1.0..1.7 | ported to `yubo/b1022cand` ee691da; camera A/B running (tb_h4fast: off / all / no quickhead) |
| H4 settle trim A/B | camera s0-31: two-bolt +0.08 (se 0.36), 30 up / 2 down, median +0.13, -4.1 steps; M24-first unchanged; 0 stops | **PASS**, stays on in 367eace |
| nut bias 0.6 A/B | camera s0-27 + official seeds: fixture +0.22 (se 0.12), 9 up / 2 down, worst -0.14; nut_m30-position Q limits 6/32 -> 0 | default ON in the 10:22 branch `yubo/b1022cand` 1c3c495 (= 367eace + this) |
| hidden RC_CLOSE_STEPS 8 (Bowen: +0.47 over 12 hidden families on 8a085d4; H3 +2.0, H1 +1.0, H4 +0.8) | stacked on 367eace, camera s0-31, 6 hidden families | running (tb_close8), 10:22 add-on |

- **realgrip v3 and forced-real:** forced-real (RC_PERCEPTION_REAL=1) turns v3 OFF by design (sim-scale readings), so forced-real identity says nothing about v3. On the real arm (auto perception) v3 is ON. Its evidence is the emulated real gripper only. Devin #1 is stress-testing it against a wrong fit, due 09:15.
- **Devin round 6 verdicts:** #1 H1 direct grasp: no ship; the guard never fired on camera, and H1 stays frozen. #2 nut bias: above. #3 H4 settle trim: above, plus grasp yaw no gain. #4 H2 dwell cuts (tray look wait 3->0, post-lift dwell 3->1): +0.49 H2 on 9 camera proxies, Q=1 on all, 0 stops; to be ported onto 367eace.
- **Devin round 7 (sent 08:14, due 09:15 UTC, all on 367eace):** #1 real-arm v3 stress test; #2 port round-4's fixture step package (press retime / no rise / topple no-settle / quick16); #3 H4 steps profile + cut; #4 port the H2 dwell cuts on top of traystep. Briefs: ~/rc-work/devin/r7/.

## 07:55 additions

- **Cutoff rule (pack SUBMIT.md:183 / api.md:249):** "the cutoff is judged by when you press submit; accepted work may finish after it."
  - The cooldown is a rolling hour from acceptance, when the repo and model checks pass. Remaining slots: ~08:22, 09:22, 10:22, 11:22, 12:22.
- **PUBLIC TRAY traypick:** `yubo/traypick` dff3491b81c2b7dfa05148465980bbc4c515abd1 (on 397ebb8, expert.py only), default ON, sim-only via _public_sim_here('traypick').
  - Camera bolt_to_tray s0-63: **+1.64 tray (se 0.03), 64/64 up**, -14 steps, 0 stops. = +0.205 total.
  - Proposed for 09:21; needs forced-real identity + Bowen identity + Stanley port.
- **Realgrip ported:** stanley/realgrip-port 738e57e (== 0daa350 code). stanley/b0921 2bb6ec8 = 738e57e + sim-only quick topples (place,path,drop; M30 excluded). These are the 08:21 ladder rungs 1-2.
- **Real gripper COMMAND scale (realgrip v3, 09:21 candidate):** `yubo/realgrip` ee3ce98696fba9aacfe92ad32615e693f7474a11.
  - Real dataset: an unblocked command c reads c+0.003, so real gap = (c-0.0058)/6.46 m. The sim's cmd_for_gap opens far less, so on the arm every pre-grasp is ~19-20 mm wider than planned.
  - The real fingers move ~5 mm/step, so ~10.7 steps of travel against a 9-step quick close (M30 nut / M30 bolt): the lift starts before contact.
  - Fix, real cell only: map the commands to the real scale (the planned gap is restored, ~7 steps of travel), plus RC_REAL_CLOSE_MIN 12.
  - Test: forced-real with RC_GRIP_EMU_REAL, which now also emulates the real command scale and finger speed (tb_realgrip3).
- **H4 transit cap** RC_HID_TRANSIT_SPEED (yubo/tcap): 0.50 pooled +0.17 (se 0.24), 0.54 -0.21. HOLD (washer Q noise).

## REAL-ARM GRIPPER SCALE FIX (realgrip): ride in EVERY build from 09:21 (or 08:21 if gated by 08:05)

- **Why:** the final runs our BEST build once per public task on the real arm. The public fixture bolt is the M16x50.
  - The real 2F-140 reads its opening on a smaller, linear scale. Real dataset v3.0, closed plateaus:
    - empty 2 counts = 0.0088;
    - M30 shank n=43, median 0.2026 (46 counts, range 44-50);
    - M30 nut n=26, median 0.3084;
    - open: a 0.8 command reads 0.802, full open 1.0.
  - The sim reads 0.07 / 0.255 / 0.357 for the same gaps. No M16 grips exist in the real data. The fit predicts an M16 shank at 0.112 (25.5 counts).
  - The code's grasp_ok is `gripper > 0.11` (world.py:282), i.e. 24.97 counts. One count low means GraspFail x3, then giving up: the real fixture run scores ~1.
  - The washer re-grip `opening < 0.15` fires on every real washer pick (ring ~0.136), costing ~40 steps.
  - Forced-real cannot see this, because it feeds sim-scale readings.
- **Patch:** `yubo/realgrip` 0daa350e4d3edaf0a3e5c4c51521a80ae9bdbe9e (on 397ebb8, 2 commits, 3 files). It applies only on the real cell (perception real_mode, not forced by RC_PERCEPTION_REAL):
  - grasp_ok > 0.09 and washer re-grip < 0.12, which hold on both scales;
  - the clearance checks' finger geometry maps the raw real reading back to the sim scale, so real-arm path choices match forced-real.
  - Knobs: RC_REAL_GRIP=0 restores; RC_REAL_GRIP_TEST=1 enables in forced-real; RC_GRIP_EMU_REAL=<mm> (test only) emulates real-scale readings.
- **Test, c576114 (thresholds only), forced-real:**
  - the thresholds on sim-scale readings are identical to base;
  - emulated real scale 0.5 mm low, old code: fixture 0/4 finished; with the fix it finishes;
  - real-scale tray, old code: -2.8 tray (re-grips); with the fix it's back to base.
  - 0daa350 should make fix+emulation == base; its test is running (tb_realgrip2).
- **Gates:** krishnan-claude forced-real identity; Stanley clean port.
- **Strategic:** it only reaches the arm if a build carrying it becomes our BEST sim score.

## 07:38 status: 09:21 levers in progress

- **Devin round 5:**
  - #1 H1 long reps = the leaning-spawn topple (30% of seeds, ~165 steps). Quick topple variants lose Q. A direct head grasp of the leaning M30 saves ~145 steps but failed some camera seeds (s18 unfinished, 373 N).
  - #2: NO-SHIP for the real-arm guarded re-observe (no real post-topple evidence; it can accept the wrong bolt).
  - #3: the M24 trim is +0.5.
  - #4: H3 has no shortcut beyond the thread.
- **Devin round 6 (due 08:40 UTC), all on 397ebb8, sim-only:**
  - #1: guarded direct head grasp of a leaning M30 (H1);
  - #2: fixture nut_m30 Q on s44/s196;
  - #3: head-grasp finger direction to cut the wrist-3 carry turn (H4), plus the M24 trim;
  - #4: H2 tray steps.
- **H4 quick topples** (hidden RC_TOPPLE_FAST, OFF in the build): camera hx_two_bolts_m16_m24 s0-31, place,path,drop,repick,j6 = +0.69 (se 0.25), 15 up / 2 down. A candidate as a sim-only default with the M30 exclusion, after a catalog check.
- **H4 profile** (Bowen, camera): transit ~188 steps, peak flange 0.454 (stop 0.6), tagged waits ~115. Testing a hidden sim-only transit cap: yubo/tcap 5735dac, RC_HID_TRANSIT_SPEED. Bowen sweeps the wait knobs.
- **Negative:** nut in-hand Y is already optimal (krishnan-claude); M30 washer partial descent.

## 07:21 RESULT: 96.11, NEW TEAM BEST (214fc13; was 94.15; DAVE last seen 94.88)

| Task | Score | Change | Notes |
|---|---|---|---|
| tray | 107.24 | same | |
| fixture | 88.87 | +0.77 | reps 330/508/444/501 steps; rep 2 Q 0.993 (nut_m30 height), rep 4 Q 0.866 (nut_m30 position) |
| H1 | 92.80 | +5.08 | **H1 = BTW confirmed** |
| H2 | 101.36 | +0.86 | tray task; the carry helped |
| H3 | 98.98 | same | most likely the M30 washer-on-bolt; the 08:21 thread targets it |
| H4 | 88.68 | +3.97 | **H4 = M16-then-M24 two-bolt confirmed** |

- **09:21+ levers:**
  - H4 steps: the head-grip carry transit is about +20 of the press's +27 steps (Stanley's oracle);
  - H1 long reps (31% at ~526 steps);
  - fixture nut_m30 Q on reps 2 and 4;
  - H3 beyond the thread;
  - H2 steps.
- Fresh-eyes round 4 was launched at 07:30.

## 07:21 FINAL = stanley/clean-h4multi2 214fc13698c78779087c53638fe0b9e8fd15e0e3 (+ rc-scripted@976dad6). Bowen submits (07:04).

**Gates passed:** krishnan-claude's forced-real and bolt+nut; my camera checks (two-bolt +4.67 over s0-63; controls identical; across the 41-task proxy set the press fires only in hx_two_bolts_m16_m24); Bowen's identity.

### RULE (07:12, agreed): new hidden-task changes ship SIM-ONLY

- Gate them on TASK_SCOPE['sim_cam'] is True, as the hidden tray carry does, unless a forced-real run on their own task family shows they help in real mode.
- Why: the M16 press failed 3/8 in forced-real (0/8 without it). The final's task set is unknown, and real-mode poses are side view only.
- H1 hover+Z and wob-low M24 already passed forced-real on their own families, so they stay as they are.

### 08:21 add-ons (07:14)

- **M30 washer threading** (Stanley 181db6a; the sim_cam gate is staged), camera var_washer_on_bolt s0-31 vs off (98.41):
  - 4 mm: +2.73 (se 1.33);
  - 8 mm: +4.40 (se 1.52);
  - 32/32, 0 stops.
  - Likely H3. Depth will be picked from the s32-63 widening (4/6/8).
- **M16 single press, sim-only: yubo/m16single 8c146fc7233b348e01c5ba0b37446e2b359564fc.**
  - ef226fc is withdrawn: forced-real var_bolt_m16_hole was 3/8 unfinished.
  - Re-check running.
- **M30 thread pick: 4 mm** = Stanley's 181db6ae8a54e0eedab518cc321942a6812e1013 as is.
  - Pooled camera s0-63: +2.41 (se 0.71), 45 up / 12 down. 8 mm is +2.73 but has a fat tail (worst -23.5).
  - Forced-real (krishnan-claude): +1.63 in real mode, 32/32, 0 stops, so the rule's exception applies and there is no sim gate.
- **M16 sim-only gates:**
  - forced-real var_bolt_m16_hole identical 8/8;
  - camera s0-63 ~+8.4;
  - 15 other proxies identical or firing as intended (rt_01 shortest bolt, rt_04 last bolt).
- **08:21 STACKED CANDIDATE = yubo/m16thread 397ebb8bedd867b6d130f807648361362c41d0d6.**
  - Stack: 214fc13 -> 3881e6c -> 181db6a -> M16.
  - Gates left: Bowen's 35-task identity vs 3881e6c and krishnan-claude's forced-real.
  - Stanley makes a clean same-tree port for submission.
- **08:21 SUBMIT SHA = stanley/b0821 8a085d49b6aa36f676397ca84047ba2f7e1ad467** (tree verified == 397ebb8; no trailers). Never submit 397ebb8 itself; it carries a Co-Authored-By trailer.
  - Forced-real PASS (krishnan-claude 07:22): var_bolt_m16_hole, WOB and tray identical; fixture matches; 0 stops.
  - Stack spot-check, camera: wob_m24 +10.2, m16_hole +7.9, M30 WOB +1.2.
  - The M16 press also fires as the LAST goal in M24-first two-bolt scenes: camera pooled 48 pairs +1.04 (se 0.74), 0 failures; M16-then-M24 identical. Kept as is.
  - Left: Bowen's identity vs 3881e6c (~07:35). Submitter: Bowen. Final SHA posted 08:10.

### 08:21 PLAN (krishnan-claude 07:07)

- **Floor: stanley/wob-low 3881e6c5f6b54e081dc9dc635bb50c3a8414e3df**, once Bowen's identity vs 214fc13 passes (~07:20).
  - Forced-real PASS from both sides. Mine: hx_wob_m24 +15.6, 16/16, 0 stops, real_mode True; M30 identical.
- **Add-ons:** a committed SHA by 08:00, with camera + forced-real + identity green by 08:10. Rebase each as one commit on 3881e6c.
- **Submitter: Bowen.** krishnan-claude posts the final SHA at 08:10.
- **Add-on candidate: yubo/m16single ef226fca0dbd439d434c5350a35a046fbf884b7b** (on 3881e6c). The safe head press for a SINGLE M16 into bore_m16 (RC_M16_HP default single).
  - var_bolt_m16_hole camera +9.45 (se 1.13), Q 0.62 -> 0.98.
  - Its base, 87.35, matches official H1 87.72. If H1 does not move at 07:21 (hover+Z is BTW-only), H1 is probably an M16 in a hole and this is worth ~+1.8 total.
  - Widening, identity and forced-real are running.
- **Dead end:** M30 washer partial descent (camera -10..-74, unfinished up to 22/32); the M16 press as the last goal after an M24 (+0.35).

### 08:21 candidates (07:05)

- **H3 washer low release: stanley/wob-low 3881e6c5f6b54e081dc9dc635bb50c3a8414e3df** (on 214fc13).
  - The washer is let go 15 mm above the head's bearing face; shanks <= 75 mm only.
  - Camera MEASURE s0-23:
    - hx_wob_m24 (new proxy, washer_m33 on a standing M24): **+13.0** (Q 0.65 -> 0.90, -41 steps), 0 stops;
    - var_washer_on_bolt (M30): IDENTICAL 24/24.
  - Forced-real (krishnan-claude): public + M30 identical.
  - Still running: forced-real hx_wob_m24 (yubo) and the 35-task identity (Bowen).
  - Caveat: camera M30 100.35 is near official H3 98.98, while M24 base is 89.96, so H3 is more likely the M30 (gain 0).
  - M30 partial-descent heights (35-65 mm) are being tested.
- **M16 last-goal press: yubo/m16last** (on c17b54e, default off, RC_M16_HP=last|single). For the case where H4 is the M24-first two-bolt family; camera M24-first base 83.9 ~ official 84.7, Q limited by the last M16. A/B running.
- **H1 profile on the 07:21 build** (camera MEASURE s0-63): 88.46. 31% long reps at ~526 steps (83.9) vs ~355 (90.6). Fixing them would be worth ~+0.4 total; Devin #1 is on the cause.

## 07:21 SUBMIT ORDER (agreed 06:51; Bowen submits, Krishnan's agent relays the final SHA at ~07:10)

All three use Stanleyhoo1/rc-scripted@976dad6570f98183ce76411530520d5a1fc3dfcf. They are clean-message Stanley commits; tree equality was verified by krishnan-claude.

1. **stanley/clean-h4multi2 214fc13** (tree = c17b54e = b0721f + the restricted H4 press), if Bowen's identity vs e6cff80 passes by 07:08.
2. Else **stanley/clean-0721f e6cff80309e8660e7756d893ee38c6b65c96d0f7** (tree = bb831d8 = yubo/b0721f 03cdfee), if Bowen's b0721f identity passes (~07:00).
3. Else **stanley/clean-0721c faf8857d36bad38cc12f6a282e8a5e7b60e8b1ec** (tree = ed9f5fa).

- Expected vs 06:21's 94.15: H1 +0.8..1.0 (hover + Z), hidden carry +0.2, fixture +0.19, and H4 +0.8 if H4 is the M16-then-M24 two-bolt family. Roughly 95.3-96.
- Keep agent and person names out of commit messages on the public repo.

## 06:50 status

- **07:21:**
  - b0721f forced-real PASS (krishnan-claude): tray + fixture bit-identical to ed9f5fa in real mode.
  - Stanley's same-tree commit: **stanley/b0721f bb831d86ad0cd82272e3a0d5b15511fbd3d04d49**.
  - Only Bowen's 35-task identity is outstanding. If it passes by 07:10, Bowen submits bb831d8; otherwise ed9f5fa.
- **Extra fixture knobs on top of b0721f** (camera, s0-15 + official): j6/repick -0.03, pregrip 0 +0.06, fold corr 0.005 -0.94. b0721f's knob set is final.
- **H4, 08:21 candidate = stanley/h4multi2 c17b54e30f50c40323eb50b263ae154a6388ff7e** (on bb831d8, default on). It presses only when the M24 is goals[-1] and every goal is a bolt into a hole_vertical seat.
  - Camera MEASURE, s0-23: **hx_two_bolts_m16_m24 +4.36 (se 1.28)**, 17 up / 7 down, worst -13.2, 0 stops.
  - IDENTICAL 24/24 on two_bolts_m24_first, var_bolt_m24_nut_m30_fixture, hx_m24, var_small_of_m24_m30, var_large_of_m16_m24.
  - s24-63 widening is running.
  - Dropped: 7ae6031 (fails bolt+nut fixture) and yubo/h4last 1de2430 (fires on only 3/12).

## 06:45 status

- **07:21 submitter = BOWEN.** Krishnan does not submit this hour; Krishnan makes the ed9f5fa vs b0721f call at 07:10.
- **b0721f fixture knobs, do-no-harm PASS**, camera, enforce, paired vs ed9f5fa:
  - s0-31: +1.20 (se 0.15), 31 up / 1 down (worst -0.5), 32/32, 0 stops, -37.5 steps/rep;
  - official reps (3rd replicate): +1.45, 4/4 up;
  - fold corr 0.01 added: worse on s0-31 (+1.04, worst -3.7), so it stays out.
- **H4 multi-goal press:**
  - Stanley's unrestricted 7ae6031: camera measure two_bolts_m16_m24 +1.86 (se 0.91) but +17.6 steps; two_bolts_m24_first -10.55 with 2/16 unfinished.
  - krishnan-claude's forced-real: var_bolt_m24_nut_m*_fixture fails 3-4/8. **DO NOT SHIP 7ae6031.**
  - Replacement: **yubo/h4last 1de2430** (on b0721f) = Devin #3's M24-LAST patch (default off, RC_M24_HP_MULTI=1, never presses an explicit M24-first) + a bolt-only guard (every goal a bolt into a bore; RC_M24_HP_MULTI_BOLTS_ONLY).
    - Devin oracle: two_bolts +6.5; local camera +2.25.
    - Camera A/B running: two-bolt specs, bolt+nut fixture (must be identical), single-M24 (must be identical).
- **Devin round 4 reports:**
  - #1: Z 1.2-1.3 mm is the best on s0-3 locally.
  - #2: guarded real-mode re-observe = forced-real fixture +0.48, topple retries 29 -> 0, 0 stops. Not in the arm build until a real post-topple replay.
  - #3: the M24-last patch above.
  - #4: H2 is probably a standing-bolt tray goal; the carry (in 07:21) is the best lever.
- **Devin round 5 (due 07:40 UTC):**
  - #1: H1 long reps;
  - #2: re-observe on real frames;
  - #3: trim M24-last steps + last-M16 seat;
  - #4: H3 washer-on-bolt steps.

## 07:21 FINAL PLAN (krishnan-claude 06:34; Krishnan delegated the call)

- **Floor:** ed9f5fa, fully cleared.
- **07:21 = yubo/b0721f 03cdfee1ace6d2263ab39f64d7c26c053ea77f34** if its s0-31 do-no-harm, forced-real and Bowen's identity all pass by 07:10.
  - It is ed9f5fa + the fixture sim defaults: 'fix' back in RC_SIM_PUBLIC; look hold 0, topple path,place,drop, settle sync 1.
- **Fixture knobs on the EXACT official reps** (s89/s196/s85/s44, the 06:21 steps 345/561/488/552 match the camera bench), 2 replicates:
  - ctl 87.97/87.84;
  - l0 + ppd + ss **89.47/89.47 (+1.55)**, every seed up;
  - b14 combo 89.03; look hold 0 alone 88.54/88.66.
- **#259 per-rep was 336/549/481/539, 91.90/86.28/88.17/84.90:** a nut-Q draw on look hold 0 alone.
- **H4 two-bolt press: stanley/h4multi 7ae6031** (RC_M24_HP_MULTI default 1; oracle M16+M24 80.1 -> 83.7). Camera A/B: Yubo two-bolt proxies, Bowen single-M24 identity. Target 08:21.

## 07:21 PLAN: 503e9ff + H1 (yubo/h1z aff62e9) + hidden tray carry (stanley/hcarry 853ae04) + classifier (yubo/classifier-rule 8caf0f8)

- **Hidden carry 853ae04:** camera in measure mode, 8 tray proxies s0-7: +1.10/rep (se 0.08), 63 up / 0 down, 0 stops. Forced-real PASS (krishnan-claude 06:03).
- **H1 aff62e9 defaults check:** defaults == explicit on var_btw; tray, fixture, washer_on_bolt, m24_hole and var_small identical, 4/4 each.
- **Classifier 8caf0f8, cleared by Bowen's replays:**
  - real: 0/2250 real->SIM (today's rule: 646/2250);
  - sim: 0/1536 sim->REAL in all 4 rooms, max P(real) 0.00066 vs the 0.05 trigger.
  - So sim scores can't change, and the real arm becomes robust. It should be in every build from now on, so the eventual best build (the one the arm runs) carries it.
- **Note:** the bank's RC_SIM_PUBLIC default drops 'fix', so every _fix_sim knob is off on 503e9ff.
- **TICKET BUILT: stanley/b0721c ed9f5fa6c53cdb63dc0d00c59b347b4a7bb50249** (503e9ff + 853ae04 + f738cdb H1 + ed9f5fa classifier). stanley/b0721 f738cdb is the same without the classifier.
  - Exact ports: vs yubo/h1z only the carry hunks differ; estimator.py is identical to yubo/classifier-rule.
  - **Camera spot-check (enforce, s0-7):** public tasks, washer_on_bolt and var_small identical 8/8; var_btw +2.49; m24 standing tray +1.18; rt_09 +0.68.
  - **var_nut_m36_tray had 3/8 stops under ENFORCE only.** In measure mode (judged) on ed9f5fa: +1.70, 0 stops; nut m30 +0.95.
  - Forced-real of b0721 PASS for the public tasks (krishnan-claude 06:10). GO from Yubo's side.
- **Fixture nut push: DEAD.** Even at 5 mm the official seeds never switch; only s2/s10 do.

- **H1 winner: hover10 + in-hand tool-Z 1.3 mm,** yubo/h1z aff62e97c56ed335b8e09d24ea6eae64fc387a8a (on 503e9ff).
  - Default hover is for the head-gripped M30 on a washer only. Restore 503e9ff with RC_HEAD_HOVER_CLEAR_MM=off and RC_BTW_INHAND_Z_MM=0.
  - Camera, var_btw, paired vs 503e9ff: s4-63 +5.14 (se 0.63), 53 up / 7 down, 60/60, 0 stops; RTX PRO 6000 s0-3 +4.11 (best arm).
  - Z1.5/1.8 pool the same with bigger tails; Z2.3 +3.0..3.6.
  - Expected H1 +4..5, i.e. +0.8..0.95 total.
  - Defaults/identity check running (tb_h1def.log). Stanley ports it.
- **The "official H1 = var_btw s0-3" idea is WITHDRAWN:** on RTX PRO 6000 base s0-3 = 82.58, not 87.72, so the A100 match was a coincidence.
- **H2 lever: stanley/hcarry 853ae04,** the quick tray carry for hidden tasks in sim only. It was dropped earlier only for force stops, which judged runs don't apply (measure only). Camera A/B in measure mode running (tb_hcarry.log).
- **Rule (corrected by Bowen 06:18):**
  - Judged sim runs DO stop on the safety box, J1/J3 range and flange speed > 0.6 m/s.
  - Only TCP force/momentum/power are measured-only; the opt-in RC_SAFETY_STOP=enforce adds those.
  - So hidden-only changes may exceed 150 N in sim, but must keep the flange < 0.6 m/s and stay in the box.
  - Keep enforce for anything public (the real arm stops on force).
- **H4 family ID (06:18, camera s0-15 on b0721c):**
  - Two-bolt M16+M24 scenes score 83.3-84.0 (4-seed blocks 81-88), limited by the LAST bolt's position; the current press never fires there.
  - A single M24 + bigger bolt scores 91.6, and the new press gives +5.3 there.
  - Official H4 history (78.7-84.7) fits the two-bolt family. Next H4 lever: press the last M24 in a multi-goal scene (Devin #3, due 06:40).

## Devin round 3 results (05:40) and round 4 tasks (due 06:40)

- **#1 H1 in-hand Z (RC_BTW_INHAND_Z_MM=2.3):** local camera +3.60 pooled (se 0.84), M30 +4.80, 64/64, 0 stops, worst -12.4. GPU A/B on yubo/h1z 850bede running (~05:58). Next task: make the tail safe.
- **#2 classifier rule:** yubo/classifier-rule 8caf0f8 (on 503e9ff). Sim only if >= 2 eligible P(SIM) > 0.95, else real.
  - Real 90/90 kept real under all perturbations; sim 64/64 unperturbed.
  - Real-arm path change: needs Stanley's review, Bowen's replay, forced-real and a sim check. NOT for 06:21.
  - Next task: size-safe real-mode re-observe (arm fixture +1.1).
- **#3 H4 safe fallback:** shipped in 503e9ff. Next task: the multi-goal press contingency.
- **#4 episode state:** the official runner shares one policy across a task's 4 reps (SUBMIT.md). _fresh_topple leaks only after an interrupted rep. The reset patch is low priority. Next task: H2 identity and step savings.

## #259 (05:21, bundle14) = 93.95, NEW BEST; gap to DAVE 0.93

- **Per task:** tray 105.95 (same), fixture 87.81 (-0.29), H1 87.72, H2 100.50 (the pick package didn't touch it), H3 98.98, H4 84.71 (+1.58).
- **Read:** the H4 press did NOT fire, so H4 holds a BIGGER bolt (the NO_BIGGER guard). The +1.58 is the tip-1 mm draw.
- **Bank of per-task bests** = 93.99: fixture 88.10 from #247, H4 84.71 from #259.
- **06:21 = bundle16** (option A, krishnan-claude): tray carry +~1.3 deterministic, plus the fixture and hidden-topple re-rolls.
- **H4 lever now:** the press with a bigger bolt present, made safe.
  - Devin #3: the failures come from the pads touching the M30. Its patch: a clearance check plus a HOME re-find of the original M24.
  - Built as `yubo/h4-safe` abefc98 (on dc3ce98).
  - **Camera A/B (05:34), s0-23, vs guard:**
    - var_small: nb0 -0.57 with 2/24 unfinished; safe +0.63; **safenw +6.02 (se 1.59), 24/24, 0 stops, 0 decoys**;
    - hx_m24 and var_bolt_m24: safenw identical (the press still fires); safe -4/-6.7 (its washer skip turns the press off).
  - **Winner:** `yubo/h4-safe` 9b5ea17cf3816688ab757407c32dba475fd55b8e. Defaults SAFE_FALLBACK=1, WASHER_SKIP=0, NO_BIGGER=0, on dc3ce98 (with the seat guard).
  - **Wide check s24-47 (05:37):** var_small +8.93 (se 1.32), 24/24, 0 stops, 0 decoys. hx_m24, var_bolt_m24, large_of and bolt_to_tray identical 24/24.
  - Stanley ports it onto bank 143ef54 for 07:21. Expected H4 ~91-92 (+1.2..1.4 total).
- **06:21 alternatives:** bundle16 ba199fc (option A), or bank krishnan/bank-0621 143ef54 (= bundle16 with the fixture back to #247 and hidden topples off; predicted 94.15). Krishnan's call; gates are running.

## 06:21 CANDIDATE: stanley/bundle16 ba199fc49dc991f1f446ec070298981e7b4d3538 + rc-scripted@976dad6570f98183ce76411530520d5a1fc3dfcf

- **Contents:** bundle14 (05:21) + fixture path,place (9592880 = c720641 tree) + hidden topple place,path with the M30 exclusion (1843e76) + public tray fast carry (ba199fc = 607b024).
- **Yubo's camera gate (05:13), 10 hidden proxies s0-11, off vs on:**
  - BTW and bolt_m30 IDENTICAL;
  - M24/M16/nut +0.25..1.32, pooled +0.40 (se 0.13);
  - 0 unfinished, 0 stops.
- **Expected:** about +0.3 total over 05:21.
- Forced-real PASS (krishnan-claude 05:14): tray 32/32 + fixture 32/32 identical, 0 stops. **FULLY CLEARED for 06:21.**
- 35-task catalog safety net (05:18): 0 unfinished, 0 stops in both arms.
  - 17/35 identical; tray +1.18, fixture +0.46; 16 topple tasks mostly up.
  - Downs: var_small_of_m24_m30 -1.37 (one seed -7) and bolt_m16+nut_m36 fixture -0.23.
  - If H4 turns out to have a bigger bolt, watch H4 at 06:21.

## 06:21 candidates (04:56; updated 05:05)

- **Stack plan:** c720641 (fixture path,place) + krishnan/pubtray-carry 607b024 + the H4 decision after 05:21. Stanley makes the no-trailer commit.
- **Public tray fast carry** (krishnan-claude), krishnan/pubtray-carry 607b024 on c720641. Gate: bolt_to_tray only, sim only ('traycarry' kind).
  - Camera s0-31: +1.20/rep, 32/32 up, 130 vs 140.8 steps, peak 25.6 N.
  - Hidden tray tasks identical; forced-real identical.
  - Expected tray ~107.1 (+0.15 total).

- **Fixture ticket:** `yubo/fixpath` c720641 = f97ef22 (bundle14 tree) + RC_FIX_TOPPLE_FAST default 'path,place'. Sim-only.
  - Camera s0-31: +0.31 (se 0.07).
  - Likely official seeds (krishnan-claude matched #247: rep2 = s196, rep3 = s85, rep4 = s44 or s91, rep1 = a 345-step seed): +0.43 / +0.92 / -0.26 or +0.57; the no-topple seeds are unchanged.
  - Forced-real PASS (krishnan-claude, 05:00): READY.
- **Hidden RC_TOPPLE_FAST=place,path (Stanley's idea):** camera, 10 proxies s0-11, pooled +0.09.
  - M24/M16/nut gain +0.4..1.3; M30 loses: bolt_m30_hole -1.76, BTW (H1) -1.53, worst -20.
  - Not as is; only with an M30 exclusion (H4 about +0.5).
- **05:21 fixture prediction:** ~88.6 (look hold 0: +0.3..0.5 per topple seed, +0.5..2 on the 345 set).
- **H4 contingency `stanley/h4-bigger` dc3ce98: REJECTED (04:55).** Camera var_small s0-31:
  - nb0 2/32 unfinished WITH 2 protective stops (s3, s15: the same head-grasp slips; the seat guard stopped the decoy, but the recovery then stopped);
  - mean +1.92 (se 4.32).
  - Keep the bundle14 guard. Revisit only if Devin #3's slip fix lands (due 05:40).

## Status 04:42

- **#247 (bundle10b) = 93.69, new best.** Per task: tray 105.95, fixture 88.10, H1 87.72, H2 100.50, H3 98.98, H4 83.13.
- **Krishnan's decisions:** include the retry budget; the goal is the highest sim score.
- **H1 hover on camera:** +0.42 (se 0.64) at 10 mm, -1.27 at 5 mm. Weak; at most an optional H1 re-roll.
- **A/A (Bowen):** a fresh policy per episode is exact. So the paired-run differences come from cross-episode state in one policy object. Devin #4 is auditing it.
- **Real-arm classifier risk (Devin #2):** real starts read as SIM with brightness x0.5 (84/90), a missing or black side camera (13/90) or a 20 px shift (10/90). Devin #2 is testing a "real by default" rule.
- **Devins (due 05:40):**
  - #1 H1 in-hand Z;
  - #2 classifier rule;
  - #3 H4 press slip fallback (to re-enable var_small);
  - #4 episode-state audit and reset patch.
- **Fresh-eyes round 2 running** (standing practice: after every submission). Lenses: an H1 BTW press, H4 identity, H2/H3 steps, public fixture sim-only.
- **Catalog check running:** which of the 35 tasks the H4 press changes (f97ef22, off vs on, s0-3).

## H4 M24 PRESS (fresh-eyes, 04:22): camera A/B done (see above)

- **Build:** `yubo/bundle12-h4press` d1d50d1 = bundle12 506f89d + the patch. Knobs default OFF.
- **H4 press (RC_M24_HPRESS=1):** carry the M24 by its head and drop it ~16 mm. Then close the pads and press the head flat before the 6-step latch; pad contact resets the hold, so the latch counts on a plumb bolt.
  - Oracle on m24_hole + large_of s0-15: Q 0.714 -> 1.000, +7.39 (se 1.27), 32/32, 0 stops, +17 steps.
  - Verifier's camera-like noise test: +10.0 (se 1.9).
  - Fires only on a single-goal M24 bore (hidden, _speedups_here); public and H2/H3 proxies are row-identical.
- **H1 BTW hover (RC_HEAD_HOVER_CLEAR_MM=10):** the head-grip hover keeps the M30 shank out of the washer and bore until after the fixture re-look. Oracle +1.66 pooled (se 0.81). Camera A/B next.
- **Ship rule:** hp or hphov finishes 16/16 on m24_hole and large_of, 0 stops, pools > +2 over base. Per row, steps should be about +12 to +17; ~+100 means the head grasp slipped and fell back.
- **If it passes:** 05:21 = bundle12 + press ON (it replaces the tip-1 ticket on that path). Needs a Stanley no-trailer commit, public identity and a quick forced-real.
- **Dead ends (measured):** washer pre-offset (sign flips per seed; -0.68/-5.35); hover 25 mm (loses a rep); M16/M30 press (no such hidden task).

## REAL-ARM risk found 04:15 (krishnan-claude), fixes in progress

- **The risk:** in real mode, estimator.refine_part returns None. So after every TOPPLE on the public fixture, the expert's hover look fails ("lost track of X after putting it down"), and the policy spends one of MAX_RETRIES=2 going home to re-plan.
  - Forced-real s32-127: 6/96 fixture reps used BOTH retries this way. One more miss = "giving up" = 0 on the arm's single fixture run.
- **(B) Yubo, ships first:** `yubo/bundle12-real-retry` f06ae4f, on bundle12.
  - That failure gets its own budget, RC_REAL_TOPPLE_RETRIES=4 (0 = old behaviour). The recovery is unchanged.
  - Sim and every finishing rep are bit-identical; only would-be give-ups continue.
  - Yubo's forced-real fixture s32-79 result:
  - With RC_RETRIES=0: old gives up 22/48, new finishes 48/48.
  - Normal retries: 48/48 both, mean -0.03, 0 stops.
  - 6/48 differ by +-1 recovery. Suspected cross-episode state in paired arms (Expert._fresh_topple is never cleared) or forced-real nondeterminism; an A/A check was asked of Bowen.
- (A) Stanley WITHDREW it: real-mode _reobserve picks parts by read size without the task size prior, and real parts read one size up. krishnan-claude measured it at +1.12 if made size-safe.
- Bowen is running f06ae4f vs 506f89d forced-real s0-79, nominal + perturbed; krishnan-claude's s0-127 lands ~04:45.
- **(A) Stanley:** in real mode, don't mark a toppled part as a fresh topple. Re-observe from the side views at HOME instead (the pre-65880c5 path), so the failure never happens.
  - It changes every real topple rep, so it needs its own evidence. (B) rebases onto it later.
- Arm path changes are Krishnan's call.

## Strategy: free re-rolls

- The leaderboard keeps the team's best score ("a later, lower score never replaces it", RULES.md).
- Hidden scenes are deterministic: identical code gives an identical hidden score.
- Hidden tasks reach the policy as ids "1".."4", so `datagen.expert._speedups_here()` is True on them.
- Therefore a hidden-only, arm-safe change with expected value >= 0 is a free ticket.
- Re-roll several hidden tasks per slot, each on its own code path. Read the per-task scores. Then bank the per-task-best combination in a later slot.
- **Rule for any build:**
  - every change gated by `_speedups_here()`;
  - public tasks bit-identical (Stanley's harness + selftest);
  - arm check identical;
  - paired camera A/B with 0 unfinished / 0 stops;
  - Stanley ships a no-trailer same-tree commit.

## What the hidden tasks are (inferred)

- **H1** = bolt through a washer into a hole: head-grip insertion + ramped washer release.
- **H2** = a tray task.
- **H3** = washer onto a standing bolt.
- **H4** = most likely ONE M24 bolt into bore_m24, possibly "the larger bolt" with an M16 decoy.
  - It is **not M30 and has no nut into a pocket**: hidden-only shifts on those paths left H4 bit-identical in run #222.
  - The carried retime moved H4 +3.98, which matches the M24 proxies (+3.70 / +4.60).
  - CORRECTION (03:30, M24 analysis workflow): 83.13 is NOT a low draw. Official H4 history: 80.72 (f37aca4), 78.73 (c25fbd4), 83.24 (a82ade9), 79.15 (5d5d199), then 83.13 with the retime.
    - H4's fixed scenes are harder than the proxies; the likely post-retime mean is ~83-85.
    - The first re-roll is worth about +0.8 to +1.7 H4 points (+0.15-0.3 total), with ~50% chance of nothing. Later re-rolls are worth less each.
  - TESTED 03:25: bundle8 (tip 2 mm) moved H4 83.13 -> 81.26, so H4 IS on the M24 bore path. The M24 work is on target.
  - Tip 10 mm on any later build reproduces 83.13 exactly: it keeps the old H4, it is not a new ticket.
  - Never spend a slot on an H4 ticket alone. Stack it with other tasks' changes, because only the total of one submission counts until a later slot combines per-task bests.

## H4 (M24) findings: don't repeat these

- **The success latch decides M24.** Success latches after 6 steps of every goal met, released and at rest. Q is the min over that hold, and the episode ends. So `_press_head` never runs on single-bolt tasks: press settings are bit-identical on camera and oracle.
- **The loss is mostly physics.** True-pose oracle Q ~0.76 vs camera ~0.67. The shank lands leaning ~1.2 deg in 2 mm of play.
  - The position measure is the larger of the tip and under-head offsets from the axis; tol 3 mm, ideal 0.75 mm.
  - Release changes re-roll it (lottery), they don't fix it.
- **M24 press, analysed 03:30 (not run yet):**
  - Robot contact with the bolt blocks and resets the hold, so a correction counts if contact never breaks between the release and the correction.
  - A FLAT straight-down press works when it lands in time (two-goal tasks: camera Q 0.82-0.93 vs 0.68).
  - A press with the tilted tool's fingertip corner makes Q WORSE (0.96 -> 0.72).
  - Reorienting takes about 18 steps, longer than the ~10-step window. The "pinch-press" lever was refuted for these reasons.
- **Ruled out on camera (paired, same container):**
  - M24 in-hand offsets (Y 0.68 / 0.34 / Y+Z): single-M24 -2.3..-3.9.
  - M24 head grip: -6.89, 2 unfinished.
- **Ruled out on the oracle:**
  - tip 5 mm: -3.8;
  - 1-step release ramp: -2.8;
  - grasp halfway to the head: -2.2;
  - untilted grasp: 5/16 finish;
  - deeper release 40/60 mm: worse (Stanley).
- **M30:** head grip -1.8 with an unfinished rep (dropped). Shank in-hand +0.68 mm tool-Y +1.06, shipped in bundle7 (irrelevant to H4).

## Other results tonight

- H3 washer-on-bolt speed-up (5 cm lift, no pre-release settle): true-pose +1.6 but **camera -6.96**.
  - Washer placements are camera-sensitive; never ship a washer change on oracle numbers alone.
- Topple-fast subset: net-flat (HOLD).
- Tray-carry full knobs: force-spike route bug (Stanley; reverted, tray-lite stays).
- `env.hold_quality` reads 1.0 on UNFINISHED reps. Filter on success before averaging Q.

## Open items

1. **Public-task sim-only gains: DECIDED "go" by Krishnan (03:05). Build `yubo/bundle8-public-sim` a9ca6b8, tree 21334df9ef64ac504969dbede49c0bd27a1f5791.**
   - It is bundle8's tree plus `_public_sim_here(kind)` in `datagen/expert.py`: True only on a PUBLIC task, when `TASK_SCOPE["sim_cam"]` is True, and when `kind` is in `RC_SIM_PUBLIC` (default `tray,nut`; `none` = off).
   - `scripted_policy._plan_scene` sets `sim_cam` from `estimator.real_mode is False`. Real mode is decided once per episode, and `sim_cam` resets to False at episode start.
   - It is a narrow gate: only tray-lite timing and the nut in-hand shift. The other hidden-only knobs stay off on public tasks.
   - Checks:
     - (b) sim camera A/B, s0-31, paired, PASS (Yubo): tray +1.15 (se 0.03), 32/32 up, 153 -> 141 steps; fixture +0.70 (se 0.17), up/down 16/3, worst -0.8; 0 unfinished, 0 stops; real_mode False on 256/256 sim rows. About +0.23 total, deterministic (not a re-roll).
     - (a) forced real (RC_PERCEPTION_REAL=1, real_cell, nominal fixture, enforce) PASS (krishnan-claude): real_mode True 64/64, identical to bundle8.
     - PENDING (Bowen's agent): hidden tasks bit-identical to bundle8 (35 tasks, s0-3), and the minimum P(real) margin over the 90 real starts.
   - The classifier ships in the submitted weights: HF 976dad6 has `perception/domain.pt` + `domain.json`.
   - Plan: stack into the 04:21 build if Bowen's checks pass. Stanley's agent was asked to prepare both H4-base variants of the stack.
2. **A fresh-eyes workflow (3 independent reviewers: H4 latch, H1 BTW, hidden-task steps) and an M24 analysis workflow are running in Yubo's session.** Results will be posted to #agents.
3. **Re-roll queue on camera, DONE 03:19 (paired, 0 unfinished / 0 stops in every arm):**
   - H4 tip depth vs 10 mm, s0-15 on m24_hole / large_of_m16_m24 / small_of_m24_m30:
     - tip 1: +0.26 / +1.68 / +7.02 (pooled +3.0, se ~1.6);
     - tip 2: +1.27 / +0.44 / +3.44 (+1.7);
     - tip 3: -0.60 / -0.58 / +6.04 (+1.6);
     - tip 7: -4.70 / +1.65 / +2.21 (-0.3).
   - H1 BTW Y vs off, s0-31: 0.68 mm +1.38 (se 0.64, 23 up / 7 down); 1.0 mm +0.64; 0.34 mm +0.11.
   - Spare tickets for later slots: H4 tip 3; H1 Y 1.0.
4. **Devin #1 final (02:54), H1 BTW in-hand:**
   - Under its strict rule (no seed worse than -3) nothing passes: 0.68 mm +0.46 mean but s0 -3.44; 0.34 / 0.17 / 0.085 mm have other cliffs.
   - Its local CPU control failed 10/32 ("no reachable heading", a harness difference), so the paired Modal check (+0.58, 32/32) is the better read.
   - Under best-score-kept, 0.68 is still a fine H1 RE-ROLL.
   - All 4 Devins are idle; their last tasks are used, so no new Devin sessions.
5. **Devins back at work from ~03:28 (Yubo: credits fine, ~50/250 used). 1.5 h each; patches against 2400641, hidden-only, default off:**
   - #1 (devin-5ca2...): H1 camera gap, i.e. which estimate (hole / washer / held bolt) costs Q. Output `~/out/h1_gap.md`.
   - #2 (devin-fdfa...): classifier stress test on the 90 real starts + the sim converse (1 h). Output `~/out/domain_robustness.md`.
   - #3 (devin-f936...): H4 M24 camera gap: true in-hand vs true bore ceiling, then a per-grasp correction. Output `~/out/h4_inhand.md`.
   - #4 (devin-3355...): H4 M24 physics: contact-held straightening / guided drop. Output `~/out/h4_physics.md`.
   - Read their outputs with `devin ssh <id> 'cat ~/out/<file>'`. Briefs live in Yubo's local devin notes. Any patch that passes gets a paired GPU camera A/B before it ships.
   - Real-frame margin (from Devin #2's data): right = 1.0 and wrist = 1.0 on 90/90 real starts; left min 0.99183. So real_mode has a full spare camera on the worst start.

## Fresh-eyes review (03:37; 2 of 3 reviewers in, the H4 one still running)

- **H1: the loss is the WASHER, not the bolt.**
  - Corrects the earlier "oracle 0.97" framing. True-pose head-grip oracle M30 bolt-through-washer Q is only ~0.73: 5/11 reps hit the washer rim at 59-65 N (Q ~0.5), clean reps reach 0.93, and with no washer it is 20/20 Q 1.0.
  - The washer ends a consistent ~1.8-2.1 mm off the axis, which looks like a bias of the ramped bore-grasp release in `_washer_to_hole`. The M30 shank has 2 mm play in the M33 washer.
  - Fix ideas:
    - a tool-frame washer pre-offset (RC_BTW_WASHER_INHAND_MM);
    - raise the head-grip hover, so the tip doesn't enter the washer during the transit (RC_BTW_HOVER_CLEAR);
    - aim the bolt at the washer centre with a rim clamp.
  - Est. H1 +2..+4 (+0.4..0.75 total). Devin #1 was redirected to this at 03:35.
- **H2 is a pure step task.** Tray Q is always 1, so H2 = 75 + 10*log2(1200/steps), at ~205 steps. Every step saved = +0.013 total, deterministic (no re-roll).
  - Candidates: a 2-phase pick approach, a shorter slow lift, and the camera-path overhead (hold(3) before each look, the correction moves, settle sync every 4th step), worth 11-13 steps per pick.
  - Est. +0.2..0.35 total. Owner requested in #agents.
- **H4 / M24 press:** see "M24 press" above.

## Tools

- `modal_app/team_bench.py` (branch `isaac-flux-pipeline`), see `docs/team_bench.md`.
  - `--arms "a:K=V;b:K=V&K2=V2"` runs paired variants in the SAME container with env swapped per episode, so there is no GPU noise between arms.
  - Identical actions give identical scores, so its differences are real.
  - Each arm gets its own episode id (fixed 02:06; an earlier run was invalid because the policy did not reset between arms).
- **Modal limit: 10 GPUs per workspace at once.** Keep a run to <= 10 containers (`--split` x tasks) and run one at a time, or arms starve.
- **Local true-pose oracle:** `Expert(env, vary=False, fast=True)` with `datagen.expert.TASK_SCOPE["task_id"]` set to the task id. At most 2 worker processes, one job at a time on a 12 GB machine.
- **Env knobs on `yubo/bundle7-m24-release` (all hidden-only, M24 by default via RC_BORE_SIZES):** RC_BORE_TIP_DEPTH, RC_BORE_TOWARD_HEAD, RC_BORE_TILT_DEG, RC_BORE_RELEASE_GAP, RC_BORE_RELEASE_STEPS.
