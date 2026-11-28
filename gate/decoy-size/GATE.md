# Decoy size paired gate

- Code baseline: `02a406fd6aa6fc5028fb5955d904e2df2d95294b` (`origin/stanley/next`).
- Code candidate: `54122de25cf55c07c36d316d8d5fb109723b1acb`, one commit directly on the baseline. Import the exact ref from `decoy-size.bundle`; the branch must not be pushed before the gate is positive.
- Weights for both: `Stanleyhoo1/rc-scripted@976dad6570f98183ce76411530520d5a1fc3dfcf`.
- Engine: published participant kit `a4979fcf6edbb147c6e76ac9f7c1f22112e00589`. Image: `ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4`.
- Pin `NVIDIA A100-SXM4-40GB` for both arms (`A100-40GB` Modal selector). If unavailable and using the RTX PRO fallback, change and verify the GPU name check in both arms before starting. Use `RC_SAFETY_STOP=enforce`, `max_containers=60`, and run one app at a time.
- `episodes.json`: the 35 standard tasks plus all six `hx_*` in public variation with `room=real_cell`, seeds 0–15; 33 `var_*` and six `hx_*` on public variation seeds 0–15; both official public tasks on public variation seeds 0–31; tie (both input orders), lone size-up and distinct-size-up control on the fixture, seeds 0–15 in each room setting. Keep real-mode auto detection enabled in both arms.
- Task provenance: `var_*` from `expert/planner/variants.py` at bench commit `08bddb7aafbc3e5e56c4ee0bd77ff8379590d71b` (blob `cfacec8eeeaaaf4bdce224a58f60d8bfcc220f55`); `hx_*` from `tasks/hx/` at `e8950a0ae4cd02d875956f10cfb2f736f43df2ae`; public task files from the pinned engine. Harness catalog also imports `datagen/tasks.py` from `4138b2ffe3687b783f4d2bab31c3ae54d7b78f1f`.

Use `team-bench-08bddb7.patch` for the uncommitted harness changes, or port the scenario, room, and audit hooks to the receiver's bench. Use worktree names `decoy-size-base` and `decoy-size` under `RC_TEAM_WORKTREES`:

```sh
modal run modal_app/team_bench.py --policy decoy-size-base --episode-manifest /path/to/episodes.json --output-dir /path/to/fresh-gate
# Check the first app has stopped before running the candidate.
modal run modal_app/team_bench.py --policy decoy-size --episode-manifest /path/to/episodes.json --output-dir /path/to/fresh-gate
```

Match all 1,472 episode keys per arm and exclude no unreported harness errors. Report fault-injection coverage at first plan and compare fault outcomes on matched applied pairs; the hook changes labels and canonical endpoints while preserving the detector's raw endpoints. Report task/profile finishes, mean score, protective stops, cumulative in-process `/act` seconds vs 90 s, simulated seconds, final goal-relative position/axis errors (mm/deg), peak flange speed (flag any new >0.5 m/s), bilateral decoy contacts and measurement-use counts. Repeat any lower-scoring public seed on the same code before deciding whether it regressed.
