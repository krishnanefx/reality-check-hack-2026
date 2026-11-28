# 49 hidden-style suites (hx_/rt_/x_) for team_bench

Load with team_bench.py on this commit:

    export RC_SUITES=$PWD/gate/suites RC_PACK_ENGINE=<kit>/engine RC_TEAM_WORKTREES=<worktrees>
    modal run modal_app/team_bench.py --policy <name> --tasks "$(ls gate/suites | grep json$ | paste -sd, -)" --seeds 0-7 --per 2

Each .json is a TableTask pack (TableTask.from_pack). Caveat: 25 suites spawn a part at x > 0.90
(0.93,-0.34 / 0.94,0.17), which is outside one or both side cameras' view, so their failures are
spawn placement rather than policy. Telemetry and test specs only; no organiser kit files.
