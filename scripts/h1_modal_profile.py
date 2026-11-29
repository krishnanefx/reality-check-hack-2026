"""Run H1 paired phase profiles on Modal; never starts a local simulator.

RC_CL_SNAPSHOT=/path/to/worktree ~/.venvs/rc-modal/bin/python scripts/h1_modal_profile.py \
    --harness-root /path/to/main/repo --name h1-camera --seeds 0-15 16-31 32-47 48-63 \
    --extra '--task var_bolt_through_washer --knob RC_H1_FRESH_HEAD --camera /vol/export/cnxt-v6'

The harness root must contain the participant pack and weights_out/planner.
Omit --camera in --extra for oracle poses. Results go to rc-perception:eval/NAME-I.json.
"""
import argparse
from pathlib import Path
import shlex
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--harness-root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--name', required=True)
    parser.add_argument('--seeds', nargs='+', required=True)
    parser.add_argument('--extra', default='')
    args = parser.parse_args()
    sys.path.insert(0, str(args.harness_root))
    from perception.modal_closed_loop import app, run_module

    jobs = [('datagen.h1_profile', ['--paired', '--count', '0', '--seeds', seeds,
            '--out', f'/vol/eval/{args.name}-{i}.json', *shlex.split(args.extra)])
            for i, seeds in enumerate(args.seeds)]
    with app.run():
        for result in run_module.with_options(max_containers=4).starmap(jobs, order_outputs=False):
            print(result, flush=True)


if __name__ == '__main__':
    main()
