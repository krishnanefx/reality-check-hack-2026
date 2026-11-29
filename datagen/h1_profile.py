"""Modal-only H1 phase profiling and paired oracle evaluation."""
from __future__ import annotations
import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import numpy as np


def instrument(knob):
    from datagen.expert import Expert, JointDelta
    names = ('_topple_bolt', '_drop_tilted', '_push_over', '_pick', '_pick_at', '_place',
             '_washer_to_hole', '_bolt_to_hole_by_head', '_transit', '_move', '_hold',
             '_settle', '_set_grip')
    for name in names:
        original = getattr(Expert, name)
        def wrapper(self, *args, _original=original, _name=name, **kwargs):
            start = getattr(self, '_trace_tick', 0)
            event = {'phase': _name, 'start': start, 'depth': getattr(self, '_trace_depth', 0)}
            if args and isinstance(args[0], str):
                event['part'] = args[0]
                if _name == '_pick':
                    event['fresh_at_entry'] = args[0] in getattr(self, '_fresh_topple', set())
                    event['axis_at_entry'] = self.pose(args[0])[1][:, 0].tolist()
                    event['h1_gate'] = getattr(self, '_h1_sim', lambda *_: False)(args[0], knob)
                    truth = getattr(self, '_trace_truth_env', None)
                    if truth is not None and self.part(args[0]).shape == 'bolt':
                        event['scene_at_entry'] = {
                            n: {'pos': truth.part_pose(n)[0].tolist(),
                                'axis': truth.part_pose(n)[1][:, 0].tolist(),
                                'part_id': obj.part.part_id}
                            for n, obj in truth._parts.items()}
                        event['contacts_at_entry'] = [
                            (truth.model.geom(c.geom1).name, truth.model.geom(c.geom2).name, float(c.dist))
                            for c in truth.data.contact if 'bolt' in str(truth.model.geom(c.geom1).name)
                            or 'bolt' in str(truth.model.geom(c.geom2).name)]
            if _name in ('_move', '_transit'):
                event['from'] = np.round(self.tcp()[0], 4).tolist()
                event['to'] = np.round(args[0], 4).tolist()
                event['q_from'] = self.q.copy()
            self._trace_depth = event['depth'] + 1
            try:
                return (yield from _original(self, *args, **kwargs))
            finally:
                self._trace_depth = event['depth']
                event['end'] = getattr(self, '_trace_tick', 0)
                event['steps'] = event['end'] - start
                if _name == '_pick' and args and self.part(args[0]).shape == 'bolt':
                    estimate_pos, estimate_rot = self.pose(args[0])
                    event['estimated_pos_after'] = estimate_pos.tolist()
                    event['estimated_axis_after'] = estimate_rot[:, 0].tolist()
                    truth = getattr(self, '_trace_truth_env', None)
                    if truth is not None:
                        matches = [n for n, obj in truth._parts.items()
                                   if obj.part.part_id == self.part(args[0]).part_id]
                        if len(matches) == 1:
                            truth_pos, truth_rot = truth.part_pose(matches[0])
                            event['true_pos_after'] = truth_pos.tolist()
                            event['true_axis_after'] = truth_rot[:, 0].tolist()
                if 'q_from' in event:
                    event['joint_travel'] = np.round(np.abs(self.q-event.pop('q_from')), 3).tolist()
                self._trace_events.append(event)
        setattr(Expert, name, wrapper)
    original_act = Expert.act
    def act(self, *args, **kwargs):
        if not hasattr(self, '_trace_events'):
            self._trace_events, self._trace_tick = [], 0
        result = original_act(self, *args, **kwargs)
        if isinstance(result, JointDelta):
            self._trace_tick += 1
        return result
    Expert.act = act


def main():
    from datagen.tasks import task_catalog
    from datagen.eval_expert import parse_seeds
    from datagen.test_scripted_policy import Oracle
    from perception.test_closed_loop import run_episode
    from policy.scripted_policy import RCScriptedPolicy
    from rc_engine.tasks.tabletop import TabletopEnv
    p=argparse.ArgumentParser()
    p.add_argument('--seeds', default='0-63')
    p.add_argument('--count', type=int, default=3)
    p.add_argument('--out', default='/vol/eval/h1-profile.json')
    p.add_argument('--paired', action='store_true')
    p.add_argument('--knob', default='RC_H1_FRESH_HEAD')
    p.add_argument('--leaning-only', action='store_true')
    p.add_argument('--camera', default='')
    p.add_argument('--task', default='sim_bolt_through_washer')
    p.add_argument('--set-env', action='append', default=[], metavar='KEY=VALUE')
    a=p.parse_args()
    for entry in a.set_env:
        key, value = entry.split('=', 1)
        os.environ[key] = value
    os.environ['RC_SAFETY_STOP']='enforce'
    instrument(a.knob)
    if a.task.startswith('var_'):
        from datagen.h1_variants import task
        definition=task(a.task)
    else:
        definition=task_catalog()[a.task]
    env=TabletopEnv(definition)
    env.render=False
    # Diagnostic ground truth is read only by the trace wrapper, never policy logic.
    from datagen.expert import Expert
    Expert._trace_truth_env = env
    rows=[]
    selected=0
    for seed in parse_seeds(a.seeds):
        env.reset(seed, {'profile':'public'})
        pid=env._parts['bolt'].part.part_id
        axis=float(env.part_pose('bolt')[1][2,0])
        if (not a.paired or a.leaning_only) and (pid != 'bolt_m30x100' or not (0.6 <= abs(axis) < 0.97)):
            continue
        for arm in ('off','on') if a.paired else ('off',):
            os.environ[a.knob]='1' if arm=='on' else '0'
            pol=RCScriptedPolicy()
            if a.camera:
                from policy.perception import load_estimator
                pol.estimator=load_estimator(a.camera, device='cpu')
            else:
                pol.estimator=Oracle(env)
                pol.estimator.real_mode=False
            log=io.StringIO()
            with contextlib.redirect_stdout(log):
                pol.load()
                r=run_episode(env,pol,a.task,seed,{'profile':'public'})
            r.update(arm=arm, knob=a.knob, env_overrides=a.set_env, bolt_id=pid, axis_z=axis, phases=sorted(pol.expert._trace_events,key=lambda e:(e['start'],e['depth'])),
                     protective_stop=getattr(env,'protective_stop',None), planner_log=log.getvalue())
            from datagen.expert import TASK_SCOPE
            r['scope']=dict(TASK_SCOPE)
            rows.append(r)
            print('EPISODE '+json.dumps(r,default=str),flush=True)
        selected+=1
        if a.count and selected>=a.count:
            break
    Path(a.out).parent.mkdir(parents=True,exist_ok=True)
    Path(a.out).write_text(json.dumps(rows,default=str))
    env.close()

if __name__=='__main__':
    main()
