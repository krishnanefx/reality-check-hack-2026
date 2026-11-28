"""Analyse the pinned real-frame replay, without changing policy source or weights.

From the policy repo, with its audit venv active:
  RC_WEIGHTS_DIR=~/real-readiness/weights PYTHONPATH=.:rc_sdk OMP_NUM_THREADS=1 \
      OPENBLAS_NUM_THREADS=1 python ~/out/size_bias_tools.py measure
  # same environment for replay, then summarise
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path.home() / 'real-readiness/work'
OUT = Path.home() / 'out'
sys.path.insert(0, str(ROOT))

from audit import Capture, dry_run, observation, records
from measure import ANCHORS as RIGHT_ORIGINAL, calibration
from summarize import matched
from policy.perception import geometry as G
from policy.perception.estimator import Camera, SIDE_NOMINAL
from policy.perception.kinematics import RobotKin
from policy.scripted_policy import RCScriptedPolicy


LEFT_NAMES = ('block_top_00', 'block_top_11', 'block_top_01', 'foot_00',
              'foot_11', 'foot_01', 'tray_rim_0', 'tray_rim_1')
RIGHT_NAMES = ('block_top_00', 'block_top_10', 'block_top_11', 'foot_11', 'tray_rim_0', 'tray_rim_1')
MANUAL = {
    'left': {ep: dict(zip(LEFT_NAMES, points)) for ep, points in {
        0: [(369, 186), (201, 197), (280, 209), (427, 261), (204.5, 276), (354.5, 325.5), (427, 249), (354.5, 306)],
        33: [(369, 187), (201, 197), (280, 209), (427, 261), (204.5, 276), (354.5, 325.5), (427, 249), (354.5, 306)],
        54: [(363, 187), (193, 197), (271, 209), (419, 261), (196, 276), (343.5, 324.5), (419, 249), (343.5, 306)],
        89: [(361, 187), (191, 196), (270, 210), (417, 261), (194.5, 276), (342, 324.5), (417, 249), (342, 305.5)],
    }.items()},
    'right': {0: RIGHT_ORIGINAL, **{ep: dict(zip(RIGHT_NAMES, points)) for ep, points in {
        33: [(305.7, 131), (242, 150), (276, 221), (284.5, 261), (344.3, 150.6), (396, 211)],
        54: [(304, 132), (240, 151), (273, 222), (282.5, 263), (343, 152), (394, 212)],
        89: [(304, 132), (240, 151), (273, 222), (282.5, 263), (343, 152), (394, 212)],
    }.items()}},
}


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def points(anchors):
    xyz = G.fixture_keypoints_world(G.FIXTURE_NOMINAL)
    return xyz[[G.FIXTURE_KP_NAMES.index(k) for k in anchors]], np.array(list(anchors.values()))


def params(view, d):
    pos, rot = SIDE_NOMINAL[view]
    f = G.focal(G.SIDE_FOVY) * np.exp(d[6]) if len(d) == 7 else G.focal(G.SIDE_FOVY)
    return (pos + d[:3], rot @ Rotation.from_rotvec(d[3:6]).as_matrix(),
            float(np.degrees(2 * np.arctan(G.IMG_H / (2 * f)))))


def fit(view, samples, free_focal):
    def residual(d):
        return np.concatenate([(G.project(xyz, *params(view, d))[0] - uv).ravel() for xyz, uv in samples])
    return least_squares(residual, np.zeros(7 if free_focal else 6), loss='soft_l1', f_scale=2).x


def rms(deltas):
    return float(np.sqrt(np.mean(np.sum(deltas ** 2, axis=-1))))


def image_scale(nom, obs):
    n0, o0 = nom.mean(0), obs.mean(0)
    n, o = nom - n0, obs - o0
    scale = float(np.sum(n * o) / np.sum(n * n))
    shift = o0 - n0
    return dict(scale=scale, centroid_shift_px=shift.tolist(),
                scale_origin_intercept_px=(o0 - scale * n0).tolist(),
                nominal_rms_px=rms(nom - obs),
                scale_shift_rms_px=rms(n0 + shift + scale * n - obs))


def track_offsets(view):
    # Chroma isolates the same blue fixture from brown tabletop and grey parts.
    box = {'left': (195, 178, 431, 327), 'right': (235, 127, 402, 264)}[view]
    padding = 20
    images = sorted((ROOT / 'replay').glob(f'*-0000-{view}.jpg'))
    x1, y1, x2, y2 = box

    def plane(path):
        with Image.open(path) as im:
            a = np.asarray(im, dtype=np.float32)
        return np.clip((a[:, :, 2] - a[:, :, 0]) / (a[:, :, 2] + a[:, :, 0] + 20), 0, 1)

    template = plane(images[0])[y1:y2, x1:x2].copy()
    tracked = {}
    for image in images:
        area = plane(image)[y1-padding:y2+padding, x1-padding:x2+padding]
        response = cv2.matchTemplate(area, template, cv2.TM_CCOEFF_NORMED)
        _, score, _, (x, y) = cv2.minMaxLoc(response)
        tracked[int(image.name.split('-')[0])] = dict(shift=[x - padding, y - padding], score=score)
    assert sorted(tracked) == list(range(90))
    return tracked


def geometry():
    raw = {r['episode']: r for r in read(OUT / 'real_step_audit.jsonl') if r['frame'] == 0}
    result = {}
    for view, anchors in MANUAL.items():
        samples = {ep: points(a) for ep, a in anchors.items()}
        tracked = track_offsets(view)
        aligned = {ep: (xyz, uv - tracked[ep]['shift']) for ep, (xyz, uv) in samples.items()}
        pos, rot = SIDE_NOMINAL[view]
        by_frame = {}
        fits = {}
        for mode, free in [('pose', False), ('pose_focal', True)]:
            d = fit(view, list(aligned.values()), free)
            position, orientation, fovy = params(view, d)
            fits[mode] = dict(delta_xyz_mm=(1000 * d[:3]).tolist(),
                              delta_camera_local_rotvec_deg=np.degrees(d[3:6]).tolist(),
                              fovy_deg=fovy, focal_px=G.focal(fovy),
                              pos_world_m=position.tolist(), camera_to_world_R=orientation.tolist(),
                              pooled_rms_px=rms(np.concatenate([G.project(x, position, orientation, fovy)[0]-y
                                                                 for x, y in aligned.values()])))
        for ep, (xyz, uv) in samples.items():
            cam = raw[ep]['cameras'][view]
            native = G.project(xyz, np.array(cam['pos']), np.array(cam['R']), cam['fovy'])[0]
            nom = G.project(xyz, pos, rot, G.SIDE_FOVY)[0]
            by_frame[ep] = dict(n=len(xyz), **image_scale(nom, uv), native_rms_px=rms(native - uv))
            for mode, free in [('pose', False), ('pose_focal', True)]:
                d = fit(view, [s for i, s in aligned.items() if i != ep], free)
                c = fits[mode]
                shift = np.array(tracked[ep]['shift'])
                pred = G.project(xyz, np.array(c['pos_world_m']), np.array(c['camera_to_world_R']), c['fovy_deg'])[0] + shift
                by_frame[ep][mode] = dict(pooled_fit_rms_px=rms(pred - uv),
                                           holdout_rms_px=rms(G.project(xyz, *params(view, d))[0] + shift - uv),
                                           holdout_fovy_deg=params(view, d)[2],
                                           fitted_uv=pred.tolist())
            by_frame[ep].update(manual_uv=uv.tolist(), nominal_uv=nom.tolist(), anchor_names=list(anchors[ep]))
        result[view] = dict(anchors=by_frame, fits=fits, tracked=tracked)
    return result


def correction_patch(est, fit_data, mode, min_track_score):
    native_cameras, native_solve, native_decode = est.cameras, est._solve_cams_fixed, est._decode
    trace = {}

    def camera(view):
        c = fit_data[view]['fits'][mode]
        pos, rot, fovy = np.array(c['pos_world_m']), np.array(c['camera_to_world_R']), c['fovy_deg']
        track = fit_data[view]['tracked'][trace['episode']]
        if track['score'] < min_track_score:
            return None
        xyz = G.fixture_keypoints_world(G.FIXTURE_NOMINAL)
        xyz = xyz[[G.FIXTURE_KP_NAMES.index(k) for k in MANUAL[view][0]]]
        uv = G.project(xyz, pos, rot, fovy)[0] + track['shift']

        def residual(d):
            return (G.project(xyz, pos + d[:3], rot @ Rotation.from_rotvec(d[3:]).as_matrix(), fovy)[0] - uv).ravel()

        d = least_squares(residual, np.zeros(6)).x
        return Camera(view, pos + d[:3], rot @ Rotation.from_rotvec(d[3:]).as_matrix(), fovy, False)

    def cameras(q):
        cams = native_cameras(q)
        if est.real_mode:
            trace['correction'] = {view: cam for view in fit_data if (cam := camera(view)) is not None}
            cams.update(trace['correction'])
        return cams

    def solve(obs, pose):
        if not est.real_mode:
            return native_solve(obs, pose)
        known = trace['correction']
        return {**native_solve([o for o in obs if o[0].name not in known], pose), **known}

    def decode(*args):
        fixture, detections = native_decode(*args)
        trace[args[2].name] = [(d.uv.tolist(), G.PART_IDS[int(np.argmax(d.cls))]) for d in detections]
        return fixture, detections

    est.cameras, est._solve_cams_fixed, est._decode = cameras, solve, decode
    return trace


def replay(fit_data, mode, run_name, min_track_score):
    p = RCScriptedPolicy()
    p.load()
    trace = correction_patch(p.estimator, fit_data, mode, min_track_score)
    p.estimator = Capture(p.estimator)
    kin = RobotKin()
    orig = {s['row']['episode']: s for s in read(ROOT / 'matched.jsonl')}
    right_reference, _ = calibration()
    with (ROOT / f'size_bias_{run_name}.jsonl').open('w') as f:
        for e, rs, tasks, prov, _ in records():
            r = rs[0]
            ep = r['episode_index']
            assert r['frame_index'] == 0
            trace.clear()
            trace['episode'] = ep
            obs = observation(e, r, tasks[r['task_index']], prov, kin)
            p._last_obs = obs
            p._start(obs)
            scene = p.estimator.scene
            assert p.estimator.real_mode and all(k in trace for k in ('left', 'right'))
            parts = [dict(part.as_dict(), pixels={d.cam: d.uv.tolist() for d in part.detections})
                     for part in scene.parts]
            plan = dry_run(p) if p.goals else {'status': 'no_goals'}
            row = dict(episode=ep, parts=parts, plan=plan, goals=[g.__dict__ for g in p.goals],
                       per_view={k: trace[k] for k in ('left', 'right')},
                       cams={k: dict(pos_m=c.pos.tolist(), camera_to_world_R=c.R.tolist(), fovy_deg=c.fovy)
                             for k, c in trace['correction'].items()})
            v = orig[ep]['visual']
            target, extra = matched(row, v, right_reference)
            print(json.dumps(dict(row=row, visual=v, target=target, extra=extra)), file=f, flush=True)


def ratio_stats(rows, raw=None):
    stats = defaultdict(list)
    output = []
    for s in rows:
        ep, t, v = s['row']['episode'], s['target'], s['visual']
        ref = v['visual_part_id']
        ratio = None
        views = {}
        if ref and t and G.PARTS[ref]['kind'] == t['kind']:
            ratio = t['size'] / G.PARTS[ref]['size']
            stats[(v['size_basis'], ref, 'fused')].append(ratio)
            stats[(v['size_basis'], ref, '+'.join(t['views']))].append(ratio)
            if raw is not None:
                for cam, uv in t['pixels'].items():
                    candidates = raw[ep]['per_view'][cam]
                    dist = [np.linalg.norm(np.array(uv) - px) for px, _ in candidates]
                    i = int(np.argmin(dist)) if dist else None
                    assert i is not None and dist[i] < .05, (ep, cam, uv, dist)
                    pid = candidates[i][1]
                    views[cam] = pid
                    if G.PARTS[pid]['kind'] == G.PARTS[ref]['kind']:
                        stats[(v['size_basis'], ref, f'raw {cam}')].append(G.PARTS[pid]['size'] / G.PARTS[ref]['size'])
        output.append(dict(episode=ep, basis=v['size_basis'], reference=ref, predicted=t['part_id'] if t else None,
                           ratio=ratio, per_camera=views))
    report = [{'basis': b, 'reference': p, 'group': c, 'n': len(vals), 'mean': float(np.mean(vals)),
               'population_sd': float(np.std(vals)), 'values': dict(Counter(round(v, 6) for v in vals))}
              for (b, p, c), vals in sorted(stats.items())]
    return report, output


def counts(rows):
    out = Counter()
    for s in rows:
        r, t, v = s['row'], s['target'], s['visual']
        out['plan_' + r['plan']['status']] += 1
        if t is None:
            out['missing'] += 1
        elif t['kind'] != v['kind']:
            out['wrong_kind'] += 1
        elif v['visual_part_id'] and t['part_id'] != v['visual_part_id']:
            out['size_' + v['size_basis']] += 1
        out['episodes_with_extra'] += bool(s['extra'])
        out['extra_total'] += len(s['extra'])
        for e in s['extra']:
            out['extra_' + '+'.join(e['views'])] += 1
        if r['goals']:
            if not t or not any(g['part'] == t['name'] for g in r['goals']):
                out['wrong_goal_part'] += 1
            if v['terminal_seat'] not in ('occluded', 'unknown') and not any(
                    g['seat'] == v['terminal_seat'] for g in r['goals']):
                out['wrong_goal_seat'] += 1
    return dict(out)


def summarise(run_name):
    baseline = read(ROOT / 'matched.jsonl')
    rerun = read(ROOT / f'size_bias_{run_name}.jsonl')
    assert len(baseline) == len(rerun) == 90
    assert [s['row']['episode'] for s in baseline] == [s['row']['episode'] for s in rerun] == list(range(90))
    groups, episode_ratios = ratio_stats(baseline, {s['row']['episode']: s['row'] for s in rerun})
    after_groups, _ = ratio_stats(rerun)
    change = {}
    for b, a in zip(baseline, rerun):
        bp, ap = b['target'], a['target']
        b_id, a_id = (bp or {}).get('part_id'), (ap or {}).get('part_id')
        b_out, a_out = b['row']['plan']['status'], a['row']['plan']['status']
        if (b_id, b_out, len(b['extra'])) != (a_id, a_out, len(a['extra'])):
            change[b['row']['episode']] = dict(before=(b_id, b_out, len(b['extra'])),
                                               after=(a_id, a_out, len(a['extra'])))
    return dict(baseline=counts(baseline), corrected=counts(rerun), changes=change, baseline_size_groups=groups,
                corrected_size_groups=after_groups, per_episode_ratios=episode_ratios,
                camera_coverage=dict(Counter(view for s in rerun for view in s['row']['cams'])))


def verify():
    runs = {name: read(ROOT / f'size_bias_{name}.jsonl')
            for name in ('pose', 'pose_focal', 'pose_focal_0.7')}
    assert all([s['row']['episode'] for s in r] == list(range(90)) for r in runs.values())
    assert all(set(s['row']['cams']) == {'left', 'right'} for s in runs['pose_focal_0.7'])
    assert all([[s['row']['per_view'] for s in r] == [s['row']['per_view'] for s in runs['pose']]
                for r in runs.values()])
    print('90/90 starts in each replay; 90/90 both cameras corrected in the all-tracked run')
    print('Raw per-view peak coordinates and winning class IDs identical across all 3 calibration runs')
    for name in runs:
        s = summarise(name)
        print(name, s['camera_coverage'], s['corrected'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('measure', 'replay', 'summarise', 'verify'))
    parser.add_argument('--mode', choices=('pose', 'pose_focal'), default='pose')
    parser.add_argument('--min-track-score', type=float, default=.8)
    args = parser.parse_args()
    run_name = args.mode if args.min_track_score == .8 else f'{args.mode}_{args.min_track_score:g}'
    if args.command == 'measure':
        data = geometry()
        print(json.dumps(data, indent=2))
    elif args.command == 'replay':
        replay(geometry(), args.mode, run_name, args.min_track_score)
    elif args.command == 'summarise':
        print(json.dumps(summarise(run_name), indent=2))
    else:
        verify()
