"""Diagnostic wrapper around the official scripts/rollout.py (read-only).

Runs scripts/rollout.py unchanged via runpy. It only wraps env.step / env.reset of
the created env to read the scene after every step: hand, both cups, finger opening,
gripper command and arm command lead. Actions, resets, success checks and the
rollout log are untouched.

Usage (from the repo dir, sim env active):
  python ../rollout-diag.py --diag-out ../diagnostics/x.jsonl <normal rollout.py args>
"""
import json, math, os, runpy, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

out = None
if '--diag-out' in sys.argv:
    i = sys.argv.index('--diag-out')
    out = Path(sys.argv[i + 1]).resolve()
    del sys.argv[i:i + 2]
if out is None:
    out = HERE / 'diagnostics' / f"rollout-diag-{time.strftime('%Y%m%d-%H%M%S')}.jsonl"

import gymnasium as gym

_make = gym.make


def _attach(env):
    import torch
    from cup_diag import CupDiag
    st = dict(diag=None, ep=-1, step=0, prev=None, active=False)
    header = dict(source='rollout-diag', argv=sys.argv[1:],
                  trace_cols=['step', 'hand_xyz', 'blue_xyz', 'pink_xyz', 'width', 'grip_cmd',
                              'arm_lead', 'action_delta', 'blue_up'])
    orig_step, orig_reset = env.step, env.reset

    def begin():
        if st['diag'] is None:
            st['diag'] = CupDiag(env, out, header)
            print(f'[diag] per-step diagnostics: {out}', flush=True)
        st['ep'] += 1
        st['step'] = 0
        st['prev'] = None
        st['active'] = True
        st['diag'].start(st['ep'])
        st['diag'].a['trace_full'] = []

    def end(status, success):
        d = st['diag']
        if d is None or not st['active']:
            return
        st['active'] = False
        rec = d.finish(st['step'], success, status='done' if status != 'aborted' else status)
        if rec is not None:
            rec['rollout_status'] = status
            d._write(rec)
            print(f"[diag] episode {st['ep']}: {status} label={rec['label']} flags={rec['flags']} "
                  f"lift_step={rec['lift_step']} release_step={rec['release_step']} "
                  f"end_offset={rec['end']['offset']}", flush=True)

    def reset(*a, **k):
        if st['active']:
            end('aborted', False)
        r = orig_reset(*a, **k)
        try:
            begin()
        except Exception as e:
            print('[diag] start failed:', repr(e), flush=True)
        return r

    def step(action):
        # Read the arm lead before stepping: command vs current joint positions.
        d = st['diag']
        r = orig_step(action)
        if d is None or not st['active']:
            return r
        term, trunc = r[2], r[3]
        st['step'] += 1
        if bool(term[0]) or bool(trunc[0]):
            # The env auto-resets inside this step; the last pre-reset snapshot is kept in d.last.
            end('succeeded' if bool(term[0]) else 'timeout', bool(term[0]))
            # Count the next auto-reset episode only if rollout keeps stepping (it does not with num_envs=1).
            return r
        try:
            act = action.detach().float().cpu()
            d.update(st['step'], act)
            s = d.last
            lead = float((act[0, :7] - d.robot.data.joint_pos[0, d.arm].cpu()).abs().max())
            delta = 0.0 if st['prev'] is None else float((act[0, :7] - st['prev']).abs().max())
            st['prev'] = act[0, :7].clone()
            d.a['trace_full'].append([st['step'], [round(x, 4) for x in s['hand']],
                                      [round(x, 4) for x in s['blue']], [round(x, 4) for x in s['pink']],
                                      round(s['width'], 4), round(float(act[0, 7]), 3), round(lead, 4),
                                      round(delta, 5), round(s['blue_up'], 4)])
        except Exception as e:
            print('[diag] step trace failed:', repr(e), flush=True)
            st['active'] = False
        return r

    env.step, env.reset = step, reset


def make(*a, **k):
    env = _make(*a, **k)
    try:
        _attach(env.unwrapped)
    except Exception as e:
        print('[diag] attach failed:', repr(e), flush=True)
    return env


gym.make = make
sys.argv[0] = 'scripts/rollout.py'
runpy.run_path('scripts/rollout.py', run_name='__main__')
