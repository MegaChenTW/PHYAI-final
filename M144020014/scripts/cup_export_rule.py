"""P2 (handoff §3.2): export decisions for V7.8-C2 auto recordings.

Two decisions are computed for every attempt from the same record; record-cups.py applies only the one chosen
with --export-mode. Control commands and raw diagnostics do not depend on this module.

strict  the existing rule, unchanged: state machine done + --save-rule eval check, and no V7 reject reason
        (finish_checks() + the 1,200-step limit). Any phase 1/5 overshoot (reference or hand) rejects.
act     ACT training rule: same as strict, except that a phase 1/5 overshoot whose structured monitor summary
        says hand only (hand_violated and not ref_violated) is kept as a diagnostic instead of rejecting.
        Every other reject reason still rejects, an unrecognised reason rejects, and the conditions below must
        hold explicitly (missing data rejects):
          - controller variant V7.8-C2; state machine + eval check passed; diag label 'success'; lift seen,
            no drop in transit, no tipped cup, no sm/eval mismatch
          - all eight phases ran, none capped at 400 steps, total steps <= 1,200
          - phase 5 ended by the C2 settle rule (first C2 = settle step), not by the cap
          - cups' XY distance at place start <= 3 mm
          - no nominal reference past the goal (phases 1 and 5), no command past goal (cmd_check), no command step
            over the speed limit, no infeasible step
"""
import re

VERSION = 'p2-export-rule-1'
VARIANT = 'V7.8-C2'
PLACE_START_MAX_MM = 3.0
MAX_STEPS = 1200
N_PHASES = 8
SCURVE = {1: 'above_blue', 5: 'carry'}           # phase number (1-based) -> moves key
OVERSHOOT_RE = re.compile(r'^overshoot phase (\d+): ref (\S+) mm, hand (\S+) mm$')
BAD_FLAGS = ('blue_tipped', 'pink_tipped', 'blue_tipped_at_end', 'sm_eval_mismatch')


def _num(text):
    try:
        return float(text)
    except ValueError:
        return None


def classify(reason, moves):
    """One V7 reject reason -> (class, detail). class 'waived' only for a pure hand overshoot of phase 1/5
    whose message agrees with the structured monitor summary; everything else 'reject'."""
    m = OVERSHOOT_RE.match(reason)
    if not m:
        return 'reject', reason
    phase = int(m.group(1))
    if phase not in SCURVE:
        return 'reject', f'overshoot on unexpected phase {phase}'
    s = ((moves or {}).get(SCURVE[phase]) or {}).get('overshoot')
    need = ('ref_violated', 'hand_violated', 'max_ref_mm', 'max_hand_mm')
    if not isinstance(s, dict) or any(k not in s for k in need):
        return 'reject', f'phase {phase} overshoot without structured monitor summary'
    if _num(m.group(2)) != s['max_ref_mm'] or _num(m.group(3)) != s['max_hand_mm']:
        return 'reject', f'phase {phase} overshoot message disagrees with monitor summary'
    if s['ref_violated']:
        return 'reject', f'phase {phase} nominal reference past goal ({s["max_ref_mm"]} mm)'
    if not s['hand_violated']:
        return 'reject', f'phase {phase} overshoot reported but hand not past goal'
    return 'waived', dict(phase=phase, kind=SCURVE[phase], max_hand_mm=s['max_hand_mm'],
                          first_hand_over=s.get('first_hand_over'), max_hand_step=s.get('max_hand_step'))


def act_checks(record, steps):
    """Explicit ACT-rule conditions; returns the list of failed ones (empty = pass)."""
    bad = []
    if record is None:
        return ['diagnostic record missing']
    get = record.get
    variant = (get('v7') or {}).get('variant')
    if variant != VARIANT:
        bad.append(f'controller is not {VARIANT} (variant {variant})')
    if get('label') != 'success':
        bad.append(f'diag label {get("label")}')
    if get('lift_step') is None:
        bad.append('no lift recorded')
    if get('lost_step') is not None:
        bad.append(f'cup lost in transit at step {get("lost_step")}')
    flags = get('flags')
    if flags is None:
        bad.append('diag flags missing')
    else:
        bad += [f'flag {f}' for f in flags if f in BAD_FLAGS]
    if steps is None or steps > MAX_STEPS:
        bad.append(f'steps {steps} over {MAX_STEPS}')
    ps, capped = get('phase_steps'), get('capped')
    if ps is None or len(ps) != N_PHASES:
        bad.append(f'phases run {None if ps is None else len(ps)} of {N_PHASES}')
    if capped is None or capped:
        bad.append(f'capped phases {capped}')
    moves = get('moves') or {}
    settle = (moves.get('carry') or {}).get('settle') or {}
    if settle.get('mode') != 'c2' or settle.get('first_c2') is None or settle.get('settle_step') != settle.get('first_c2'):
        bad.append(f'phase 5 not ended by C2 (settle {settle or None})')
    ends = get('end_reasons')
    if not ends or len(ends) < 5 or ends[4] == 'cap':
        bad.append('phase 5 end reason missing or cap')
    for phase, key in SCURVE.items():
        s = (moves.get(key) or {}).get('overshoot')
        if not isinstance(s, dict) or 'ref_violated' not in s:
            bad.append(f'phase {phase} overshoot summary missing')
        elif s['ref_violated']:
            bad.append(f'phase {phase} nominal reference past goal')
    cmd = get('cmd_check')
    if not isinstance(cmd, dict) or 'cmd_violated' not in cmd:
        bad.append('cmd_check missing')
    elif cmd['cmd_violated']:
        bad.append(f'command past goal ({cmd.get("n_fails")} steps)')
    along = get('along')
    if not isinstance(along, dict) or 'n_step_over' not in along or 'infeasible' not in along:
        bad.append('along summary missing')
    else:
        if along['n_step_over']:
            bad.append(f'command step over limit ({along["n_step_over"]} steps)')
        if along['infeasible']:
            bad.append(f'infeasible steps {along["infeasible"]}')
    place = ((get('segments') or {}).get('5') or {}).get('cups_xy_at_place_start_mm')
    if place is None:
        bad.append('cups distance at place start missing')
    elif place > PLACE_START_MAX_MM:
        bad.append(f'cups {place} mm apart at place start (> {PLACE_START_MAX_MM})')
    return bad


def decide(record, eval_ok, reasons=None, steps=None):
    """Both decisions for one attempt. eval_ok: state machine done and --save-rule eval check passed, before the
    V7 checks. reasons: the V7 reject list as record-cups.py built it (finish_checks + step limit); defaults to
    record['reject_reasons']. steps: total steps; defaults to record['steps']."""
    rec = record or {}
    if reasons is None:
        reasons = rec.get('reject_reasons')
    if steps is None:
        steps = rec.get('steps')
    reasons = list(reasons or [])
    strict = bool(eval_ok) and not reasons
    classes, waived, act_reasons = [], [], []
    for r in reasons:
        c, detail = classify(r, rec.get('moves'))
        classes.append(c)
        if c == 'waived':
            waived.append(detail)
        else:
            act_reasons.append(detail)
    if not eval_ok:
        act_reasons.insert(0, 'state machine or eval check failed')
    for b in act_checks(record, steps):
        if b not in act_reasons:
            act_reasons.append(b)
    place = ((rec.get('segments') or {}).get('5') or {}).get('cups_xy_at_place_start_mm')
    return dict(rule=VERSION, strict_save=strict, act_save=not act_reasons, reasons=reasons, classes=classes,
                waived=waived, act_reasons=act_reasons, place_start_xy_mm=place)
