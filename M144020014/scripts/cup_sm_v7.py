"""V7: V6-A (state-based phase ends, no excursions) with S-curve horizontal moves and zero overshoot.

Plan: PROJECT_HANDOFF.md section 2. Changes from V6 with --recover-frac 0:
  * The two horizontal moves (1 above the blue cup, 5 carry) follow an S-curve speed profile
    (cup_v7_profile.SCurveMove): quintic accel, cruise at 1.8 mm/step, quintic decel to rest on the
    goal. The reference progress only increases and never passes the goal. A hand guard holds the
    reference for a step when the hand would reach the goal within BRAKE_STEPS steps.
  * No excursions and no return phases: 8 phases.
  * Overshoot of the reference and of the measured hand is checked every step of phases 1 and 5,
    until the phase ends and on the first step of the next phase. Any positive value is a violation.
    `reject_reasons` lists violations and capped phases; the recorder refuses to save such episodes.
Vertical moves, heights, grasp and release conditions are those of V6.

V7.1 (configure(carry_dec=150), PROJECT_HANDOFF.md section 2.4) changes only the decel length of the
carry; phase 1 keeps 30/45. Measurement only, no control change:
  * after_step(): the hand, cups and finger width after the command ran, paired with that command,
    plus the Jacobian hand velocity J_pos(q) q_dot in world coordinates (sm_post_log)
  * the reason each phase ended; a phase counts as capped when it ran into MAX_PHASE_STEPS, also
    when its reference had arrived but the hand never settled (the V7.0 rule only saw the first case)
  * per-segment metrics (cup_v7_profile.segment_metrics): horizontal overshoot and lateral error,
    velocity before the descent, descent crossing of the previous goal and drift from its start

V7.2 (configure(carry_dec=150, lat_fb=True), PROJECT_HANDOFF.md section 2.4.3): bounded lateral feedback
in the carry (cup_v7_profile.LateralFeedback), off by default. The nominal reference `_ref`, the goal
`_goal_w`, the settle check, the hand guard and the overshoot monitors keep using the original goal; only
the command passed to the course IK becomes c = r + b n. From the first place step on, b is frozen and
added to the place, release and retreat commands. The command is checked against the goal too
(moves.carry.overshoot_cmd); any positive value is a reject reason. lat_log records every command.

V7.3 (PROJECT_HANDOFF.md section 2.4.6), all off by default (cmd_check='legacy' keeps V7.2 exactly):
  * cmd_check='strict': the command actually passed to the IK (read back from the tensor) is checked with
    exact rational arithmetic against the original goal, from the carry on; any positive value in the
    original window (carry + first step of the place) is a reject reason. Commands unchanged (V7.2 path).
  * cmd_check='fix' (V7.3-A): the same check, and the command is built in a frame local to the goal and,
    when only the float representation puts it past the goal, moved to the neighbouring representable
    value towards -d (cup_v7_profile.StrictCommand). cmd_log records theory / float64 / cast / sent.
  * prog_limit=True (V7.3-B, needs cmd_check='fix'): cup_v7_profile.ProgressLimiter slows the carry's path
    progress late in the decel when the hand is ahead of the reference and still moving forward.
  * phases 6-8 diagnostics (late_log, late): cup orientation, finger positions, each cup's displacement
    from the place start, first move, largest single-step jump. Measurement only.

V7.4 (configure(along_fb=True) on the V7.3-A settings, PROJECT_HANDOFF.md section 2.4.10): bounded integral
feedback along the carry (cup_v7_profile.AlongFeedback). The command becomes r + b n - a d; the combined
offset goes through the same exact command check. a and b are frozen from the place on. Off by default.
"""
import math

import torch

from simulator.datagen.state_machine import cup_stacking as _official

import cup_v7_profile as prof

OPEN, CLOSE = _official._GRIPPER_OPEN, _official._GRIPPER_CLOSE
BLUE, PINK = _official._BLUE_CUP_NAME, _official._PINK_CUP_NAME

# ---- motions ----
SLOW = 0.0010          # vertical reference speed (as V6)
TRAVEL_DZ = 0.20
GRASP_DZ = 0.068
STACK_DZ = 0.092
PLACE_PRESS = 0.003
RETREAT_DZ = 0.08
# ---- state-based phase ends (as V6) ----
SETTLE_XY = 0.003
SETTLE_SPEED = 0.0003
SETTLE_N = 3
SETTLE_VH = 0.00002          # V7.7-C1/C2 (PROJECT_HANDOFF.md 2.4.26): |hand speed along d| <= 0.020 mm/step
SETTLE_DA = 0.00001          # V7.7-C2: |change of the along pull-back a| <= 0.010 mm/step
SETTLE_MODES = ('b', 'c1', 'c2')
ARRIVE_Z = 0.002
PLACED_SPEED = 0.0001
PLACED_N = 3
GRIP_STILL = 0.0002
GRIP_N = 2
GRIP_EXTRA = 4
OPEN_WIDTH = 0.077
OPEN_EXTRA = 2
MAX_PHASE_STEPS = 400

# name, motion, gripper
PHASES = [
    ('1 S型移到藍杯上方', 'above_blue', OPEN),
    ('2 垂直下降', 'descend', OPEN),
    ('3 夾緊', 'grasp', CLOSE),
    ('4 垂直提起', 'lift', CLOSE),
    ('5 S型水平搬運', 'carry', CLOSE),
    ('6 垂直放置', 'place', CLOSE),
    ('7 鬆開', 'release', OPEN),
    ('8 垂直撤離', 'retreat', OPEN),
]
PHASE_NAMES = [p[0] for p in PHASES]
SCURVE_KINDS = ('above_blue', 'carry')
VARIANTS = {(prof.N_DEC, prof.N_DEC): 'V7.0', (prof.N_DEC, 150): 'V7.1'}
LF = prof.LateralFeedback
SPEED = dict(descend=SLOW, lift=SLOW, place=SLOW, retreat=SLOW, grasp=0.0, release=0.0)


def _l(t):
    return [float(v) for v in t[0]]


class CupStackingStateMachineV7(_official.CupStackingStateMachine):
    VERSION = 'v7'
    EXPECTED_MOVES = SCURVE_KINDS

    def __init__(self):
        super().__init__()
        self._finger_ids = None
        self.configure()
        self._clear()

    def configure(self, p1_acc=prof.N_ACC, p1_dec=prof.N_DEC, carry_acc=prof.N_ACC, carry_dec=prof.N_DEC,
                  brake_steps=prof.BRAKE_STEPS, lat_fb=False, lat_kp=LF.KP, lat_limit=LF.LIMIT,
                  lat_rate=LF.RATE, lat_ramp=LF.RAMP, cmd_check='legacy', prog_limit=False,
                  prog_lookahead=prof.ProgressLimiter.LOOKAHEAD, prog_recover=prof.ProgressLimiter.RECOVER,
                  along_fb=False, along_ki=prof.AlongFeedback.KI, along_rate=prof.AlongFeedback.RATE,
                  along_max=prof.AlongFeedback.A_MAX, hold_retreat=False, along_damp=False,
                  along_kv=prof.AlongFeedback.KV, along_dlim=prof.AlongFeedback.D_LIM, along_aw=False,
                  settle_mode='b', along_tail=False, along_tail_steps=prof.AlongFeedback.TAIL_STEPS,
                  along_tail_ki=prof.AlongFeedback.TAIL_KI, carry_first_brake=None) -> None:
        """Accel / decel steps of the two S-curve moves and the carry's lateral feedback (V7.2, off by
        default; limit and rate in m); kept across resets."""
        self.params = {'above_blue': (int(p1_acc), int(p1_dec)), 'carry': (int(carry_acc), int(carry_dec))}
        self.brake_steps = int(brake_steps)
        self.lat_params = dict(enabled=bool(lat_fb), kp=float(lat_kp), limit=float(lat_limit),
                               rate=float(lat_rate), ramp=int(lat_ramp))
        default = p1_acc == carry_acc == prof.N_ACC and brake_steps == prof.BRAKE_STEPS
        lat_default = (lat_kp, lat_limit, lat_rate, lat_ramp) == (LF.KP, LF.LIMIT, LF.RATE, LF.RAMP)
        self.variant = VARIANTS.get((p1_dec, carry_dec), 'custom') if default else 'custom'
        if lat_fb:
            self.variant = 'V7.2' if (self.variant == 'V7.1' and lat_default) else 'custom'
        if cmd_check not in ('legacy', 'strict', 'fix'):
            raise ValueError(f'cmd_check {cmd_check}')
        if prog_limit and cmd_check != 'fix':
            raise ValueError('prog_limit needs cmd_check=fix (V7.3-A and B share one command check)')
        self.cmd_check = cmd_check
        self.prog_params = dict(enabled=bool(prog_limit), lookahead=float(prog_lookahead), recover=float(prog_recover))
        prog_default = (prog_lookahead, prog_recover) == (prof.ProgressLimiter.LOOKAHEAD, prof.ProgressLimiter.RECOVER)
        if cmd_check != 'legacy' or prog_limit:
            base = self.variant == 'V7.2'
            if cmd_check == 'strict' and not prog_limit:
                self.variant = 'V7.2-strict' if base else 'custom'
            elif cmd_check == 'fix' and not prog_limit:
                self.variant = 'V7.3-A' if base else 'custom'
            else:
                self.variant = 'V7.3-B' if (base and prog_default) else 'custom'
        if along_fb and (not lat_fb or cmd_check != 'fix' or prog_limit):
            raise ValueError('along_fb needs lat_fb, cmd_check=fix and no prog_limit (V7.4 is V7.3-A + along feedback)')
        self.along_params = dict(enabled=bool(along_fb), ki=float(along_ki), rate=float(along_rate), a_max=float(along_max))
        if along_fb:
            along_default = (along_ki, along_rate, along_max) == (prof.AlongFeedback.KI, prof.AlongFeedback.RATE,
                                                                 prof.AlongFeedback.A_MAX)
            # V7.5-B (handoff 2.4.12 / 2.4.14): V7.4 with only Ki lowered to 0.10 (hold freeze kept)
            v75b = (along_ki, along_rate, along_max) == (0.10, prof.AlongFeedback.RATE, prof.AlongFeedback.A_MAX)
            self.variant = (('V7.4' if along_default else 'V7.5-B' if v75b else 'custom')
                            if self.variant == 'V7.3-A' else 'custom')
        if hold_retreat and not along_fb:
            raise ValueError('hold_retreat needs along_fb (V7.5-A is V7.4 + the hold rule)')
        self.hold_retreat = bool(hold_retreat)
        if hold_retreat:
            # V7.5-A = V7.4 + hold rule; V7.6 (handoff 2.4.17) = V7.5-B (Ki 0.10) + hold rule
            self.variant = {'V7.4': 'V7.5-A', 'V7.5-B': 'V7.6'}.get(self.variant, 'custom')
        if along_damp and not along_fb:
            raise ValueError('along_damp needs along_fb (V7.7-A is V7.6 + along speed damping)')
        self.damp_params = dict(enabled=bool(along_damp), kv=float(along_kv), d_lim=float(along_dlim))
        if along_damp:
            damp_default = (along_kv, along_dlim) == (prof.AlongFeedback.KV, prof.AlongFeedback.D_LIM)
            self.variant = 'V7.7-A' if (self.variant == 'V7.6' and damp_default) else 'custom'
        if along_aw and not along_fb:
            raise ValueError('along_aw needs along_fb (V7.7-B is V7.7-A + integral anti-windup)')
        self.along_aw = bool(along_aw)
        if along_aw:
            self.variant = 'V7.7-B' if self.variant == 'V7.7-A' else 'custom'
        if along_tail and not along_fb:
            raise ValueError('along_tail needs along_fb (V7.8 is V7.7-B + a lower tail integral gain)')
        self.tail_params = dict(enabled=bool(along_tail), steps=int(along_tail_steps), ki=float(along_tail_ki))
        if along_tail:
            tail_default = (along_tail_steps, along_tail_ki) == (prof.AlongFeedback.TAIL_STEPS, prof.AlongFeedback.TAIL_KI)
            self.variant = 'V7.8' if (self.variant == 'V7.7-B' and tail_default) else 'custom'
        if settle_mode not in SETTLE_MODES:
            raise ValueError(f'settle_mode must be one of {SETTLE_MODES}')
        self.settle_mode = settle_mode
        if settle_mode != 'b':                    # V7.7-C: only the carry changeover rule changes
            base = {'V7.7-B': 'V7.7', 'V7.8': 'V7.8'}.get(self.variant)
            self.variant = f'{base}-{settle_mode.upper()}' if base else 'custom'
        # V7.9 (handoff 2.4.32): look-ahead of the carry's first guard hold window only (None = brake_steps)
        if carry_first_brake is not None and int(carry_first_brake) < 1:
            raise ValueError('carry_first_brake must be >= 1')
        self.carry_first_brake = None if carry_first_brake is None else int(carry_first_brake)
        if self.carry_first_brake is not None and self.carry_first_brake != self.brake_steps:
            self.variant = 'V7.9' if (self.variant == 'V7.8-C2' and self.carry_first_brake == 6) else 'custom'

    def config_summary(self) -> dict:
        lp = self.lat_params
        return dict(variant=self.variant, v_peak=prof.V_PEAK, brake_steps=self.brake_steps,
                    above_blue=dict(acc=self.params['above_blue'][0], dec=self.params['above_blue'][1]),
                    carry=dict(acc=self.params['carry'][0], dec=self.params['carry'][1]),
                    lateral=dict(enabled=lp['enabled'], kp=lp['kp'], limit_mm=round(lp['limit'] * 1000, 4),
                                 rate_mm=round(lp['rate'] * 1000, 4), ramp=lp['ramp']),
                    cmd_check=self.cmd_check, progress_limit=dict(self.prog_params),
                    along=dict(enabled=self.along_params['enabled'], ki=self.along_params['ki'],
                               rate_mm=round(self.along_params['rate'] * 1000, 4),
                               max_mm=round(self.along_params['a_max'] * 1000, 4), hold_retreat=self.hold_retreat,
                               damp=self.damp_params['enabled'], damp_kv=self.damp_params['kv'],
                               damp_max_mm=round(self.damp_params['d_lim'] * 1000, 4), anti_windup=self.along_aw,
                               tail=self.tail_params['enabled'], tail_steps=self.tail_params['steps'], tail_ki=self.tail_params['ki']),
                    carry_first_brake=self.carry_first_brake,
                    settle=dict(mode=self.settle_mode, xy_mm=SETTLE_XY * 1000, step_mm=SETTLE_SPEED * 1000, n=SETTLE_N,
                                vh_mm=SETTLE_VH * 1000, da_mm=SETTLE_DA * 1000),
                    max_phase_steps=MAX_PHASE_STEPS)

    def _clear(self) -> None:
        self._events_dt = [MAX_PHASE_STEPS] * len(PHASES)
        self._ref = None
        self._goal_w = None
        self._reached = None
        self._offset_xy = None
        self._prev_ee = None
        self._prev_w = None
        self._n = 0
        self._move = None
        self._mon = None
        self._mon_open = None        # (monitor, event) of the latest S-curve phase until it is closed
        self.moves = {}              # per S-curve phase: plan, holds, goal updates, overshoot summary
        self.reject_reasons = []
        self.grip_dz = None
        self.phase_steps = []
        self.reach_steps = []
        self.capped = []             # phases that ran into MAX_PHASE_STEPS
        self.capped_v70 = []         # V7.0 rule (reference never arrived), kept for comparison
        self.end_reasons = []        # why each phase ended
        self._ended_by = None
        self.log = []                # per step: total, phase, ref xyz, hand xyz, blue xyz, pink xyz, width
        self.post_log = []           # per step, after the command ran: same columns + v_jac xyz (m/s)
        self.segments = {}
        self.jac_check = None
        self._last_action = None     # (total, phase, ref) of the command just sent
        self.light = None            # rect_light [intensity, color temperature] at the first step
        self._total = 0
        self._lat = None             # V7.2 lateral feedback of the carry (None before the carry starts)
        self._cmd_mon = None         # overshoot of the command sent to the IK (carry)
        self.lat_log = []            # per step from the carry on: total, phase, command xyz, e_lat, w, b_target, b (mm), flags
        self.lateral = None
        self._strict = None          # V7.3 exact command check (None with cmd_check='legacy' or before the carry)
        self.cmd_check_summary = None
        self.prog_log = []           # V7.3-B per carry step: total, progress, held, remaining, ahead, v (mm, mm/step), m_target, m
        self.prog = None
        self.late_log = []           # from the carry on, after each step: total, phase, blue quat, pink quat, left / right finger xyz
        self.late = None
        self._finger_body_ids = None
        self._along = None           # V7.4 along feedback of the carry
        self._ref_prev = None        # nominal reference before the current step (r_(k-1))
        self._hand_prev = None
        self._sent_prev = None
        self._sent_step_max = 0.0
        self._sent_step_over = 0
        self.along_log = []          # per carry step: total, phase, e, w, a_req, a (mm), flags
        self.along = None
        # V7.7-C: carry changeover counters B / C1 / C2 (all computed, the mode decides), per-step log from arrival
        self._sn = dict(b=0, c1=0, c2=0)
        self._sfirst = dict(b=None, c1=None, c2=None)
        self._s_a_prev = None
        self.guard_log = []          # V7.9 carry guard rows (see get_action)
        self.settle_log = []         # total, step in phase, arrived, xy mm, 3-D step mm, v_h mm (pre-command), a mm, da mm, fails, n_b, n_c1, n_c2
        self._s_nodir = 0

    def reset(self):
        super().reset()
        self._clear()

    def advance(self) -> None:
        if self._episode_done:
            return
        if self._step_count + 1 >= self._events_dt[self._event]:
            self.phase_steps.append(self._step_count + 1)
            self.reach_steps.append(self._reached)
            reason = self._ended_by or 'cap'
            self.end_reasons.append(reason)
            if self._reached is None:
                self.capped_v70.append(self._event)
            if reason == 'cap':
                self.capped.append(self._event)
                why = 'reference not arrived' if self._reached is None else 'hand not settled'
                self.reject_reasons.append(f'capped phase {self._event + 1} ({why})')
            self._reached = None
            self._ended_by = None
            self._n = 0
        self._total += 1
        super().advance()

    def _width(self, robot) -> float:
        if self._finger_ids is None:
            names = list(robot.data.joint_names)
            self._finger_ids = [names.index('panda_finger_joint1'), names.index('panda_finger_joint2')]
        return float(robot.data.joint_pos[0, self._finger_ids].sum())

    def _phase_goal(self, env, kind, ee):
        blue = env.scene[BLUE].data.root_pos_w
        pink = env.scene[PINK].data.root_pos_w
        if kind == 'above_blue':     # live goal: the cups settle during the first steps
            goal = blue.clone()
            goal[:, 2] += TRAVEL_DZ
            return goal
        if self._step_count != 0:
            return self._goal_w
        goal = self._ref.clone()
        if kind == 'descend':
            goal[:, 2] = blue[:, 2] + GRASP_DZ
        elif kind == 'lift':
            goal[:, 2] = blue[:, 2] + TRAVEL_DZ
        elif kind == 'carry':
            self._offset_xy = (ee[:, :2] - blue[:, :2]).clone()
            goal[:, :2] = pink[:, :2] + self._offset_xy
        elif kind == 'place':
            self.grip_dz = float(ee[0, 2] - blue[0, 2])
            goal[:, 2] = pink[:, 2] + STACK_DZ + (ee[:, 2] - blue[:, 2]) - PLACE_PRESS
        elif kind == 'retreat':
            goal[:, 2] += RETREAT_DZ
        return goal

    def _settle_carry(self, ee, moved, a_now, da, step) -> None:
        """Carry changeover (PROJECT_HANDOFF.md 2.4.26). B: near (XY < 3 mm) and 3-D step < 0.3 mm; C1: B and
        |v_h| <= 0.020 mm/step (hand speed along d, from the readings before this command); C2: C1 and
        |da| <= 0.010 mm/step (a of this step, after its limits). Each its own counter, 3 steps in a row; any miss,
        a guard hold or a missing reading resets it. No direction (XY move < MIN_XY): C1/C2 fall back to B."""
        near = float(torch.linalg.norm(ee[0, :2] - self._goal_w[0, :2])) < SETTLE_XY
        base = near and moved is not None and moved < SETTLE_SPEED
        mv = self._move
        dx, dy = mv.goal[0] - mv.start[0], mv.goal[1] - mv.start[1]
        L = math.hypot(dx, dy)
        vh = None
        if L >= prof.MIN_XY and self._prev_ee is not None:
            vh = float((ee[0, 0] - self._prev_ee[0, 0]) * dx / L + (ee[0, 1] - self._prev_ee[0, 1]) * dy / L)
        fails = []
        if not near:
            fails.append('xy')
        if moved is None:
            fails.append('no_prev')
        elif moved >= SETTLE_SPEED:
            fails.append('step')
        held = bool(getattr(mv, 'last_held', False))
        if held:
            fails.append('held')
        if L < prof.MIN_XY:
            self._s_nodir += 1
            c1 = c2 = base
            fails.append('no_dir')
        else:
            v_ok = vh is not None and abs(vh) <= SETTLE_VH
            d_ok = da is not None and abs(da) <= SETTLE_DA
            if not v_ok:
                fails.append('vh')
            if not d_ok:
                fails.append('da')
            c1 = base and v_ok and not held
            c2 = c1 and d_ok
        for key, ok in (('b', base), ('c1', c1), ('c2', c2)):
            self._sn[key] = self._sn[key] + 1 if ok else 0
            if self._sn[key] >= SETTLE_N and self._sfirst[key] is None:
                self._sfirst[key] = step + 1
        mm = lambda v: None if v is None else round(v * 1000, 6)
        self.settle_log.append([self._total, step + 1, True, round(float(torch.linalg.norm(ee[0, :2] - self._goal_w[0, :2])) * 1000, 6),
                                mm(moved), mm(vh), mm(a_now), mm(da), fails, self._sn['b'], self._sn['c1'], self._sn['c2']])
        self._n = self._sn[self.settle_mode]
        if self._n >= SETTLE_N:
            self._end_phase('settled')
            m = self.moves['carry']
            m.update(holds=mv.holds, goal_updates=len(mv.goal_updates),
                     goal_shift_mm=round(sum(s for _, s in mv.goal_updates) * 1000, 3),
                     move_steps=self._reached + 1, settle_step=step + 1)

    def _end_phase(self, reason: str, extra: int = 0) -> None:
        self._events_dt[self._event] = self._step_count + 1 + extra
        self._ended_by = reason

    def _close_monitor(self, mon, event) -> None:
        name = PHASES[event][1]
        s = mon.summary()
        self.moves.setdefault(name, {})['overshoot'] = s
        if s['violated']:
            self.reject_reasons.append(f'overshoot phase {event + 1}: ref {s["max_ref_mm"]} mm, hand {s["max_hand_mm"]} mm')

    def get_action(self, env) -> torch.Tensor:
        robot = env.scene['robot']
        ee = self._ee_pos_w(robot)
        step, event = self._step_count, self._event
        _, kind, grip = PHASES[event]
        width = self._width(robot)
        if self._ref is None:
            self._initial_ee_pos_w = ee.clone()
            self._ref = ee.clone()
            self.light = self._read_light(env)

        self._goal_w = self._phase_goal(env, kind, ee)
        if kind in SCURVE_KINDS:
            goal = _l(self._goal_w)
            if step == 0:
                n_acc, n_dec = self.params[kind]
                limiter = None
                if kind == 'carry' and self.prog_params['enabled']:
                    limiter = prof.ProgressLimiter(_l(self._ref), goal, self.prog_params['lookahead'],
                                                   self.prog_params['recover'])
                self._move = prof.SCurveMove(_l(self._ref), goal, n_acc=n_acc, n_dec=n_dec,
                                             brake_steps=self.brake_steps, limiter=limiter,
                                             first_brake_steps=self.carry_first_brake if kind == 'carry' else None)
                self._mon = prof.OvershootMonitor(_l(self._ref), goal)
                if kind == 'carry':
                    lp = self.lat_params
                    self._lat = prof.LateralFeedback(_l(self._ref), goal, lp['enabled'], lp['kp'], lp['limit'],
                                                     lp['rate'], lp['ramp'])
                    self._cmd_mon = prof.OvershootMonitor(_l(self._ref), goal)
                    if self.along_params['enabled']:
                        ap = self.along_params
                        self._along = prof.AlongFeedback(self._lat, True, ap['ki'], ap['rate'], ap['a_max'],
                                                         hold_retreat=self.hold_retreat, brake_steps=self.brake_steps,
                                                         damp=self.damp_params['enabled'], kv=self.damp_params['kv'],
                                                         d_lim=self.damp_params['d_lim'], anti_windup=self.along_aw,
                                                         tail=self.tail_params['enabled'], tail_steps=self.tail_params['steps'],
                                                         tail_ki=self.tail_params['ki'])
                    if self.cmd_check != 'legacy' and self._cmd_mon.dir is not None:
                        prec = 'float32' if ee.dtype == torch.float32 else 'float64'
                        self._strict = prof.StrictCommand(goal, self._cmd_mon.dir, prec, fix=self.cmd_check == 'fix')
                self.moves[kind] = dict(event=event, length_mm=round(self._move.length0 * 1000, 3),
                                        planned_steps=self._move.planned_steps, acc=n_acc, dec=n_dec)
            else:
                self._move.update_goal(goal)
                self._mon.update_goal(goal)
                if kind == 'carry':
                    self._cmd_mon.update_goal(goal)
            prev = None if self._prev_ee is None else _l(self._prev_ee)
            self._ref_prev = _l(self._ref)
            self._hand_prev = prev                # the guard's own previous reading (V7.5-A)
            k_before = self._move.k
            ref = self._move.step(_l(ee), prev)
            self._ref = torch.tensor([ref], dtype=ee.dtype, device=ee.device)
            if kind == 'carry' and self.carry_first_brake is not None:
                # V7.9: total, step in phase, k before, H, s, v, s - 4v, s - 6v (mm), held, window no., reason
                g = self._move.last_guard
                mm = lambda v: round(v * 1000, 6)
                if g is None:
                    self.guard_log.append([self._total, step + 1, k_before, None, None, None, None, None, False,
                                           self._move.windows, 'no_data'])
                else:
                    H, rem, v, held, why = g
                    self.guard_log.append([self._total, step + 1, k_before, H, mm(rem), mm(v), mm(rem - 4 * v), mm(rem - 6 * v),
                                           held, self._move.windows, why])
                fw = self._move.first_window
                self.moves['carry']['guard'] = dict(first_H=self.carry_first_brake, windows=self._move.windows,
                                                    first_window=None if fw is None else dict(fw))
            lim = self._move.limiter
            if lim is not None:
                mm = lambda v: None if v is None else round(v * 1000, 6)
                if self._move.last_held:
                    self.prog_log.append([self._total, round(self._move.s, 4), True, None, None, None, None, None])
                else:
                    rem, ahead, v, m_t, m = lim.last
                    self.prog_log.append([self._total, round(self._move.s, 4), False, mm(rem), mm(ahead), mm(v),
                                          round(m_t, 6), round(m, 6)])
            if self._reached is None and self._move.done:
                self._reached = step
        else:
            err = self._goal_w - self._ref
            dist_t = torch.linalg.norm(err, dim=-1, keepdim=True)
            speed = SPEED[kind]
            if speed > 0:
                self._ref = self._ref + err * torch.clamp(speed / dist_t.clamp_min(1e-9), max=1.0)
            dist = float(dist_t.max())
            if self._reached is None and dist <= max(speed, 1e-9):
                self._reached = step

        # command for the IK: the reference, plus the lateral feedback from the carry on (V7.2; b = 0 when off)
        cmd = _l(self._ref)
        if self._lat is not None:
            if kind == 'carry':
                cmd = self._lat.step(self._move, cmd, _l(ee))
                if self._along is not None:
                    cmd = self._along.step(self._move, self._ref_prev, _l(self._ref), _l(ee), self._hand_prev)
                    e, w, a_req, a, fl = self._along.last
                    mm = lambda v: None if v is None else round(v * 1000, 6)
                    row = [self._total, event, mm(e), None if w is None else round(w, 4), mm(a_req), mm(a), fl]
                    if self.hold_retreat:                 # x, v, p, a_entry of a held step (V7.5-A)
                        h = self._along.last_hold
                        row += [None] * 4 if h is None else [mm(v) for v in h]
                    if self.damp_params['enabled']:       # u, v_h, v_r, D_req, I, D of a damped step (V7.7-A)
                        h = self._along.last_damp
                        row += [None] * 6 if h is None else [mm(v) for v in h]
                    if self.along_aw:                     # e, u, e_I where the V7.7-B rule applied
                        h = self._along.last_aw
                        row += [None] * 3 if h is None else [mm(v) for v in h]
                    if self.tail_params['enabled']:       # R, Ki_eff, dI request (mm), reason (V7.8)
                        h = self._along.last_tail
                        row += [None] * 4 if h is None else [h[0], h[1], mm(h[2]), h[3]]
                    self.along_log.append(row)
            else:
                if not self._lat.frozen:
                    self._lat.freeze()
                cmd = self._lat.apply(cmd)
            e_lat, w, b_t, flags = self._lat.last if kind == 'carry' else (None, None, None, ['frozen'])
            mm = lambda v: None if v is None else round(v * 1000, 4)
            self.lat_log.append([self._total, event] + [round(v, 6) for v in cmd] +
                                [mm(e_lat), None if w is None else round(w, 4), mm(b_t), mm(self._lat.b), flags])

        # V7.3: the command actually passed to the IK, checked exactly against the original carry goal
        cmd_t = None
        if self._strict is not None:
            offset = self._lat.offset() if self._lat is not None else [0.0, 0.0, 0.0]
            final, info = self._strict.make(_l(self._ref), offset)
            if self._strict.fix:
                cmd_t = torch.tensor([final], dtype=ee.dtype, device=ee.device)
            else:                                                       # V7.2 path, unchanged
                cmd_t = self._ref if cmd == _l(self._ref) else torch.tensor([cmd], dtype=ee.dtype, device=ee.device)
            sent = _l(cmd_t)
            in_window = kind == 'carry' or (self._mon_open is not None and PHASES[self._mon_open[1]][1] == 'carry')
            self._strict.check_sent(self._total, event, sent, info, in_window)
            if self._along is not None and in_window:           # V7.4: step of the sent tensor in the window
                if self._sent_prev is not None:
                    st = math.dist(sent, self._sent_prev)
                    self._sent_step_max = max(self._sent_step_max, st)
                    if st > prof.V_PEAK + self._strict.explain:   # beyond float32 quantisation of the limit
                        self._sent_step_over += 1
                self._sent_prev = sent
            cmd = sent

        # overshoot checks: every step of an S-curve phase, then the first step of the next phase
        if self._mon_open is not None and self._mon_open[1] != event:
            mon, ev = self._mon_open
            mon.update(_l(self._ref), _l(ee))
            self._close_monitor(mon, ev)
            if PHASES[ev][1] == 'carry':
                self._close_cmd_monitor(cmd, _l(ee))
            self._mon_open = None
        if kind in SCURVE_KINDS:
            self._mon.update(_l(self._ref), _l(ee))
            self._mon_open = (self._mon, event)
            if kind == 'carry':
                self._cmd_mon.update(cmd, _l(ee))

        # state-based end of the phase, checked once the reference stands on its goal
        moved = None if self._prev_ee is None else float(torch.linalg.norm(ee[0] - self._prev_ee[0]))
        if kind == 'carry':
            a_now = self._along.a if self._along is not None else 0.0
            da = None if self._s_a_prev is None else a_now - self._s_a_prev
            self._s_a_prev = a_now
        if self._reached is not None and self._events_dt[event] == MAX_PHASE_STEPS:
            if kind == 'carry':
                self._settle_carry(ee, moved, a_now, da, step)
            elif kind in SCURVE_KINDS:
                near = float(torch.linalg.norm(ee[0, :2] - self._goal_w[0, :2])) < SETTLE_XY
                self._n = self._n + 1 if (near and moved is not None and moved < SETTLE_SPEED) else 0
                if self._n >= SETTLE_N:
                    self._end_phase('settled')
                    m = self.moves[kind]
                    m.update(holds=self._move.holds, goal_updates=len(self._move.goal_updates),
                             goal_shift_mm=round(sum(s for _, s in self._move.goal_updates) * 1000, 3),
                             move_steps=self._reached + 1, settle_step=step + 1)
            elif kind in ('descend', 'lift'):
                if abs(float(ee[0, 2] - self._goal_w[0, 2])) < ARRIVE_Z:
                    self._end_phase('height reached')
            elif kind == 'grasp':
                still = self._prev_w is not None and abs(width - self._prev_w) < GRIP_STILL
                self._n = self._n + 1 if (step >= 2 and still) else 0
                if self._n >= GRIP_N:
                    self._end_phase('fingers still', GRIP_EXTRA)
            elif kind == 'place':
                drop = None if self._prev_ee is None else float(self._prev_ee[0, 2] - ee[0, 2])
                self._n = self._n + 1 if (drop is not None and drop < PLACED_SPEED) else 0
                if self._n >= PLACED_N:
                    self._end_phase('cup seated')
            elif kind == 'release':
                if width > OPEN_WIDTH:
                    self._end_phase('fingers open', OPEN_EXTRA)
            elif kind == 'retreat':
                self._end_phase('height reached')
        self._prev_ee = ee.clone()
        self._prev_w = width

        blue = env.scene[BLUE].data.root_pos_w
        pink = env.scene[PINK].data.root_pos_w
        r = lambda t: [round(float(v), 5) for v in t[0]]
        self.log.append([self._total, event] + r(self._ref) + r(ee) + r(blue) + r(pink) + [round(width, 5)])
        self._last_action = (self._total, event, _l(self._ref))

        quat = self._gripper_down_quat_w(robot, env.num_envs, env.device, robot.data.root_quat_w.dtype)
        gripper_cmd = _official._constant_gripper(env.num_envs, env.device, grip)
        if cmd_t is None:
            cmd_t = self._ref if cmd == _l(self._ref) else torch.tensor([cmd], dtype=ee.dtype, device=ee.device)
        return self._joint_position_franka_action(env, cmd_t, quat, gripper_cmd)

    def _close_cmd_monitor(self, cmd=None, hand=None) -> None:
        """Command overshoot of the carry (same window as the reference); the hand columns repeat the
        hand monitor. With the feedback on, any command past the goal is a reject reason."""
        if self._cmd_mon is None:
            return
        if cmd is not None:
            self._cmd_mon.update(cmd, hand)
        s = self._cmd_mon.summary()
        self.moves.setdefault('carry', {})['overshoot_cmd'] = dict(max_cmd_mm=s['max_ref_mm'], first_cmd_over=s['first_ref_over'],
                                                                   max_cmd_m=s['max_ref_m'])
        if self._strict is not None:                     # V7.3: exact check on the values sent; no rounding
            c = self._strict.summary()
            self.moves['carry']['cmd_check'] = c
            if c['cmd_violated']:
                f = c['fails'][0]
                self.reject_reasons.append(f'command past goal phase 5 (exact, {c["precision"]}): {c["n_fails"]} steps, '
                                           f'first at total {f[0]}: {f[2]}, max {c["max_cmd_m"]:.3e} m')
        elif self._lat is not None and self._lat.enabled and s['max_ref_mm'] is not None and s['max_ref_mm'] > 0:
            self.reject_reasons.append(f'command past goal phase 5: {s["max_ref_mm"]} mm')   # V7.2 rule (rounded)
        self._cmd_mon = None

    @staticmethod
    def _read_light(env):
        """rect_light [intensity, color temperature] as the course recorder reads it; None if unavailable."""
        try:
            from simulator.utils.scene_factors import light_values
            return [round(float(v), 3) for v in light_values(env.scene, 'rect_light', [0])[0]]
        except Exception:                                                  # diagnostics only
            return None

    def _hand_velocity_world(self, robot):
        """J_pos(q) q_dot of the hand link in world coordinates (m/s), or None if unavailable."""
        try:
            jac = self._ee_jacobian_root(robot)[:, :3, :]                 # root frame (course helper)
            qd = robot.data.joint_vel[:, self._arm_joint_ids]
            v_root = torch.bmm(jac, qd.unsqueeze(-1).to(jac.dtype))
            rot = _official.matrix_from_quat(robot.data.root_quat_w).to(jac.dtype)
            return [float(v) for v in torch.bmm(rot, v_root)[0, :, 0]]
        except Exception:                                                  # diagnostics only
            return None

    def after_step(self, env) -> None:
        """Record the state after the command of this step ran (call right after env.step)."""
        if self._last_action is None:
            return
        total, event, ref = self._last_action
        robot = env.scene['robot']
        r = lambda t: [round(float(v), 6) for v in t[0]]
        vj = self._hand_velocity_world(robot)
        self.post_log.append([total, event] + [round(v, 6) for v in ref] + r(self._ee_pos_w(robot))
                             + r(env.scene[BLUE].data.root_pos_w) + r(env.scene[PINK].data.root_pos_w)
                             + [round(self._width(robot), 6)] + ([round(v, 6) for v in vj] if vj else [None] * 3))
        if event >= 4:                                                    # V7.3 diagnostics, carry to retreat
            self.late_log.append([total, event] + self._late_state(env, robot))
        self._last_action = None

    def _late_state(self, env, robot):
        """Blue and pink quaternions (w x y z) and the two finger bodies' positions; None where unavailable."""
        r = lambda t: [round(float(v), 6) for v in t]
        try:
            q = r(env.scene[BLUE].data.root_quat_w[0]) + r(env.scene[PINK].data.root_quat_w[0])
        except Exception:                                                  # diagnostics only
            q = [None] * 8
        try:
            if self._finger_body_ids is None:
                names = list(robot.data.body_names)
                self._finger_body_ids = [names.index('panda_leftfinger'), names.index('panda_rightfinger')]
            pos = robot.data.body_pos_w[0]
            f = r(pos[self._finger_body_ids[0]]) + r(pos[self._finger_body_ids[1]])
        except Exception:                                                  # diagnostics only
            f = [None] * 6
        return q + f

    def finish_checks(self) -> list:
        """Close an S-curve monitor still open when the episode ended; fill the per-segment metrics;
        return the reject reasons."""
        if self._mon_open is not None:
            self._close_monitor(*self._mon_open)
            if PHASES[self._mon_open[1]][1] == 'carry':
                self._close_cmd_monitor()
            self._mon_open = None
        for kind in self.EXPECTED_MOVES:
            if kind not in self.moves:
                self.reject_reasons.append(f'phase {kind} never ran')
        if 'carry' in self.moves:
            self.moves['carry']['settle'] = dict(mode=self.settle_mode, first_b=self._sfirst['b'], first_c1=self._sfirst['c1'],
                                                 first_c2=self._sfirst['c2'], no_dir=self._s_nodir,
                                                 settle_step=self.moves['carry'].get('settle_step'))
        dirs = {m['event']: m['overshoot']['dir'] for m in self.moves.values()
                if m.get('overshoot', {}).get('dir') is not None}
        rows = self.post_log if self.post_log else prof.pair_pre_log(self.log)
        self.segments = {str(k): v for k, v in prof.segment_metrics(rows, dirs).items()}
        self.jac_check = prof.jacobian_check(self.post_log)
        if self._strict is not None:
            self.cmd_check_summary = self._strict.summary()
        if self._move is not None and self._move.limiter is not None and 'carry' in self.moves:
            self.prog = self._move.limiter.summary()
        if self.late_log:
            b = None if self._lat is None else self._lat.b
            self.late = prof.late_metrics(rows, self.late_log, b)
        if self._along is not None:
            self.along = self._along.summary()
            self.along.update(max_step_sent_mm=round(self._sent_step_max * 1000, 6), n_step_over=self._sent_step_over)
            if self._sent_step_over:
                self.reject_reasons.append(f'command step over {prof.V_PEAK * 1000} mm in phase 5: {self._sent_step_over} steps')
        if self._lat is not None:
            self.lateral = self._lat.summary()
            for ev, key in ((5, 'cups_xy_place_end_mm'), (6, 'cups_xy_release_end_mm')):
                last = [x for x in rows if x[1] == ev]
                if last:
                    b, p = last[-1][8:10], last[-1][11:13]
                    self.lateral[key] = [round((b[0] - p[0]) * 1000, 3), round((b[1] - p[1]) * 1000, 3)]
        return list(self.reject_reasons)
