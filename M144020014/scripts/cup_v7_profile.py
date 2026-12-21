"""V7 motion profile: S-curve (quintic) speed planning along straight lines, and overshoot checks.

Pure Python (math only), so the same code runs in the recorder and in the offline tests
(offline-checks/v7_check.py) without Isaac Sim.

Speed shape per move, with u the time fraction of the accel or decel stretch:
    S(u) = 10u^3 - 15u^4 + 6u^5
    accel  v = v_peak * S(u),  cruise v = v_peak,  decel  v = v_peak * (1 - S(u))
Long moves accelerate in N_ACC steps (~27 mm at 1.8 mm/step) and decelerate in N_DEC steps
(~40.5 mm). Moves shorter than accel + decel drop the cruise and lower the peak: both stretches
are scaled by k = sqrt(L / L_full), which keeps the peak acceleration of the long moves.
The step distances are scaled so that they sum exactly to the move length; the last step has
zero speed, so the reference reaches its goal at rest and never passes it.
"""
import math
import struct
from fractions import Fraction

V_PEAK = 0.0018   # m per step (60 Hz)
N_ACC = 30        # steps
N_DEC = 45        # steps
MIN_STEPS = 2     # shortest accel or decel stretch
BRAKE_STEPS = 4   # hand guard: hold the reference when the hand would reach the goal within this many steps
MIN_XY = 1e-4     # moves with less horizontal travel than this have no overshoot direction


def s_curve(u: float) -> float:
    u = min(max(u, 0.0), 1.0)
    return u * u * u * (10 - 15 * u + 6 * u * u)


def _shape(n_acc: int, n_dec: int, n_cruise: int):
    acc = [s_curve(i / n_acc) for i in range(1, n_acc + 1)]
    dec = [1 - s_curve(i / n_dec) for i in range(1, n_dec + 1)]
    return acc + [1.0] * n_cruise + dec


def _max_accel(steps):
    v = [0.0] + list(steps)
    return max(abs(y - x) for x, y in zip(v, v[1:]))


def full_length(v_peak=V_PEAK, n_acc=N_ACC, n_dec=N_DEC) -> float:
    """Length of a move that just reaches v_peak, with no cruise (continuous limit)."""
    return v_peak * (n_acc + n_dec) / 2


def plan_steps(length: float, v_peak=V_PEAK, n_acc=N_ACC, n_dec=N_DEC):
    """Per-step travel (m) for a straight move of `length`; sums exactly to it, last entry 0."""
    return plan(length, v_peak, n_acc, n_dec)[0]


def plan(length: float, v_peak=V_PEAK, n_acc=N_ACC, n_dec=N_DEC):
    """(per-step travel, decel steps actually used): the decel stretch is the last entries of the plan."""
    if length <= 0:
        return [], 0
    lf = full_length(v_peak, n_acc, n_dec)
    if length >= lf:
        base = sum(_shape(n_acc, n_dec, 0)) * v_peak
        n_c = max(0, math.ceil((length - base) / v_peak - 1e-12))
        shape = _shape(n_acc, n_dec, n_c)
        nd = n_dec
    else:
        k = math.sqrt(length / lf)
        na, nd = max(MIN_STEPS, round(k * n_acc)), max(MIN_STEPS, round(k * n_dec))
        a_cap = _max_accel([v * v_peak for v in _shape(n_acc, n_dec, 1)])
        while True:
            shape = _shape(na, nd, 0)
            sc = length / sum(shape)
            # rounding the scaled stretches can push the peak speed or the peak accel above the long move's
            if sc <= v_peak and _max_accel([v * sc for v in shape]) <= a_cap * (1 + 1e-9):
                break
            na, nd = na + 1, nd + 1
    scale = length / sum(shape)
    steps = [v * scale for v in shape]
    assert max(steps) <= v_peak * (1 + 1e-9), (length, max(steps))
    return steps, nd


def cumulative(steps, length):
    """Progress after each step; monotone, ends exactly on `length`, never past it."""
    out, s = [], 0.0
    for d in steps:
        s = min(s + d, length)
        out.append(s)
    if out:
        out[-1] = length
    return out


def _sub(a, b):
    return [x - y for x, y in zip(a, b)]


def _norm(a):
    return math.sqrt(sum(x * x for x in a))


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


class SCurveMove:
    """Reference for one straight move, stepped once per control step.

    The goal may move while the move runs (the cups settle after a reset): the reference is the
    planned fraction of the way from the fixed start to the current goal, so it blends into the
    new goal and still ends on it. Each update is recorded.

    Optional hand guard (brake_steps > 0): when the hand, moving at its current speed along the
    path, would reach the goal within brake_steps steps, the reference holds for that step. The
    progress never goes back and never passes the goal.
    """

    def __init__(self, start, goal, v_peak=V_PEAK, n_acc=N_ACC, n_dec=N_DEC, brake_steps=BRAKE_STEPS, limiter=None,
                 first_brake_steps=None):
        self.start = list(start)
        self.goal = list(goal)
        self.length0 = _norm(_sub(self.goal, self.start))
        steps, self.n_dec_used = plan(self.length0, v_peak, n_acc, n_dec)
        self.cum = cumulative(steps, self.length0)
        self.dec_start = len(self.cum) - self.n_dec_used     # planned index of the first decel step
        self.last_held = False      # the latest step() held the reference (hand guard)
        self.k = 0                  # next planned step
        self.s = 0.0                # progress in planned steps (= k without the limiter; continuous with it)
        self.limiter = limiter      # V7.3-B ProgressLimiter or None (original integer stepping)
        self.frac = 0.0             # progress fraction 0..1
        self.brake_steps = brake_steps
        # V7.9 (PROJECT_HANDOFF.md 2.4.32): look-ahead of the first guard hold window. None = original (brake_steps
        # everywhere). Otherwise the first window that starts in the decel zone (k >= dec_start) uses this H, kept
        # until the first non-held step; a window that starts before the decel uses brake_steps and still counts as
        # the first one; after the first window brake_steps for good.
        self.first_brake_steps = None if first_brake_steps is None else int(first_brake_steps)
        self._win_H = None          # H of the first window while it lasts
        self._first_done = False
        self._in_window = False
        self.windows = 0            # hold windows started
        self.first_window = None    # dict(start, end, H) in steps_taken (1-based), end = last held step
        self.last_guard = None      # (H, remaining m, speed m/step, held, reason) of the latest step()
        self.release_guard = None   # optional per-move predicate, only called on a proposed hold
        self.holds = 0
        self.goal_updates = []      # (step, shift in m)
        self.steps_taken = 0

    @property
    def planned_steps(self) -> int:
        return len(self.cum)

    @property
    def done(self) -> bool:
        return self.s >= len(self.cum)

    def _cum_at(self, s: float) -> float:
        """Planned travel after progress s (planned steps), linear between the planned samples."""
        n = len(self.cum)
        if s <= 0:
            return 0.0
        if s >= n:
            return self.cum[-1]
        i = int(math.floor(s))
        lo = self.cum[i - 1] if i >= 1 else 0.0
        return lo + (s - i) * (self.cum[i] - lo)

    def _end_window(self):
        if self._in_window:
            self._in_window = False
            if self._win_H is not None:
                self._win_H = None
                self._first_done = True

    def update_goal(self, goal, eps=1e-6):
        shift = _norm(_sub(goal, self.goal))
        if shift > eps:
            self.goal_updates.append((self.steps_taken, shift))
            self.goal = list(goal)

    def ref(self):
        return [s + self.frac * (g - s) for s, g in zip(self.start, self.goal)]

    def step(self, hand=None, hand_prev=None):
        """Advance one control step and return the new reference."""
        self.steps_taken += 1
        self.last_held = False
        self.last_guard = None
        if self.done or self.length0 <= 0:
            self._end_window()
            self.frac = 1.0
            self.k = len(self.cum)
            self.s = float(len(self.cum))
            return self.ref()
        H, reason = self.brake_steps, 'base'
        if self.first_brake_steps is not None and not self._first_done:
            if self._win_H is not None:
                H, reason = self._win_H, 'first_window'
            elif self.k >= self.dec_start:
                H, reason = self.first_brake_steps, 'first_decel'
            else:
                reason = 'before_decel'
        elif self.first_brake_steps is not None:
            reason = 'after_first'
        if self.brake_steps > 0 and hand is not None and hand_prev is not None:
            path = _sub(self.goal, self.start)
            length = _norm(path)
            if length > 0:
                u = [x / length for x in path]
                remaining = _dot(_sub(self.goal, hand), u)
                speed = _dot(_sub(hand, hand_prev), u)
                held = speed > 0 and remaining - speed * H <= 0
                if held and self.release_guard is not None and self.release_guard(self, hand, hand_prev, remaining, speed):
                    held, reason = False, 'slow_tail'
                self.last_guard = (H, remaining, speed, held, reason)
                if held:
                    self.holds += 1
                    self.last_held = True
                    if not self._in_window:
                        self._in_window = True
                        self.windows += 1
                        if self.first_brake_steps is not None and not self._first_done:
                            self._win_H = H
                            self.first_window = dict(start=self.steps_taken, end=self.steps_taken, H=H)
                    elif self._win_H is not None:
                        self.first_window['end'] = self.steps_taken
                    return self.ref()
        self._end_window()
        if self.limiter is not None:
            m = self.limiter.multiplier(self, hand, hand_prev)
            self.s = min(self.s + m, float(len(self.cum)))
            self.k = int(math.floor(self.s + 1e-12))
            self.frac = max(self.frac, min(self._cum_at(self.s) / self.length0, 1.0))
            return self.ref()
        new = self.cum[self.k] / self.length0
        self.frac = max(self.frac, min(new, 1.0))
        self.k += 1
        self.s = float(self.k)
        return self.ref()


def smoothstep(u: float) -> float:
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)


class LateralFeedback:
    """V7.2 (PROJECT_HANDOFF.md 2.4.3): bounded proportional feedback across a carry, off by default.

    Fixed basis from the carry start and its goal (grip offset already in the goal): d along, n = (-d_y, d_x)
    to the left. The nominal reference r, the goal and the hand are never changed; only the command c sent
    to the course IK is: c_xy = r_xy + b n, c_z = r_z.
      e_lat    = (r_xy - h_xy) . n, h = hand read before the command runs
      w        = smoothstep(decel steps taken / ramp), ramp = min(RAMP, decel steps of the plan); 0 in accel
                 and cruise, 1 after the curve ends (the hand still settles on the original goal)
      b_target = clip(w Kp e_lat, -limit, +limit);  b moves towards it by at most `rate` per step
      the hand guard holding the reference freezes b; the command step |c_k - c_(k-1)| stays <= v_max
      (the lateral increment shrinks first, the progress along the move is untouched)
    freeze() at the next phase keeps the last b for place, release and retreat (no jump, no more updates).
    Moves with less horizontal travel than MIN_XY have no basis: b stays 0, the command is r.
    Proportional only: no integral, so a held reference or a saturated joint cannot wind it up.
    """
    KP, LIMIT, RATE, RAMP = 0.5, 0.002, 0.00005, 20

    def __init__(self, start, goal, enabled=False, kp=KP, limit=LIMIT, rate=RATE, ramp=RAMP, v_max=V_PEAK):
        dx, dy = goal[0] - start[0], goal[1] - start[1]
        h = math.hypot(dx, dy)
        self.d = (dx / h, dy / h) if h >= MIN_XY else None
        self.n = None if self.d is None else (-self.d[1], self.d[0])
        self.enabled = bool(enabled) and self.n is not None
        self.kp, self.limit, self.rate, self.ramp, self.v_max = kp, limit, rate, int(ramp), v_max
        self.b = 0.0
        self.frozen = False
        self.prev_cmd = None
        self.extra = None           # V7.4: along offset (-a d) added by AlongFeedback; None = V7.2 arithmetic
        self.count = dict(steps=0, active=0, held_frozen=0, limit_clips=0, rate_clips=0, speed_clips=0)
        self.max_abs_b = 0.0
        self.last = None            # (e_lat, w, b_target, flags) of the latest step

    def weight(self, move) -> float:
        ramp = max(1, min(self.ramp, move.n_dec_used))
        return smoothstep((move.s - move.dec_start) / ramp) if move.s > move.dec_start else 0.0

    def offset(self):
        o = [0.0, 0.0, 0.0] if self.n is None else [self.b * self.n[0], self.b * self.n[1], 0.0]
        if self.extra is not None:
            o = [o[0] + self.extra[0], o[1] + self.extra[1], o[2]]
        return o

    def apply(self, ref):
        o = self.offset()
        return [r + x for r, x in zip(ref, o)]

    def step(self, move, ref, hand):
        """Command for this step of the carry: move has just stepped to `ref`; hand read before the command."""
        self.count['steps'] += 1
        flags = []
        e_lat = w = b_target = None
        if self.enabled and not self.frozen:
            e_lat = (ref[0] - hand[0]) * self.n[0] + (ref[1] - hand[1]) * self.n[1]
            w = self.weight(move)
            if move.last_held:
                self.count['held_frozen'] += 1
                flags.append('held')
            elif w > 0:
                self.count['active'] += 1
                b_target = w * self.kp * e_lat
                if abs(b_target) > self.limit:
                    b_target = math.copysign(self.limit, b_target)
                    self.count['limit_clips'] += 1
                    flags.append('limit')
                db = b_target - self.b
                if abs(db) > self.rate:
                    db = math.copysign(self.rate, db)
                    self.count['rate_clips'] += 1
                    flags.append('rate')
                if self.prev_cmd is not None and db != 0:
                    t = self._speed_ok(ref, db)
                    if t != db:
                        self.count['speed_clips'] += 1
                        flags.append('speed')
                    db = t
                self.b += db
                self.max_abs_b = max(self.max_abs_b, abs(self.b))
        self.prev_before = self.prev_cmd   # V7.4: the previous combined command, for AlongFeedback
        cmd = self.apply(ref)
        self.prev_cmd = cmd
        self.last = (e_lat, w, b_target, flags)
        return cmd

    def _speed_ok(self, ref, db):
        """Largest lateral increment t (same sign as db, |t| <= |db|) with |c_new - c_prev| <= v_max."""
        base = [r + x - p for r, x, p in zip(ref, self.offset(), self.prev_cmd)]   # step with t = 0
        bn = base[0] * self.n[0] + base[1] * self.n[1]
        bb = _dot(base, base)
        disc = bn * bn - bb + self.v_max * self.v_max
        if disc < 0:
            return 0.0
        lo, hi = -bn - math.sqrt(disc), -bn + math.sqrt(disc)       # feasible t in [lo, hi]
        t = min(max(db, lo), hi)
        if t * db < 0:                                               # never push the other way
            return 0.0
        return t

    def freeze(self):
        self.frozen = True

    def summary(self):
        return dict(enabled=self.enabled, kp=self.kp, limit_mm=round(self.limit * 1000, 4),
                    rate_mm=round(self.rate * 1000, 4), ramp=self.ramp,
                    dir=None if self.d is None else [round(c, 5) for c in self.d],
                    final_b_mm=round(self.b * 1000, 4), max_abs_b_mm=round(self.max_abs_b * 1000, 4),
                    frozen=self.frozen, **self.count)


class AlongFeedback:
    """V7.4 (PROJECT_HANDOFF.md 2.4.10): bounded integral feedback along the carry, on top of the lateral one.

    a >= 0 is how far the command is pulled back along the path; the command becomes c = r + b n - a d.
      e_k    = (h_k - r_(k-1)) . d     hand read before the command vs the previous nominal reference (+ = ahead)
      w_k    = the lateral feedback's smoothstep weight (0 in accel and cruise, 1 after the curve ends)
      da_req = clip(KI w_k e_k, -RATE, +RATE);  a_req = clip(a_prev + da_req, 0, A_MAX)
    The largest feasible change from a_prev towards a_req is taken: the command stays inside the original
    along interval [start, goal] and the combined step |c_k - c_(k-1)| stays <= v_max. If a_prev itself is not
    feasible, a stays and the step is flagged. A guard hold freezes a (and b); after the carry a is frozen.
    Only the a actually used is kept (no wind-up). Moves without a horizontal basis: off.

    V7.5-A (hold_retreat=True, PROJECT_HANDOFF.md 2.4.12): on a guard hold in the decel with a forward hand speed,
        x = (h - g) . d,  v = (h - h_prev) . d,  p = max(0, x + 4 v)
        a_goal = min(A_MAX, a_entry + min(4 RATE, w p)),  da = clip(a_goal - a_prev, 0, RATE)
    a_entry = the a in use when this hold window began (taken once); p is recomputed each step, never summed.
    The reference, the progress and b stay frozen; a only grows or stays. Leaving the hold resumes the V7.4 update
    from the a in use (no catch-up, no release at once). Without h_prev, speed or decel weight: frozen as V7.4.

    V7.7-A (damp=True, PROJECT_HANDOFF.md 2.4.21 section 3): only after the first hold window has ended, on non-held
    decel steps: u = e_k - e_(k-1), D_req = clip(kv w u, +-d_lim), dI = clip(Ki w e, +-RATE), a = I + D with
    [L, U] = path & step interval & a_prev +- RATE; D = clip(D_req, [-d_lim, d_lim] & [L - I, U - I]), then
    I = clip(I + dI, [0, A_MAX] & [L - D, U - D]); empty -> keep and mark infeasible. Leaving a hold: I = a, D = 0;
    entering one: the V7.5-A rule takes a = I + D as a_entry. Before the first release identical to V7.6.

    V7.7-B (anti_windup=True, 2.4.21 section 4): from the first release on, non-held decel steps integrate
    e_I = max(0, e + 4 u) when e > 0 and u < 0 (a lead closing within 4 steps adds nothing), else e_I = e; the
    rest (bounds, D, rate) unchanged. Works with or without damp; before the first release identical.

    V7.8 (tail=True, 2.4.29): from the first release on, a non-held step with w > 0 and R = max(0, planned_steps
    - k) <= tail_steps (12) uses tail_ki (0.03) for the integral request clip(Ki_eff w e_I, +-RATE); holds do not
    use up R (k does not advance), after the arrival R = 0. I, D and a carry over unchanged.
    """
    KI, RATE, A_MAX = 0.20, 0.00005, 0.001

    KV, D_LIM = 0.50, 0.00008            # V7.7-A damping gain (steps) and |D| limit (m)
    TAIL_STEPS, TAIL_KI = 12, 0.03       # V7.8 tail window (nominal steps left) and its integral gain

    def __init__(self, lat, enabled=True, ki=KI, rate=RATE, a_max=A_MAX, v_max=V_PEAK, hold_retreat=False,
                 brake_steps=BRAKE_STEPS, damp=False, kv=KV, d_lim=D_LIM, anti_windup=False, tail=False,
                 tail_steps=TAIL_STEPS, tail_ki=TAIL_KI):
        self.lat = lat
        # V7.8 (PROJECT_HANDOFF.md 2.4.29): after the first hold has ended, on non-held decel / waiting steps with
        # R = max(0, planned_steps - k) <= tail_steps the integral gain is tail_ki instead of ki
        self.tail = bool(tail)
        self.tail_steps, self.tail_ki = int(tail_steps), float(tail_ki)
        self.last_tail = None             # (R, ki_eff, dI request, reason) of the latest non-held active step
        self.first_tail = None
        # V7.7-B (PROJECT_HANDOFF.md 2.4.21 section 4): after the first hold has ended, on non-held decel steps the
        # integral input is e_I = max(0, e + 4 u) while a lead is shrinking (e > 0, u < 0), else e
        self.anti_windup = bool(anti_windup)
        self.last_aw = None               # (e, u, e_I) of the latest step where the rule applied, metres
        # V7.7-A (PROJECT_HANDOFF.md 2.4.21): after the first guard hold has ended, on non-held decel steps
        # a = I + D, I the kept position term (Ki), D = clip(kv w u, +-d_lim) the speed term of this step only,
        # u = e_k - e_(k-1) (hand speed minus reference speed along d). D is never added into I.
        self.damp = bool(damp)
        self.kv, self.d_lim = float(kv), float(d_lim)
        self.I, self.D = 0.0, 0.0
        self._was_held = False
        self._released = False            # the first hold window has ended
        self._e_prev = None
        self._ref_pp = None               # r_(k-2), for the logged reference speed
        self.first_damp = None            # move.steps_taken of the first damped step
        self.last_damp = None             # (u, v_h, v_r, D_req, I, D) of the latest damped step, metres
        self.max_abs_d = 0.0
        # V7.5-A (PROJECT_HANDOFF.md 2.4.12): while the guard holds, a may grow by at most 4 x RATE above the a
        # it had when the hold began, towards the predicted pass x + 4 v (hand vs the original goal)
        self.hold_retreat = bool(hold_retreat)
        self.brake = int(brake_steps)
        self.budget = self.brake * float(rate)
        self._in_hold = False
        self._a_entry = None
        self.windows = []                 # per hold window: start, steps, a_entry, a_exit, retreat (m)
        self.last_hold = None             # (x, v, p, a_entry) of the latest held step, metres
        self.d = lat.d
        self.enabled = bool(enabled) and self.d is not None and lat.enabled
        self.ki, self.rate, self.a_max, self.v_max = float(ki), float(rate), float(a_max), float(v_max)
        self.a = 0.0
        self.count = dict(steps=0, active=0, held_frozen=0, rate_clips=0, sat_max=0, sat_zero=0, bound_clips=0,
                          speed_clips=0, infeasible=0, reversals=0)
        if self.hold_retreat:
            self.count.update(hold_windows=0, hold_retreat=0, hold_no_speed=0, hold_no_data=0)
        if self.anti_windup:
            self.count.update(aw_steps=0, aw_cut=0, aw_zero=0)
        if self.tail:
            self.count.update(tail_steps=0, tail_no_release=0)
        if self.damp:
            self.count.update(damp_steps=0, damp_no_data=0, damp_at_limit=0, damp_clips=0, damp_infeasible=0, damp_i_at_max=0)
        self.max_a = 0.0
        self.first_update = None          # move.steps_taken of the first nonzero change
        self.max_backstep = 0.0           # largest step of the command against d (m)
        self._last_da = 0.0
        self.last = None                  # (e, w, a_req, a, flags)
        if self.enabled:
            lat.extra = [0.0, 0.0, 0.0]

    def step(self, move, ref_prev, ref, hand, hand_prev=None):
        """After lat.step(move, ref, hand): update a, return the combined command. hand_prev = the hand one
        step earlier, the same reading the guard used (only needed for hold_retreat)."""
        self.count['steps'] += 1
        lat, d = self.lat, self.d
        flags, e = [], None
        w = a_req = None
        prev_cmd = lat.prev_before if getattr(lat, 'prev_before', None) is not None else None
        damp_now = False
        dI = D_req = None
        self.last_damp = None
        self.last_aw = None
        self.last_tail = None
        if self.enabled and not lat.frozen:
            e = (hand[0] - ref_prev[0]) * d[0] + (hand[1] - ref_prev[1]) * d[1]
            u = None if self._e_prev is None else e - self._e_prev
            w = lat.weight(move)
            self.last_hold = None
            if not move.last_held and self._was_held:          # leaving a hold window
                self._was_held = False
                if self.damp or self.anti_windup or self.tail:
                    self._released = True
                if self.damp:
                    self.I, self.D = self.a, 0.0
            if move.last_held:
                self._was_held = True
                self.count['held_frozen'] += 1
                flags.append('held')
                if self.hold_retreat:
                    if not self._in_hold:                      # entering a hold window: remember a once
                        self._in_hold = True
                        self._a_entry = self.a
                        self.count['hold_windows'] += 1
                        self.windows.append(dict(start=move.steps_taken, steps=0, a_entry=self.a, a_exit=self.a))
                    self.windows[-1]['steps'] += 1
                    if hand_prev is None or w <= 0:
                        self.count['hold_no_data'] += 1
                    else:
                        g = move.goal
                        x = (hand[0] - g[0]) * d[0] + (hand[1] - g[1]) * d[1]
                        v = (hand[0] - hand_prev[0]) * d[0] + (hand[1] - hand_prev[1]) * d[1]
                        pp = max(0.0, x + self.brake * v)
                        self.last_hold = (x, v, pp, self._a_entry)
                        if v > 0:
                            a_goal = min(self.a_max, self._a_entry + min(self.budget, w * pp))
                            da = min(max(a_goal - self.a, 0.0), self.rate)
                            if da > 0:
                                a_req = self.a + da
                                flags.append('hold_retreat')
                        else:
                            self.count['hold_no_speed'] += 1
            elif w > 0:
                self._in_hold, self._a_entry = False, None
                self.count['active'] += 1
                e_i = e
                if self.anti_windup and self._released:
                    self.count['aw_steps'] += 1
                    if e > 0 and u is not None and u < 0:
                        e_i = max(0.0, e + self.brake * u)
                        self.count['aw_cut'] += 1
                        if e_i == 0.0:
                            self.count['aw_zero'] += 1
                        flags.append('aw')
                    self.last_aw = (e, u, e_i)
                ki_eff = self.ki
                if self.tail:
                    R = max(0, move.planned_steps - move.k)
                    reason = 'outside'
                    if R <= self.tail_steps:
                        if self._released:
                            ki_eff, reason = self.tail_ki, 'tail'
                            self.count['tail_steps'] += 1
                            if self.first_tail is None:
                                self.first_tail = move.steps_taken
                            flags.append('tail')
                        else:
                            reason = 'no_release'
                            self.count['tail_no_release'] += 1
                    self.last_tail = (R, ki_eff, ki_eff * w * e_i, reason)
                da = ki_eff * w * e_i
                if abs(da) > self.rate:
                    da = math.copysign(self.rate, da)
                    self.count['rate_clips'] += 1
                    flags.append('rate')
                a_req = self.a + da
                damp_now = self.damp and self._released
                if damp_now:
                    self.count['damp_steps'] += 1
                    if self.first_damp is None:
                        self.first_damp = move.steps_taken
                    dI = da
                    if u is None:
                        D_req = 0.0
                        self.count['damp_no_data'] += 1
                        flags.append('damp_no_data')
                    else:
                        D_req = min(max(self.kv * w * u, -self.d_lim), self.d_lim)
                    a_req = self.I + dI + D_req            # requested total; projected below
                elif a_req > self.a_max:
                    a_req = self.a_max
                    self.count['sat_max'] += 1
                    flags.append('max')
                if not damp_now and a_req < 0:
                    a_req = 0.0
                    self.count['sat_zero'] += 1
                    flags.append('zero')
            else:
                self._in_hold, self._a_entry = False, None
            if a_req is not None:
                # inside the original along interval: (c - start) . d >= 0, i.e. a <= progress of r
                prog = (ref[0] - move.start[0]) * d[0] + (ref[1] - move.start[1]) * d[1]
                lo_b, hi_b = 0.0, min(self.a_max, max(prog, 0.0))
                lo_s, hi_s = -math.inf, math.inf
                if prev_cmd is not None:                       # combined step <= v_max
                    o = lat.offset()                           # b n with the previous -a d
                    q = [ref[i] + o[i] + (self.a * d[i] if i < 2 else 0.0) - prev_cmd[i] for i in range(3)]
                    qd = q[0] * d[0] + q[1] * d[1]
                    disc = qd * qd - _dot(q, q) + self.v_max * self.v_max
                    if disc < 0:
                        lo_s, hi_s = math.inf, -math.inf      # empty
                    else:
                        lo_s, hi_s = qd - math.sqrt(disc), qd + math.sqrt(disc)
                lo, hi = max(lo_b, lo_s), min(hi_b, hi_s)
                if damp_now:
                    # [L, U] = path interval & step bound & a_prev +- rate; D first, then I; no carry-over
                    L, U = max(lo, self.a - self.rate), min(hi, self.a + self.rate)
                    dlo, dhi = max(-self.d_lim, L - self.I), min(self.d_lim, U - self.I)
                    if lo <= self.a <= hi and dlo <= dhi:
                        Dn = min(max(D_req, dlo), dhi)
                        In = min(max(self.I + dI, max(0.0, L - Dn)), min(self.a_max, U - Dn))
                        if Dn != D_req or In != self.I + dI:
                            self.count['damp_clips'] += 1
                            flags.append('damp_clip')
                        if abs(Dn) >= self.d_lim - 1e-15:
                            self.count['damp_at_limit'] += 1
                        self.I, self.D = In, Dn
                        a_new = In + Dn
                        if In >= self.a_max - 1e-15:
                            self.count['damp_i_at_max'] += 1
                        if a_new >= self.a_max - 1e-15:
                            self.count['sat_max'] += 1
                    else:
                        a_new = self.a
                        self.count['infeasible'] += 1
                        self.count['damp_infeasible'] += 1
                        flags.append('infeasible')
                    self.max_abs_d = max(self.max_abs_d, abs(self.D))
                    v_h = None if hand_prev is None else (hand[0] - hand_prev[0]) * d[0] + (hand[1] - hand_prev[1]) * d[1]
                    v_r = None if self._ref_pp is None else (ref_prev[0] - self._ref_pp[0]) * d[0] + (ref_prev[1] - self._ref_pp[1]) * d[1]
                    self.last_damp = (u, v_h, v_r, D_req, self.I, self.D)
                elif lo <= self.a <= hi:
                    a_new = min(max(a_req, lo), hi)
                    if a_new != a_req:
                        flags.append('bound')
                        self.count['speed_clips' if (a_req < lo_s or a_req > hi_s) else 'bound_clips'] += 1
                else:
                    a_new = self.a
                    self.count['infeasible'] += 1
                    flags.append('infeasible')
                dnew = a_new - self.a
                if dnew != 0:
                    if self.first_update is None:
                        self.first_update = move.steps_taken
                    if dnew * self._last_da < 0:
                        self.count['reversals'] += 1
                    self._last_da = dnew
                self.a = a_new
                self.max_a = max(self.max_a, self.a)
                if self.hold_retreat and move.last_held and dnew > 0:
                    self.count['hold_retreat'] += 1
            if self.hold_retreat and move.last_held and self.windows:
                self.windows[-1]['a_exit'] = self.a
            self._e_prev = e                               # measurement history, held steps included
            self._ref_pp = list(ref_prev)
        if self.enabled:
            lat.extra = [-self.a * d[0], -self.a * d[1], 0.0]
        cmd = lat.apply(ref)
        if prev_cmd is not None and d is not None:
            back = -((cmd[0] - prev_cmd[0]) * d[0] + (cmd[1] - prev_cmd[1]) * d[1])
            self.max_backstep = max(self.max_backstep, back)
        lat.prev_cmd = cmd
        self.last = (e, w, a_req, self.a, flags)
        return cmd

    def summary(self):
        out = self._summary()
        if self.anti_windup:
            out.update(anti_windup_on=True)
        if self.tail:
            out.update(tail_on=True, tail_steps_window=self.tail_steps, tail_ki=self.tail_ki, first_tail=self.first_tail)
        if self.damp:
            out.update(damp_on=True, kv=self.kv, d_lim_mm=round(self.d_lim * 1000, 4), first_damp=self.first_damp,
                       released=self._released, max_abs_d_mm=round(self.max_abs_d * 1000, 4),
                       final_i_mm=round(self.I * 1000, 4), final_d_mm=round(self.D * 1000, 4))
        if self.hold_retreat:
            out.update(hold_retreat_on=True, budget_mm=round(self.budget * 1000, 4),
                       windows=[dict(start=w['start'], steps=w['steps'], a_entry_mm=round(w['a_entry'] * 1000, 4),
                                     a_exit_mm=round(w['a_exit'] * 1000, 4),
                                     retreat_mm=round((w['a_exit'] - w['a_entry']) * 1000, 4)) for w in self.windows],
                       hold_retreat_total_mm=round(sum(max(0.0, w['a_exit'] - w['a_entry']) for w in self.windows) * 1000, 4))
        return out

    def _summary(self):
        return dict(enabled=self.enabled, ki=self.ki, rate_mm=round(self.rate * 1000, 4), max_mm=round(self.a_max * 1000, 4),
                    final_a_mm=round(self.a * 1000, 4), max_a_mm=round(self.max_a * 1000, 4), first_update=self.first_update,
                    max_backstep_mm=round(self.max_backstep * 1000, 4), **self.count)


class ProgressLimiter:
    """V7.3-B (PROJECT_HANDOFF.md 2.4.6 section 3): slow the path progress late in the carry decel when the
    hand is already ahead of the nominal reference and still moving forward.

    Only in the decel (progress >= dec_start) and only when the guard did not hold this step (the guard is
    checked first by SCurveMove.step and returns before this is called). With h = hand read before the
    command, h_prev the hand one step earlier, r the reference before this step, g the goal, d the
    horizontal unit vector of the move (all in metres):
        remaining = (g - h) . d,  ahead = (h - r) . d,  v = (h - h_prev) . d   (position difference)
        if v > 0 and ahead > 0:  m_target = smoothstep(clamp(remaining / (lookahead * v), 0, 1))
        else:                    m_target = 1
        m = min(m_target, m_prev + 1 / recover)       (drops at once, recovers over `recover` steps)
    The progress advances by m planned steps (0 <= m <= 1): the reference never goes back, never jumps
    ahead to catch up and never passes the goal. lookahead 12 and recover 12 are starting values, not tuned.
    """
    LOOKAHEAD, RECOVER = 12, 12

    def __init__(self, start, goal, lookahead=LOOKAHEAD, recover=RECOVER):
        dx, dy = goal[0] - start[0], goal[1] - start[1]
        h = math.hypot(dx, dy)
        self.d = (dx / h, dy / h) if h >= MIN_XY else None
        self.lookahead, self.recover = float(lookahead), float(recover)
        self.m = 1.0
        self.count = dict(evaluated=0, triggered=0, limited=0)
        self.first_trigger = None        # SCurveMove.steps_taken when it first triggered
        self.min_m = 1.0
        self.deficit = 0.0               # planned steps not taken because of the limiter
        self.last = None                 # (remaining, ahead, v, m_target, m) in metres / per step

    def multiplier(self, move, hand, hand_prev) -> float:
        m_target, rem = 1.0, None
        ahead = v = None
        if self.d is not None and move.s >= move.dec_start and hand is not None and hand_prev is not None:
            self.count['evaluated'] += 1
            g, r, d = move.goal, move.ref(), self.d
            rem = (g[0] - hand[0]) * d[0] + (g[1] - hand[1]) * d[1]
            ahead = (hand[0] - r[0]) * d[0] + (hand[1] - r[1]) * d[1]
            v = (hand[0] - hand_prev[0]) * d[0] + (hand[1] - hand_prev[1]) * d[1]
            if v > 0 and ahead > 0:
                m_target = smoothstep(rem / (self.lookahead * v))
                self.count['triggered'] += 1
                if self.first_trigger is None:
                    self.first_trigger = move.steps_taken
        m = min(m_target, self.m + 1.0 / self.recover)
        m = min(max(m, 0.0), 1.0)
        if m < 1.0:
            self.count['limited'] += 1
            self.deficit += 1.0 - m
        self.min_m = min(self.min_m, m)
        self.m = m
        self.last = (rem, ahead, v, m_target, m)
        return m

    def summary(self):
        return dict(lookahead=self.lookahead, recover=self.recover, first_trigger=self.first_trigger,
                    min_m=round(self.min_m, 4), deficit_steps=round(self.deficit, 3), **self.count)


# ---------------------------------------------------------------- V7.3-A exact command check
def to_f32(x: float) -> float:
    """x rounded to the nearest float32 (round half to even, as torch does)."""
    return struct.unpack('<f', struct.pack('<f', x))[0]


def next_f32(x: float, direction: float) -> float:
    """The neighbouring float32 of a float32 value x, towards +inf (direction > 0) or -inf."""
    if x == 0.0:
        tiny = struct.unpack('<f', struct.pack('<I', 1))[0]
        return tiny if direction > 0 else -tiny
    bits = struct.unpack('<I', struct.pack('<f', x))[0]
    bits += 1 if (x > 0) == (direction > 0) else -1
    return struct.unpack('<f', struct.pack('<I', bits))[0]


PRECISION = {
    'float32': (to_f32, next_f32),
    'float64': (lambda x: x, lambda x, direction: math.nextafter(x, math.copysign(math.inf, direction))),
}


def exact_along(p, goal, d) -> Fraction:
    """(p - goal) . d over x, y, exact for the given float values (rational arithmetic): its sign is exact."""
    return sum((Fraction(p[i]) - Fraction(goal[i])) * Fraction(d[i]) for i in range(2))


class StrictCommand:
    """V7.3-A (PROJECT_HANDOFF.md 2.4.6 section 2): the command sent to the IK, built and checked exactly.

    goal and d are the original carry goal and direction (never changed). For each step from the carry on:
      theory = (r - g) . d, exact, with r the nominal reference as stored (the lateral offset b n is
               perpendicular to d in exact arithmetic, so it adds nothing here)
      c64    = the command in float64: V7.2 construction r + b n (fix=False), or, with fix=True, built in a
               frame local to the goal: g + ((r - g) + b n)
      cast   = c64 rounded to the precision of the IK tensor (float32 in Isaac Lab)
      final  = cast, or, with fix=True, when theory <= 0 but cast is past the goal by no more than
               `explain` (two units in the last place of the goal coordinates): the neighbouring
               representable values towards -d of the component with the largest |d|, one unit in the last
               place at a time, until the exact projection is <= 0 (at most max_fix steps)
    A step fails when theory > 0, when the cast error is larger than `explain`, or when final is still past
    the goal. The caller sends `final` and checks the values read back from the tensor (check_sent).
    """

    def __init__(self, goal, d, precision='float32', fix=True, max_fix=8):
        self.goal, self.d = [float(goal[0]), float(goal[1]), float(goal[2])], (float(d[0]), float(d[1]))
        self.precision, self.fix, self.max_fix = precision, bool(fix), int(max_fix)
        self.rnd, self.nxt = PRECISION[precision]
        ulp = lambda x: abs(self.nxt(self.rnd(x), 1.0) - self.rnd(x))
        self.explain = 2 * max(ulp(self.goal[0]), ulp(self.goal[1]))
        self.rows = []               # per step: total, event, theory, c64, cast, final, sent (m), fixes, failed
        self.fixed_steps = 0
        self.fix_total = 0
        self.fix_max_m = 0.0
        self.fail = []               # (total, event, why)
        self.max_final = None        # Fraction, largest exact projection of the command sent, in window
        self.first_positive = None   # step index within the window

    def make(self, ref, offset):
        g, d = self.goal, self.d
        if self.fix:
            c64 = [g[0] + ((ref[0] - g[0]) + offset[0]), g[1] + ((ref[1] - g[1]) + offset[1]), ref[2] + offset[2]]
        else:
            c64 = [r + o for r, o in zip(ref, offset)]
        theory = exact_along(ref, g, d)
        cast = [self.rnd(v) for v in c64]
        e_cast = exact_along(cast, g, d)
        final, fixes, why = list(cast), 0, None
        if theory > 0:
            why = 'reference past goal'
        elif e_cast > 0 and e_cast > self.explain:
            why = 'cast error too large'
        elif e_cast > 0 and self.fix:
            i = 0 if abs(d[0]) >= abs(d[1]) else 1          # the component with the largest |d|
            e = e_cast
            while e > 0 and fixes < self.max_fix:
                final[i] = self.nxt(final[i], -1.0 if d[i] > 0 else 1.0)
                fixes += 1
                e = exact_along(final, g, d)
        info = dict(c64=c64, cast=cast, final=final, theory=theory, e_c64=exact_along(c64, g, d), e_cast=e_cast,
                    fixes=fixes, why=why)
        return final, info

    def check_sent(self, total, event, sent, info, in_window: bool):
        """Exact check on the values read back from the tensor actually passed to the IK."""
        e = exact_along(sent, self.goal, self.d)
        why = info['why']
        if why is None and sent != [float(v) for v in info['final']]:
            why = 'tensor differs from the checked command'
        if why is None and e > 0:
            why = 'command past goal after correction' if self.fix else 'command past goal'
        if info['fixes']:
            self.fixed_steps += 1
            self.fix_total += info['fixes']
            self.fix_max_m = max(self.fix_max_m, math.dist(info['cast'][:2], info['final'][:2]))
        if in_window:
            if self.max_final is None or e > self.max_final:
                self.max_final = e
            if e > 0 and self.first_positive is None:
                self.first_positive = len([r for r in self.rows if r[-1]]) + 1
            if why is not None:
                self.fail.append((total, event, why))
        self.rows.append([total, event, float(info['theory']), float(info['e_c64']), float(info['e_cast']), float(e),
                          info['fixes'], why, in_window])
        return why

    @property
    def violated(self) -> bool:
        return bool(self.fail)

    def summary(self):
        return dict(precision=self.precision, fix=self.fix, explain_m=self.explain,
                    max_cmd_m=None if self.max_final is None else float(self.max_final),
                    first_cmd_positive=self.first_positive, cmd_violated=self.violated,
                    fails=[list(f) for f in self.fail[:20]], n_fails=len(self.fail),
                    fixed_steps=self.fixed_steps, fix_total=self.fix_total, fix_max_m=self.fix_max_m,
                    steps=len(self.rows))


class OvershootMonitor:
    """Signed travel past a goal along the horizontal direction of the move, in metres.

    d = horizontal unit vector from the move start to the goal. e = (p_xy - goal_xy) . d:
    negative before the goal, zero on its plane, positive past it. Every positive value counts.
    Moves without horizontal travel (< MIN_XY) report the largest xy drift instead.
    """

    def __init__(self, start, goal):
        dx, dy = goal[0] - start[0], goal[1] - start[1]
        n = math.hypot(dx, dy)
        self.dir = (dx / n, dy / n) if n >= MIN_XY else None
        self.goal = list(goal)
        self.n = 0
        self.max_ref = -math.inf
        self.max_hand = -math.inf
        self.first_hand_over = None
        self.first_ref_over = None
        self.max_hand_step = None
        self.max_drift = 0.0

    def update_goal(self, goal):
        self.goal = list(goal)

    def e(self, p):
        if self.dir is None:
            return None
        return (p[0] - self.goal[0]) * self.dir[0] + (p[1] - self.goal[1]) * self.dir[1]

    def update(self, ref, hand):
        self.n += 1
        if self.dir is None:
            self.max_drift = max(self.max_drift, math.hypot(hand[0] - self.goal[0], hand[1] - self.goal[1]))
            return
        er, eh = self.e(ref), self.e(hand)
        if er > self.max_ref:
            self.max_ref = er
        if er > 0 and self.first_ref_over is None:
            self.first_ref_over = self.n
        if eh > self.max_hand:
            self.max_hand, self.max_hand_step = eh, self.n
        if eh > 0 and self.first_hand_over is None:
            self.first_hand_over = self.n

    @property
    def violated(self) -> bool:
        return self.dir is not None and (self.max_ref > 0 or self.max_hand > 0)

    def summary(self):
        mm = lambda v: None if v is None or v == -math.inf else round(v * 1000, 4)
        return dict(dir=None if self.dir is None else [round(c, 5) for c in self.dir], steps=self.n,
                    max_ref_mm=mm(self.max_ref), max_hand_mm=mm(self.max_hand),
                    first_ref_over=self.first_ref_over, first_hand_over=self.first_hand_over,
                    max_hand_step=self.max_hand_step, max_drift_mm=round(self.max_drift * 1000, 4),
                    violated=self.violated,
                    max_ref_m=None if self.max_ref == -math.inf else self.max_ref,     # unrounded (V7.3-A)
                    max_hand_m=None if self.max_hand == -math.inf else self.max_hand,
                    ref_violated=self.dir is not None and self.max_ref > 0,
                    hand_violated=self.dir is not None and self.max_hand > 0)


# ---------------------------------------------------------------- V7.1 per-segment measurement
# Rows of a paired log: total, phase, ref xyz, hand xyz, blue xyz, pink xyz, width[, v_jac xyz (m/s)].
# In a paired row the hand, cups and width are measured AFTER the command of that row was executed.
STEP_S = 1 / 60                 # control step (s)
DESCENTS = {1: 0, 5: 4}         # vertical phase -> horizontal phase before it (V7 numbering, 0-based)
HORIZONTAL = (0, 4)


def pair_pre_log(log):
    """Turn a pre-step log (hand read before the command ran) into paired rows: the hand after step t
    is the hand read before step t+1. The last row has no successor and is dropped."""
    out = []
    for a, b in zip(log, log[1:]):
        out.append(list(a[:5]) + list(b[5:15]) + [None, None, None])
    return out


def _proj(p, o, d):
    """Along and lateral components (m) of p - o for the horizontal unit vector d."""
    x, y = p[0] - o[0], p[1] - o[1]
    return x * d[0] + y * d[1], -x * d[1] + y * d[0]


def segment_metrics(rows, dirs):
    """Per phase: steps, horizontal overshoot / lateral error, end velocity, descent drift.

    dirs: {phase: horizontal unit vector of that move} for the horizontal phases (from the
    overshoot monitor). Descents use the direction of the move before them. All lengths in mm,
    velocities in mm/step. Values are unrounded floats rounded only for the output."""
    r4 = lambda v: None if v is None else round(v, 4)
    by = {}
    for i, r in enumerate(rows):
        by.setdefault(int(r[1]), []).append(i)
    out = {}
    for ph, idx in sorted(by.items()):
        first, last = rows[idx[0]], rows[idx[-1]]
        m = dict(steps=len(idx), first_total=int(first[0]))
        hand = [rows[i][5:8] for i in idx]
        h0 = rows[idx[0] - 1][5:8] if idx[0] > 0 else hand[0]   # hand when the phase started
        m['xy_drift_max_mm'] = r4(1000 * max(math.hypot(h[0] - h0[0], h[1] - h0[1]) for h in hand))
        d = dirs.get(ph) if ph in HORIZONTAL else dirs.get(DESCENTS.get(ph))
        if ph in HORIZONTAL and d:
            goal = last[2:5]                       # the reference stands on the goal at the end
            al = [_proj(h, goal, d) for h in hand]
            k = max(range(len(al)), key=lambda j: al[j][0])
            m.update(over_max_mm=r4(1000 * al[k][0]), over_step=k + 1,
                     first_over_step=next((j + 1 for j, a in enumerate(al) if a[0] > 0), None),
                     lat_max_mm=r4(1000 * max(abs(a[1]) for a in al)))
            if len(idx) > 1:
                pa, pb = rows[idx[-2]][5:8], rows[idx[-1]][5:8]
                va, vl = _proj(pb, pa, d)
                m.update(end_v_along=r4(1000 * va), end_v_lat=r4(1000 * vl))
            vj = last[15:18] if len(last) >= 18 and last[15] is not None else None
            if vj is not None:
                va, vl = _proj([vj[0], vj[1]], [0, 0], d)
                m.update(end_vjac_along=r4(1000 * va * STEP_S), end_vjac_lat=r4(1000 * vl * STEP_S))
        if ph in DESCENTS and d:
            goal_prev = first[2:5]                 # reference xy = the goal of the move before
            cross = [_proj(h, goal_prev, d) for h in hand]
            drift = [_proj(h, h0, d) for h in hand]
            k = max(range(len(cross)), key=lambda j: cross[j][0])
            kd = max(range(len(drift)), key=lambda j: drift[j][0])
            m.update(cross_prev_goal_max_mm=r4(1000 * cross[k][0]), cross_step=k + 1,
                     drift_along_max_mm=r4(1000 * drift[kd][0]), drift_step=kd + 1,
                     drift_lat_max_mm=r4(1000 * max(abs(a[1]) for a in drift)))
        if ph == 5:
            b, p = rows[idx[0] - 1][8:11] if idx[0] > 0 else first[8:11], rows[idx[0] - 1][11:14] if idx[0] > 0 else first[11:14]
            m['cups_xy_at_place_start_mm'] = r4(1000 * math.hypot(b[0] - p[0], b[1] - p[1]))
        out[ph] = m
    return out


def jacobian_check(rows):
    """Compare J_pos(q) q_dot (world, after the step) with the hand position difference.

    The difference over step t is the mean velocity during the step; it is compared with the mean of
    the Jacobian velocity after steps t-1 and t. Returns mm/step statistics, or None without data."""
    errs, n = [], 0
    for a, b in zip(rows, rows[1:]):
        if len(a) < 18 or a[15] is None or b[15] is None:
            continue
        diff = [(b[5 + i] - a[5 + i]) * 1000 for i in range(3)]
        vj = [(a[15 + i] + b[15 + i]) / 2 * 1000 * STEP_S for i in range(3)]
        errs.append(math.dist(diff, vj))
        n += 1
    if not n:
        return None
    errs.sort()
    return dict(pairs=n, median_mm_per_step=round(errs[n // 2], 4), p95_mm_per_step=round(errs[int(0.95 * (n - 1))], 4),
                max_mm_per_step=round(errs[-1], 4))


# ---------------------------------------------------------------- V7.3 phases 6-8 diagnostics
def _tilt_deg(q):
    """Angle between the body z axis and the world z axis, quaternion (w, x, y, z)."""
    if q is None or any(v is None for v in q):
        return None
    w, x, y, z = q
    n = w * w + x * x + y * y + z * z
    zz = 1 - 2 * (x * x + y * y) / n if n > 0 else 1.0
    return math.degrees(math.acos(min(1.0, max(-1.0, zz))))


def late_metrics(rows, late, b_frozen=None):
    """Phases 6-8 (place, release, retreat; events 5-7) from the paired post-step log and the late log.

    rows: total, phase, ref xyz, hand xyz, blue xyz, pink xyz, width, ...; late: total, phase, blue quat,
    pink quat, left finger xyz, right finger xyz. Base = the last carry row (the place start). Lengths in mm,
    steps counted inside the phase from 1."""
    carry = [x for x in rows if x[1] == 4]
    after = [x for x in rows if x[1] >= 5]
    if not carry or not after:
        return None
    base = carry[-1]
    step_in = {}
    for x in after:
        step_in[x[0]] = step_in.get(('n', x[1]), 0) + 1
        step_in[('n', x[1])] = step_in[x[0]]
    where = lambda x: [int(x[1]) + 1, step_in[x[0]]]
    out = dict(b_frozen_mm=None if b_frozen is None else round(b_frozen * 1000, 4))
    for name, k in (('blue', 8), ('pink', 11)):
        disp = [(1000 * math.hypot(x[k] - base[k], x[k + 1] - base[k + 1]), x) for x in after]
        m, xm = max(disp, key=lambda t: t[0])
        first = next((x for dd, x in disp if dd > 1.0), None)
        prev, jumps = base, []
        for x in after:
            jumps.append((1000 * math.hypot(x[k] - prev[k], x[k + 1] - prev[k + 1]), x))
            prev = x
        j, xj = max(jumps, key=lambda t: t[0])
        net = {}
        for ev in (5, 6, 7):
            ph = [x for x in rows if x[1] == ev]
            before = [x for x in rows if x[1] == ev - 1]
            if ph and before:
                a, z = before[-1], ph[-1]
                net[str(ev + 1)] = round(1000 * math.hypot(z[k] - a[k], z[k + 1] - a[k + 1]), 3)
        out[name] = dict(max_disp_mm=round(m, 3), max_disp_at=where(xm), first_over_1mm_at=None if first is None else where(first),
                         max_step_jump_mm=round(j, 3), max_step_jump_at=where(xj), net_per_phase_mm=net)
    out['cups_xy_mm_at_phase_end'] = {}
    for ev in (4, 5, 6, 7):
        ph = [x for x in rows if x[1] == ev]
        if ph:
            z = ph[-1]
            out['cups_xy_mm_at_phase_end'][str(ev + 1)] = round(1000 * math.hypot(z[8] - z[11], z[9] - z[12]), 3)
    out['width_mm_at_phase_end'] = {str(ev + 1): round(1000 * [x for x in rows if x[1] == ev][-1][14], 3)
                                    for ev in (4, 5, 6, 7) if any(x[1] == ev for x in rows)}
    tl = [x for x in late if x[1] >= 5 and x[2] is not None]
    if tl:
        tb = [(_tilt_deg(x[2:6]), x) for x in tl]
        tp = [(_tilt_deg(x[6:10]), x) for x in tl]
        mb, xb = max(tb, key=lambda t: t[0])
        mp, xp = max(tp, key=lambda t: t[0])
        out['tilt_deg'] = dict(blue_max=round(mb, 3), blue_at=where(xb), pink_max=round(mp, 3), pink_at=where(xp),
                               blue_place_start=round(_tilt_deg(tl[0][2:6]), 3))
    fl = [x for x in late if x[1] == 7 and x[10] is not None]
    if fl:
        bp = {x[0]: x for x in rows}
        dists = []
        for x in fl:
            r = bp.get(x[0])
            if r is None:
                continue
            for side, o in (('left', 10), ('right', 13)):
                dists.append((1000 * math.hypot(x[o] - r[8], x[o + 1] - r[9]), 1000 * (x[o + 2] - r[10]), side, r))
        if dists:
            dmin = min(dists, key=lambda t: t[0])
            out['retreat_finger_to_blue_axis'] = dict(min_xy_mm=round(dmin[0], 3), dz_mm=round(dmin[1], 3), side=dmin[2],
                                                      at=where(dmin[3]))
    return out
