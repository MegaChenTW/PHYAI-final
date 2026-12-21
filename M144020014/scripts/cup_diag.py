"""Read-only per-attempt diagnostics for record-cups.py.

Nothing here changes actions, resets or what the recorder saves. Each attempt
becomes one JSON line: start state, gripper/cup events, the final offsets and a
tentative failure label. Raw values are kept so the labels can be re-derived.
"""
import json, math, time

# Thresholds (metres, m/s). Labels are heuristics; the raw numbers are logged too.
LIFT_DZ = 0.03          # blue cup counts as lifted when 3 cm above its start height
LOST_DIST = 0.05        # blue cup counts as lost when it drifts 5 cm from its grip offset
EJECT_SPEED = 0.6       # a lost cup this fast counts as ejected rather than dropped
KNOCK_XY = 0.02         # pink cup counts as pushed when it moved 2 cm
TIP_UP = math.cos(math.radians(30))  # tipped when the cup axis leans over 30 degrees
EMPTY_WIDTH = 0.005     # finger opening below this while closed means nothing in hand
PUSH_XY = 0.03          # blue cup pushed this far before it is lifted (approach or squeeze)


def _aligned(off):
    """Evaluation success check: |dx|,|dy| <= 2 cm and dz in [8, 10] cm."""
    return abs(off[0]) <= 0.02 and abs(off[1]) <= 0.02 and 0.08 <= off[2] <= 0.10


def _r(v, n=4):
    return [round(float(x), n) for x in v] if isinstance(v, (list, tuple)) else round(float(v), n)


class CupDiag:
    def __init__(self, env, path, header, trace_phases=()):
        import torch
        self.torch = torch
        self.env = env
        robot = env.scene['robot']
        self.robot = robot
        self.hand = int(robot.find_bodies('panda_hand')[0][0])
        names = list(robot.data.joint_names)
        self.fingers = [names.index('panda_finger_joint1'), names.index('panda_finger_joint2')]
        self.arm = [names.index(f'panda_joint{i}') for i in range(1, 8)]
        self.trace_phases = set(trace_phases)  # per-step trace of these state machine phases
        self.blue = env.scene['blue_cup']
        self.pink = env.scene['pink_cup']
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = open(path, 'a', encoding='utf-8')
        self.path = path
        self.ok = True
        self._write(dict(type='header', time=time.strftime('%Y-%m-%d %H:%M:%S'),
                         thresholds=dict(lift_dz=LIFT_DZ, lost_dist=LOST_DIST, eject_speed=EJECT_SPEED,
                                         knock_xy=KNOCK_XY, tip_deg=30, empty_width=EMPTY_WIDTH, push_xy=PUSH_XY,
                                         eval_xy=0.02, eval_dz=[0.08, 0.10]), **header))

    def _write(self, rec):
        self.file.write(json.dumps(rec, ensure_ascii=False) + '\n')
        self.file.flush()

    def _snap(self):
        t = self.torch
        o = self.env.scene.env_origins[0]
        bq, pq = self.blue.data.root_quat_w[0], self.pink.data.root_quat_w[0]
        v = t.cat([
            self.blue.data.root_pos_w[0] - o,
            self.pink.data.root_pos_w[0] - o,
            self.robot.data.body_pos_w[0, self.hand] - o,
            self.robot.data.joint_pos[0, self.fingers],
            self.blue.data.root_lin_vel_w[0],
            (1 - 2 * (bq[1:3] ** 2).sum()).reshape(1),
            (1 - 2 * (pq[1:3] ** 2).sum()).reshape(1),
        ]).tolist()
        return dict(blue=v[0:3], pink=v[3:6], hand=v[6:9], width=v[9] + v[10],
                    speed=math.sqrt(sum(x * x for x in v[11:14])), blue_up=v[14], pink_up=v[15])

    def _brief(self, s, step, **extra):
        return dict(step=step, blue=_r(s['blue']), pink=_r(s['pink']), hand=_r(s['hand']),
                    width=_r(s['width']), offset=_r([s['blue'][i] - s['pink'][i] for i in range(3)]), **extra)

    def start(self, attempt):
        if not self.ok:
            return
        s = self._snap()
        self.a = dict(attempt=attempt, start=self._brief(s, 0), events=[], phases=[], trace=[])
        self.b0, self.p0 = s['blue'], s['pink']
        self.lifted = self.released = False
        self.lift_step = self.lost_step = self.release_step = self.first_aligned = self.unaligned_after = None
        self.grip_d = None
        self.closed = False
        self.phase = None
        self.lost_speed = 0.0
        self.max_blue_z = s['blue'][2]
        self.min_z = min(s['blue'][2], s['pink'][2])
        self.pink_move = 0.0
        self.min_blue_up, self.min_pink_up = s['blue_up'], s['pink_up']
        self.aligned_steps = 0
        self.min_closed_width = None   # tightest finger opening while closed before release
        self.push_before_lift = 0.0    # blue cup xy travel before it was lifted
        self.last = s

    def update(self, step, action, phase=None):
        """Call after every env.step(); phase is the state machine phase index (auto mode)."""
        if not self.ok:
            return
        try:
            self._update(step, action, phase)
        except Exception as e:  # never break the recording because of diagnostics
            self.ok = False
            print('DIAG disabled:', repr(e), flush=True)

    def _update(self, step, action, phase):
        s = self._snap()
        self.last = s
        b, p, h = s['blue'], s['pink'], s['hand']
        closed = float(action[0, 7]) < 0
        dist = math.dist(b, h)
        off = [b[i] - p[i] for i in range(3)]
        self.max_blue_z = max(self.max_blue_z, b[2])
        self.min_z = min(self.min_z, b[2], p[2])
        self.pink_move = max(self.pink_move, math.dist(p[:2], self.p0[:2]))
        self.min_blue_up = min(self.min_blue_up, s['blue_up'])
        self.min_pink_up = min(self.min_pink_up, s['pink_up'])
        ev = self.a['events']
        if phase in self.trace_phases:
            # [step, phase, hand above blue root (m), max |joint command - joint position| (rad), finger opening (m), blue z rise (m)]
            lead = float((action[0, :7] - self.robot.data.joint_pos[0, self.arm]).abs().max())
            self.a['trace'].append([step, phase, round(h[2] - b[2], 5), round(lead, 5), round(s['width'], 4), round(b[2] - self.b0[2], 5)])
        if phase is not None and phase != self.phase:
            self.a['phases'].append(self._brief(s, step, phase=phase))
            self.phase = phase
        if closed != self.closed:
            ev.append(self._brief(s, step, event='close' if closed else 'open'))
            if not closed and self.lifted and not self.released:
                self.released = True
                self.release_step = step
                ev[-1]['aligned'] = _aligned(off)
            self.closed = closed
        if closed and not self.released:
            w = s['width']
            self.min_closed_width = w if self.min_closed_width is None else min(self.min_closed_width, w)
        if not self.lifted:
            self.push_before_lift = max(self.push_before_lift, math.dist(b[:2], self.b0[:2]))
        if not self.lifted and closed and b[2] > self.b0[2] + LIFT_DZ:
            self.lifted, self.lift_step, self.grip_d = True, step, dist
            ev.append(self._brief(s, step, event='lifted', hand_dist=_r(dist)))
        if self.lifted and not self.released and self.lost_step is None and dist > self.grip_d + LOST_DIST:
            self.lost_step = step
            ev.append(self._brief(s, step, event='lost_in_hand', hand_dist=_r(dist), speed=_r(s['speed'])))
        if self.lost_step is not None and not self.released:
            self.lost_speed = max(self.lost_speed, s['speed'])
        if self.released:
            if _aligned(off):
                self.aligned_steps += 1
                if self.first_aligned is None:
                    self.first_aligned = step
                    ev.append(self._brief(s, step, event='aligned'))
                self.unaligned_after = None
            elif self.first_aligned is not None and self.unaligned_after is None:
                self.unaligned_after = step
                ev.append(self._brief(s, step, event='left_alignment', speed=_r(s['speed']),
                                      blue_up=_r(s['blue_up'])))

    def finish(self, steps, sm_success, fell=False, status='done', yaw_offset=None):
        """Classify the attempt from the state before reset. Returns the record (unwritten)."""
        if not self.ok:
            return None
        s = self.last
        off = [s['blue'][i] - s['pink'][i] for i in range(3)]
        eval_ok = _aligned(off)
        grip = self.min_closed_width
        if status != 'done':
            label = status
        elif fell or self.min_z < 0:
            label = 'object_fell_off_table'
        elif eval_ok:
            label = 'success'
        elif not self.lifted:
            label = 'no_grasp_empty' if (grip is not None and grip < EMPTY_WIDTH) else 'no_grasp'
        elif self.lost_step is not None:
            label = 'ejected_in_transit' if self.lost_speed >= EJECT_SPEED else 'dropped_in_transit'
        elif not self.released:
            label = 'not_released'
        elif self.first_aligned is not None:
            label = 'stacked_then_fell'
        else:
            label = 'released_off_target'
        flags = [f for f, on in [
            ('blue_pushed_before_lift', self.push_before_lift > PUSH_XY),
            ('pink_pushed', self.pink_move > KNOCK_XY),
            ('blue_tipped', self.min_blue_up < TIP_UP),
            ('pink_tipped', self.min_pink_up < TIP_UP),
            ('blue_tipped_at_end', s['blue_up'] < TIP_UP),
            ('sm_eval_mismatch', bool(sm_success) != eval_ok),
        ] if on]
        self.a.update(type='attempt', label=label, flags=flags, steps=steps,
                      sm_success=bool(sm_success), eval_success=eval_ok,
                      end=self._brief(s, steps, blue_up=_r(s['blue_up']), pink_up=_r(s['pink_up'])),
                      lift_step=self.lift_step, lost_step=self.lost_step, release_step=self.release_step,
                      first_aligned_step=self.first_aligned, aligned_steps=self.aligned_steps,
                      max_blue_rise=_r(self.max_blue_z - self.b0[2]), lost_speed=_r(self.lost_speed),
                      pink_moved=_r(self.pink_move), min_blue_up=_r(self.min_blue_up),
                      min_pink_up=_r(self.min_pink_up), min_closed_width=None if grip is None else _r(grip),
                      push_before_lift=_r(self.push_before_lift),
                      yaw_offset=None if yaw_offset is None else _r(yaw_offset))
        return self.a

    def write(self, rec, saved_total):
        if rec is None or not self.ok:
            return
        rec['saved_total'] = saved_total
        self._write(rec)
        o = rec['end']['offset']
        print('DIAG', rec['attempt'], rec['label'], ','.join(rec['flags']) or '-',
              'offset', o, 'sm', rec['sm_success'], 'eval', rec['eval_success'], flush=True)

    def close(self):
        try:
            self.file.close()
        except Exception:
            pass
