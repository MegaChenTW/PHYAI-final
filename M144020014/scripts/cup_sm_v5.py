"""V5 constant-speed state machine (simplified from V4-Simple).

Only three motion types, so the demonstrations stay easy to imitate:
  * fast move  : the commanded reference point travels a straight line at FAST per step
  * slow move  : vertical only, the reference travels at SLOW per step
  * hold       : the reference stands still (settle, close or open the gripper)
The reference stops exactly on its goal; the hand lags behind it and converges during the hold
that follows. No arrival, contact or set-down detection. Each phase ends HOLD steps after its
reference reached the goal (MAX_PHASE_STEPS is only a safety cap).

Heights are relative to the cup roots on the table: travel at TRAVEL_DZ, grasp at GRASP_DZ
(V4 measured palm contact at 67.0-67.1 mm), place where the blue root rests STACK_DZ above the pink root.
"""
import math

import torch

from simulator.datagen.state_machine import cup_stacking as _official

OPEN, CLOSE = _official._GRIPPER_OPEN, _official._GRIPPER_CLOSE
BLUE, PINK = _official._BLUE_CUP_NAME, _official._PINK_CUP_NAME

# ---- tunable constants (metres, steps at 60 Hz) ----
FAST = 0.0018          # reference speed of the fast moves, ~80 % of the arm's limit: at 2.2 mm/step the hand
                       # lagged 30-50 mm behind (past the official 18 mm clamp), overshot 9-11 mm and swayed
SLOW = 0.0010          # reference speed of the vertical moves (6 cm/s)
TRAVEL_DZ = 0.20       # hand height above the cup roots for both fast moves
GRASP_DZ = 0.068       # hand height above the blue root when closing
STACK_DZ = 0.092       # blue root above the pink root when stacked (measured in cup_a)
PLACE_PRESS = 0.003    # place goal this far below the resting height, so the cup surely seats
RETREAT_DZ = 0.08      # vertical retreat after release
MAX_PHASE_STEPS = 400  # safety cap per phase

# name, motion, gripper, hold steps after the reference reached its goal
PHASES = [
    ('1 快速移到藍杯上方', 'above_blue', OPEN, 20),
    ('2 垂直下降', 'descend', OPEN, 20),
    ('3 夾緊', 'hold', CLOSE, 30),
    ('4 垂直提起', 'lift', CLOSE, 20),
    ('5 快速水平搬運', 'carry', CLOSE, 40),
    ('6 垂直放置', 'place', CLOSE, 10),
    ('7 鬆開', 'hold', OPEN, 26),
    ('8 垂直撤離', 'retreat', OPEN, 0),
]
PHASE_NAMES = [p[0] for p in PHASES]
SPEED = dict(above_blue=FAST, carry=FAST, descend=SLOW, lift=SLOW, place=SLOW, retreat=SLOW, hold=0.0)


class CupStackingStateMachineV5(_official.CupStackingStateMachine):
    VERSION = 'v5'

    def __init__(self):
        super().__init__()
        self._clear()

    def _clear(self) -> None:
        self._events_dt = [MAX_PHASE_STEPS] * len(PHASES)
        self._ref = None           # commanded reference point (world)
        self._goal_w = None        # goal of the current phase (world)
        self._reached = None       # phase step at which the reference reached the goal
        self._offset_xy = None     # hand xy - blue xy, frozen at carry start
        self.grip_dz = None        # hand z - blue z at place start (diagnostics)
        self.phase_steps = []      # steps used per phase
        self.reach_steps = []      # phase step at which each reference reached its goal (None = capped)
        self.capped = []           # phases ended by MAX_PHASE_STEPS
        self.log = []              # per step: total step, phase, ref xyz, hand xyz, blue xyz, pink xyz
        self._total = 0

    def reset(self):
        super().reset()
        self._clear()

    def advance(self) -> None:
        if self._episode_done:
            return
        if self._step_count + 1 >= self._events_dt[self._event]:
            self.phase_steps.append(self._step_count + 1)
            self.reach_steps.append(self._reached)
            if self._reached is None:
                self.capped.append(self._event)
            self._reached = None
        self._total += 1
        super().advance()

    def _phase_goal(self, env, kind, ee):
        """Goal of the reference. Fixed at phase start except 'above_blue' (the cups settle at first)."""
        blue = env.scene[BLUE].data.root_pos_w
        pink = env.scene[PINK].data.root_pos_w
        if kind == 'above_blue':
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

    def get_action(self, env) -> torch.Tensor:
        robot = env.scene['robot']
        ee = self._ee_pos_w(robot)
        step, event = self._step_count, self._event
        _, kind, grip, hold = PHASES[event]
        if self._ref is None:
            self._initial_ee_pos_w = ee.clone()
            self._ref = ee.clone()

        self._goal_w = self._phase_goal(env, kind, ee)
        err = self._goal_w - self._ref
        dist = torch.linalg.norm(err, dim=-1, keepdim=True)
        speed = SPEED[kind]
        if speed > 0:
            self._ref = self._ref + err * torch.clamp(speed / dist.clamp_min(1e-9), max=1.0)
        if self._reached is None and float(dist.max()) <= max(speed, 1e-9):
            self._reached = step        # the reference stands on its goal from this step
            self._events_dt[event] = step + 1 + hold

        blue = env.scene[BLUE].data.root_pos_w
        pink = env.scene[PINK].data.root_pos_w
        r = lambda t: [round(float(v), 5) for v in t[0]]
        self.log.append([self._total, event] + r(self._ref) + r(ee) + r(blue) + r(pink))

        quat = self._gripper_down_quat_w(robot, env.num_envs, env.device, robot.data.root_quat_w.dtype)
        gripper_cmd = _official._constant_gripper(env.num_envs, env.device, grip)
        return self._joint_position_franka_action(env, self._ref, quat, gripper_cmd)
