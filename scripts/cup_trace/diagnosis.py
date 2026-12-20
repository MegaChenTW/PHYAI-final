"""Conservative stage hypotheses from measured trajectories, independent of the official score."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Rules:
    """Diagnostic thresholds, in metres and seconds. See docs/cup_trace.md for their interpretation."""

    baseline_start_s: float = 0.25
    baseline_end_s: float = 0.50
    max_baseline_span_m: float = 0.005
    dwell_s: float = 0.10
    stationary_xy_m: float = 0.015
    stationary_z_m: float = 0.010
    target_motion_m: float = 0.020
    far_hand_m: float = 0.085
    near_hand_m: float = 0.045
    open_gap_m: float = 0.075
    empty_gap_m: float = 0.010
    held_gap_m: float = 0.060
    finger_slack_m: float = 0.003
    partial_lift_m: float = 0.025
    clearance_m: float = 0.080
    elevated_m: float = 0.050
    near_target_m: float = 0.060
    release_window_s: float = 0.50
    separation_m: float = 0.025


RULES = Rules()


@dataclass(frozen=True)
class Diagnosis:
    stage: str
    reason: str
    step: int | None = None


def _vector(row, key, size=3):
    value = row.get(key)
    if value is None:
        return [np.nan] * size
    if not isinstance(value, list) or len(value) != size or any(type(v) not in (int, float) for v in value):
        raise ValueError(f"{key} at episode {row.get('episode')} step {row.get('step')} needs {size} coordinates")
    return value


def _first_sustained(mask, length):
    """Return the first sample of a contiguous event, ignoring single-step spikes."""
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return next((int(i) for i, j in zip(edges[::2], edges[1::2]) if j - i >= length), None)


def _finite(value):
    return float(value) if np.isfinite(value) else None


class Trajectory:
    """One counted slot, from reset through its last observed physics step."""

    def __init__(self, samples: list[dict], dt: float):
        self.rows = samples
        self.dt = dt
        self.steps = np.array([r["step"] for r in samples], dtype=int)
        self.t = self.steps * dt
        self.dwell = max(2, math.ceil(RULES.dwell_s / dt) + 1)
        self.blue, self.pink, self.delta, self.ee, self.fingers = (
            np.array([_vector(r, key, size) for r in samples], dtype=float).reshape(-1, size)
            for key, size in (("blue_xyz", 3), ("pink_xyz", 3), ("delta_xyz", 3), ("ee_xyz", 3), ("finger_pos", 2))
        )
        self.ee_distance = np.linalg.norm(self.ee - self.blue, axis=1)
        self.gap = self.fingers.sum(axis=1)
        # The two measured finger joints have a 40 mm opening target each. Ignore implausible
        # measurements (including values in unrelated units) instead of treating them as openings.
        self.gap[
            ((self.fingers < -RULES.finger_slack_m) | (self.fingers > 0.040 + RULES.finger_slack_m)).any(axis=1)
        ] = np.nan
        self.target_xy = np.linalg.norm(self.delta[:, :2], axis=1)
        self.baseline = (self.t >= RULES.baseline_start_s) & (self.t <= RULES.baseline_end_s)
        self.motion = self.t >= RULES.baseline_end_s
        self.blue_ref = self._reference(self.blue)
        self.pink_ref = self._reference(self.pink)
        self.rise = self.blue[:, 2] - self.blue_ref[2]
        self.shift = np.linalg.norm(self.blue[:, :2] - self.blue_ref[:2], axis=1)
        self.pink_shift = np.linalg.norm(self.pink - self.pink_ref, axis=1)
        # Evaluate the signed world offset in simulation precision. Do not round the CSV or subtract
        # already origin-adjusted coordinates for this check.
        offset = self.delta.astype(np.float32)
        self.aligned = (np.abs(offset[:, :2]) <= np.float32(0.02)).all(axis=1)
        self.strict = self.aligned & (offset[:, 2] >= np.float32(0.08)) & (offset[:, 2] <= np.float32(0.10))
        self.lifted = self.motion & (self.rise >= RULES.clearance_m) & (self.delta[:, 2] >= RULES.clearance_m)
        self.lift_index = _first_sustained(self.lifted, self.dwell)
        self.carry = np.zeros_like(self.motion)
        if self.lift_index is not None:
            self.carry[self.lift_index :] = self.rise[self.lift_index :] >= RULES.elevated_m

    def _reference(self, xyz):
        window = xyz[self.baseline]
        if (
            len(window) < 2
            or not np.isfinite(window).all()
            or np.ptp(window, axis=0).max() > RULES.max_baseline_span_m
        ):
            return np.full(3, np.nan)
        return np.median(window, axis=0)

    def quality(self, result: dict | None) -> str:
        """Missing data and contradictions prevent diagnosis. The official log stays authoritative."""
        if not result:
            return "missing result"
        if not self.rows or self.rows[0]["type"] != "reset" or self.steps[0] != 0:
            return "missing reset"
        if (
            (len(self.steps) < 2 and result["status"] != "aborted")
            or (np.diff(self.steps) != 1).any()
            or self.steps[-1] != result["step"]
        ):
            return "incomplete step sequence"
        if not np.isfinite([self.blue, self.pink, self.delta]).all():
            return "missing cup position"
        if not np.allclose(self.blue - self.pink, self.delta, atol=1e-5, rtol=0):
            return "inconsistent cup offsets"
        for key in ("blue_xyz", "pink_xyz", "delta_xyz"):
            if not np.allclose(_vector(result, key), self.rows[-1][key], atol=1e-6, rtol=0):
                return "result differs from last measured step"
        if any(r.get("strict_success") is not bool(ok) for r, ok in zip(self.rows, self.strict)):
            return "missing or inconsistent strict verdict"
        if result.get("strict_success") is not bool(self.strict[-1]):
            return "inconsistent terminal strict verdict"
        if "first_strict_step" in result and result["first_strict_step"] != self.first_strict:
            return "inconsistent first strict step"
        return ""

    @property
    def first_strict(self):
        return next((r["step"] for r in self.rows if r.get("strict_success") is True), None)

    def metrics(self):
        def extreme(values, fn):
            valid = values[self.motion & np.isfinite(values)]
            return float(fn(valid)) if len(valid) else None

        return {
            "motion_samples": sum(r["type"] == "step" for r in self.rows),
            "ee_samples": int(np.isfinite(self.ee_distance).sum()),
            "finger_samples": int(np.isfinite(self.gap).sum()),
            "baseline_blue_z_m": _finite(self.blue_ref[2]),
            "peak_rise_m": extreme(self.rise, max),
            "max_blue_xy_shift_m": extreme(self.shift, max),
            "max_pink_shift_m": extreme(self.pink_shift, max),
            "min_target_xy_m": extreme(self.target_xy, min),
            "min_carry_target_xy_m": extreme(np.where(self.carry, self.target_xy, np.nan), min),
            "min_ee_blue_m": float(np.nanmin(self.ee_distance)) if np.isfinite(self.ee_distance).any() else None,
            "min_finger_gap_m": extreme(self.gap, min),
            "max_finger_gap_m": extreme(self.gap, max),
            "first_clearance_step": int(self.steps[self.lift_index]) if self.lift_index is not None else None,
            "first_strict_step": self.first_strict,
        }

    def as_rows(self):
        for i, sample in enumerate(self.rows):
            point = {
                "run_id": sample["run_id"],
                "episode": sample["episode"],
                "env_id": sample["env_id"],
                "step": sample["step"],
                "sim_time_s": self.t[i],
                "phase": sample.get("phase"),
                "strict_success": sample.get("strict_success"),
            }
            for name, values in (("blue", self.blue), ("pink", self.pink), ("delta", self.delta), ("ee", self.ee)):
                point.update({f"{name}_{axis}_m": _finite(value) for axis, value in zip("xyz", values[i])})
            point.update(
                finger1_m=_finite(self.fingers[i, 0]),
                finger2_m=_finite(self.fingers[i, 1]),
                finger_gap_m=_finite(self.gap[i]),
                target_xy_m=_finite(self.target_xy[i]),
                rise_m=_finite(self.rise[i]),
                ee_blue_m=_finite(self.ee_distance[i]),
            )
            yield point

    def diagnose(self) -> Diagnosis:
        """Call only for a complete, consistent failed attempt."""
        r = RULES
        if not np.isfinite([self.blue_ref, self.pink_ref]).all() or self.motion.sum() < self.dwell:
            return Diagnosis("unknown", "No stable settled reference or too little subsequent motion.")
        if self.first_strict is not None:
            return Diagnosis(
                "unknown", "A transient strict hit preceded the final failed position.", self.first_strict
            )
        if np.linalg.norm(self.blue_ref[:2] - self.blue[0, :2]) > r.stationary_xy_m:
            return Diagnosis("unknown", "Blue moved laterally before the settled reference.")
        if abs(self.blue_ref[2] - self.pink_ref[2]) > r.stationary_z_m:
            return Diagnosis("unknown", "The cups were already at different heights during settling.")
        if np.max(self.pink_shift[self.motion]) > r.target_motion_m:
            return Diagnosis("unknown", "Pink cup moved beyond the target stability limit.")
        if self.lift_index is None:
            return self._before_clearance()

        # Consider a single continuous carry. A later roll along the table cannot count as alignment.
        airborne = self.carry
        dropped = np.flatnonzero((self.t > self.t[self.lift_index]) & ~airborne)
        if len(dropped) and airborne[dropped[0] :].any():
            return Diagnosis("unknown", "Multiple elevation intervals make the failed action ambiguous.")
        closest = int(np.argmin(np.where(airborne, self.target_xy, np.inf)))
        near = airborne & (self.target_xy <= r.near_target_m)
        if not near.any():
            return Diagnosis(
                "transport",
                "Blue cleared the target height but stayed outside the target region while elevated.",
                int(self.steps[closest]),
            )
        if _first_sustained(near, self.dwell) is None:
            return Diagnosis("unknown", "Only a brief pass through the target region.", int(self.steps[closest]))
        if not (airborne & self.aligned).any():
            return Diagnosis(
                "alignment",
                "Blue entered the target region but never met both horizontal tolerances while elevated.",
                int(self.steps[closest]),
            )
        release = self._release(airborne & self.aligned)
        if release is not None:
            return Diagnosis(
                "release",
                "Measured reopening over the target preceded cup descent and separation from the hand.",
                int(self.steps[release]),
            )
        return Diagnosis(
            "unknown",
            "Blue reached horizontal alignment, but release and placement cannot be separated.",
            int(self.steps[closest]),
        )

    def _before_clearance(self):
        r = RULES
        observed = self.motion
        hand = np.isfinite(self.ee_distance) & np.isfinite(self.gap)
        near = observed & (self.ee_distance <= r.near_hand_m)
        opened = self.gap >= r.open_gap_m
        peak = int(np.argmax(np.where(observed, self.rise, -np.inf)))
        if np.max(self.shift[observed]) > r.stationary_xy_m:
            return Diagnosis("unknown", "Blue moved laterally without clear sustained lift.")
        if np.max(np.abs(self.rise[observed])) <= r.stationary_z_m:
            if not np.isfinite(self.ee_distance).all():
                return Diagnosis(
                    "unknown", "No lift observed. Missing hand positions prevent separating approach from grasp."
                )
            nearest = int(np.argmin(self.ee_distance))
            if self.ee_distance[nearest] > r.far_hand_m:
                return Diagnosis(
                    "approach",
                    "The hand stayed far from the stationary blue cup throughout.",
                    int(self.steps[nearest]),
                )
            if hand.all():
                empty = _first_sustained(near & (self.gap <= r.empty_gap_m), self.dwell)
                if (
                    empty is not None
                    and empty > 0
                    and near[empty - 1]
                    and self.gap[empty - 1] > r.empty_gap_m
                    and (opened[:empty] & near[:empty]).any()
                ):
                    return Diagnosis(
                        "grasp", "Fingers closed nearly empty near blue without moving it.", int(self.steps[empty])
                    )
                hover = _first_sustained(near, self.dwell)
                if hover is not None and opened[observed].all():
                    return Diagnosis(
                        "grasp",
                        "Hand reached blue and fingers remained open without a lift.",
                        int(self.steps[hover]),
                    )
            return Diagnosis(
                "unknown", "No lift observed. The hand trace does not establish an empty or absent grasp."
            )
        held = near & (self.gap > r.empty_gap_m) & (self.gap <= r.held_gap_m)
        raised = _first_sustained(held & (self.rise >= r.partial_lift_m), self.dwell)
        if raised is not None and self.rise[peak] < r.clearance_m:
            low = np.flatnonzero(held[:raised] & (np.abs(self.rise[:raised]) <= r.stationary_z_m))
            if (
                len(low)
                and opened[: low[-1]].any()
                and held[low[-1] : raised].all()
                and self.ee[raised, 2] - self.ee[low[-1], 2] >= r.partial_lift_m
            ):
                return Diagnosis(
                    "lift",
                    "Blue and the narrowed gripper rose together but never reached clearance height.",
                    int(self.steps[peak]),
                )
        return Diagnosis(
            "unknown", "Insufficient evidence to separate a partial lift, a bump or a drop.", int(self.steps[peak])
        )

    def _release(self, over_target):
        r = RULES
        near = self.ee_distance <= r.near_hand_m
        held = over_target & near & (self.gap > r.empty_gap_m) & (self.gap <= r.held_gap_m)
        opened = self.gap >= r.open_gap_m
        window = math.ceil(r.release_window_s / self.dt)
        reopening = opened & np.r_[False, ~opened[:-1]]
        for i in np.flatnonzero(over_target & near & reopening):
            start = max(0, i - window)
            end = min(len(self.rows), i + window + 1)
            if _first_sustained(held[start:i], self.dwell) is None:
                continue
            if not np.isfinite(self.gap[start:end]).all() or not np.isfinite(self.ee_distance[start:end]).all():
                continue
            separated = self.ee_distance >= self.ee_distance[i] + r.separation_m
            down = self.blue[:, 2] <= self.blue[i, 2] - r.separation_m
            if _first_sustained((opened & separated & down)[i + 1 : end], self.dwell) is not None:
                return i
        return None
