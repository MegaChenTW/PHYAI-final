"""Training-only cup proposals and matched controller checks in environment-local metres."""

import csv
import json
import math
import random
from collections import Counter
from itertools import product
from pathlib import Path

ORIGINS = {"blue_cup": (8.8, 6.38), "pink_cup": (9.0, 6.38)}
SIZE = 0.05
CELLS = [(i, j) for i in range(4) for j in range(4)]


def cell(name, xy):
    x, y = (a - b for a, b in zip(xy, ORIGINS[name]))
    if min(x, y) < 0 or max(x, y) > SIZE * 4 + 1e-9:
        return None
    return min(3, math.floor(x / SIZE + 1e-9)), min(3, math.floor(y / SIZE + 1e-9))


def recovery_delay(batch, steps):
    """Only one of every three batches comes from missing blue cells."""
    if batch < 0 or steps not in (0, 15):
        raise ValueError("Unexpected recovery schedule")
    return steps if batch % 3 == 0 else 0


class CupSampler:
    def __init__(self, seed, feedback=None, *, balanced=False, recovery=False):
        if balanced and feedback:
            raise ValueError("A fresh balanced collection cannot inherit an E1 prefix")
        if recovery and not feedback:
            raise ValueError("A matched recovery run needs a frozen development grid")
        self.rng = random.Random(seed)
        self.counts = Counter()
        self.failures = Counter()
        self.tries = Counter()
        self.targeted = bool(feedback) or balanced
        self.balanced = balanced
        self.recovery = recovery
        self.batch_index = 0
        self.pairs = Counter()
        if feedback:
            with Path(feedback).open() as f:
                for r in csv.DictReader(f):
                    if r["in_area"] != "True":
                        continue
                    name = r["object"]
                    ij = int(r["i"]), int(r["j"])
                    key = name, ij
                    x, y = ORIGINS[name]
                    expected = [
                        x + ij[0] * SIZE,
                        x + (ij[0] + 1) * SIZE,
                        y + ij[1] * SIZE,
                        y + (ij[1] + 1) * SIZE,
                    ]
                    if (
                        key in self.counts
                        or ij not in CELLS
                        or int(r["minimum"]) != 2
                        or any(
                            not math.isclose(v, float(r[k]))
                            for v, k in zip(
                                expected, ["x_min", "x_max", "y_min", "y_max"]
                            )
                        )
                    ):
                        raise ValueError("Feedback must match the frozen two-cup spec")
                    episodes, trials, successes = (
                        int(r[k]) for k in ("episodes", "trials", "successes")
                    )
                    if episodes < 0 or not 0 <= successes <= trials:
                        raise ValueError("Invalid position or rollout counts")
                    self.counts[key] = episodes
                    self.failures[key] = trials - successes
            if len(self.counts) != 32:
                raise ValueError("Expected the 32 marginal position cells")
        if self.recovery:
            self.covered = {
                k: [ij for ij in CELLS if self.counts[k, ij] >= 2] for k in ORIGINS
            }
            self.missing = {
                k: [ij for ij in CELLS if ij not in self.covered[k]] for k in ORIGINS
            }
            if not all(self.covered.values()) or not self.missing["blue_cup"]:
                raise ValueError(
                    "Need covered cells for each cup and at least one blue gap"
                )

    def eligible(self, name):
        if not self.recovery:
            return CELLS
        role = ("blue_cup", "pink_cup", None)[self.batch_index % 3]
        if role == name and self.missing[name]:
            return self.missing[name]
        return self.covered[name]

    def accept(self, positions):
        if self.recovery:
            raise ValueError("The two matched proposal streams must ignore acceptance")
        for name, xy in positions.items():
            ij = cell(name, xy)
            if ij is not None:
                self.counts[name, ij] += 1
        if self.balanced:
            pair = tuple(cell(k, positions[k]) for k in ORIGINS)
            if None not in pair:
                self.pairs[pair] += 1

    def batch(self, n):
        # Reserve one provisional slot per choice within the current parallel batch.
        pending = Counter()
        pending_pairs = Counter()
        output = []

        def priority(name, ij, slot):
            key = name, ij
            if self.recovery:
                return (
                    self.tries[key]
                    - 0.25 * min(3, self.failures[key])
                    + 0.05 * min(10, self.counts[key]),
                    self.rng.random(),
                )
            observed = self.counts[key] + pending[key]
            tier = int(observed >= 2)
            # E2 showed repeated distal failures. Keep trying an undersampled cell
            # after eight proposals, but let the other slots work on different
            # starts. Separate retry slots avoid pairing two hard cups by default.
            retry_slot = 0 if name == "blue_cup" or n == 1 else 1
            if self.counts[key] < 2 and self.tries[key] >= 8 and slot != retry_slot:
                tier = 2
            return (
                tier,
                observed + 0.15 * self.tries[key] - 0.25 * min(3, self.failures[key]),
                self.rng.random(),
            )

        for slot in range(n):
            if self.targeted:
                ranked = {
                    k: sorted(self.eligible(k), key=lambda ij: priority(k, ij, slot))
                    for k in ORIGINS
                }

                def priority_pair(ranks):
                    if not self.balanced:
                        return sum(ranks)
                    pair = tuple(ranked[k][r] for k, r in zip(ORIGINS, ranks))
                    # Charge half the marginal rank range per previous use.
                    return sum(ranks) + 8 * (self.pairs[pair] + pending_pairs[pair])

                pairs = sorted(
                    product(*(range(len(ranked[k])) for k in ORIGINS)),
                    key=priority_pair,
                )
            else:
                pairs = [(0, 0)] * 64
            for a, b in pairs:
                for _ in range(12 if self.targeted else 1):
                    pos = {}
                    for k, rank in zip(ORIGINS, (a, b)):
                        x, y = ORIGINS[k]
                        if self.targeted:
                            i, j = ranked[k][rank]
                            # Leave room for settling during the recorder's first five steps.
                            pos[k] = (
                                x + i * SIZE + self.rng.uniform(0.007, 0.043),
                                y + j * SIZE + self.rng.uniform(0.007, 0.043),
                            )
                        else:
                            pos[k] = (
                                x + self.rng.random() * 0.2,
                                y + self.rng.random() * 0.2,
                            )
                    if math.dist(*pos.values()) >= 0.11:
                        break
                else:
                    continue
                break
            else:
                raise RuntimeError("Could not find separated cup positions")
            for k, xy in pos.items():
                key = k, cell(k, xy)
                pending[key] += 1
                self.tries[key] += 1
            if self.balanced:
                pending_pairs[tuple(cell(k, pos[k]) for k in ORIGINS)] += 1
            output.append(pos)
        self.batch_index += 1
        return output


def fixed_starts(path, count):
    """One non-training batch with specified initial positions for an expert diagnostic."""
    poses = json.loads(Path(path).read_text())
    if len(poses) != count:
        raise ValueError("Expected one start per environment")
    for p in poses:
        if set(p) != set(ORIGINS) or any(
            len(xy) != 2 or not all(map(math.isfinite, xy)) or cell(k, xy) is None
            for k, xy in p.items()
        ):
            raise ValueError("Expected both cups inside the public rectangle")
        if math.dist(*p.values()) < 0.11:
            raise ValueError("The two cups must be at least 11 cm apart")
    return poses


def place_cups(
    env,
    env_ids,
    feedback: str,
    probe: str = "",
    balanced: bool = False,
    recovery: bool = False,
):
    import torch

    if probe:
        poses = fixed_starts(probe, len(env_ids))
    else:
        if not hasattr(env, "_cup_sampler"):
            env._cup_sampler = CupSampler(
                env.cfg.seed, feedback, balanced=balanced, recovery=recovery
            )
        poses = env._cup_sampler.batch(len(env_ids))
    for name in ORIGINS:
        obj = env.scene[name]
        root = obj.data.default_root_state[env_ids].clone()
        root[:, :2] = torch.tensor([p[name] for p in poses], device=env.device)
        root[:, :3] += env.scene.env_origins[env_ids]
        obj.write_root_pose_to_sim(root[:, :7], env_ids=env_ids)
        obj.write_root_velocity_to_sim(root[:, 7:], env_ids=env_ids)
