"""CPU checks of the additional training distributions."""

import csv
import math

import pytest

from packages.simulator.src.simulator.utils.cup_sampling import (
    CELLS,
    ORIGINS,
    CupSampler,
    cell,
    recovery_delay,
)


def feedback(path, gaps=None):
    with path.open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            "object i j x_min x_max y_min y_max in_area episodes minimum successes trials".split()
        )
        for name, (x, y) in ORIGINS.items():
            for i, j in CELLS:
                writer.writerow(
                    [
                        name,
                        i,
                        j,
                        x + 0.05 * i,
                        x + 0.05 * (i + 1),
                        y + 0.05 * j,
                        y + 0.05 * (j + 1),
                        True,
                        0
                        if gaps is None
                        else (1 if (i, j) in gaps.get(name, set()) else 6),
                        2,
                        0,
                        1 + (i == 2),
                    ]
                )
    return path


@pytest.mark.parametrize("targeted", [True, False])
def test_sampling(tmp_path, targeted):
    source = feedback(tmp_path / "feedback.csv") if targeted else None
    s = CupSampler(670, source)
    replica = CupSampler(670, source)
    for _ in range(13):
        positions = s.batch(4)
        assert positions == replica.batch(4)
        for pos in positions:
            assert math.dist(*pos.values()) >= 0.11
            assert all(cell(k, v) in CELLS for k, v in pos.items())
            s.accept(pos)
            replica.accept(pos)
    if targeted:
        assert min(s.counts.values()) >= 2
    assert sum(s.counts.values()) == 104


def test_bad_feedback(tmp_path):
    path = feedback(tmp_path / "feedback.csv")
    path.write_text(path.read_text().replace("8.8,", "8.9,"))
    with pytest.raises(ValueError):
        CupSampler(100, path)


def test_edges():
    assert cell("pink_cup", (9.2, 6.58)) == (3, 3)
    assert cell("blue_cup", (8.85, 6.38)) == (1, 0)
    assert cell("blue_cup", (9.001, 6.48)) is None


def test_hard_cells_still_get_proposals_without_taking_every_slot(tmp_path):
    s = CupSampler(1103, feedback(tmp_path / "feedback.csv"))
    hard = {"blue_cup": (0, 3), "pink_cup": (3, 3)}
    for k in ORIGINS:
        for ij in CELLS:
            s.counts[k, ij] = 0 if ij == hard[k] else 3
        s.tries[k, hard[k]] = 8
    for _ in range(24):
        samples = s.batch(4)
        for i, name in enumerate(ORIGINS):
            assert [
                j
                for j, pos in enumerate(samples)
                if cell(name, pos[name]) == hard[name]
            ] == [i]
        # Two persistent failures per round. Other slots must still advance the quota.
        for poses in samples[2:]:
            s.accept(poses)
    for k in ORIGINS:
        assert s.counts[k, hard[k]] == 0
        assert sum(s.counts[k, ij] for ij in CELLS) == 3 * 15 + 48


@pytest.mark.parametrize("use_grid", [False, True])
def test_replay_sampling_is_sensitive_to_logged_outcomes(tmp_path, use_grid):
    from scripts.cup_pipeline.collection_evidence import replay_positions

    grid = feedback(tmp_path / "feedback.csv") if use_grid else None
    s = CupSampler(123, grid)
    header = {"seed": 123, "num_envs": 4}
    resets, steps, results = {}, {}, {}
    for start in range(0, 32, 4):
        for i, pair in enumerate(s.batch(4), start=start):
            row = {name[:4] + "_xyz": [*xy, 1.0] for name, xy in pair.items()}
            resets[i] = row
            steps[i] = row
            results[i] = {"status": "failed" if i % 3 == 1 else "succeeded"}
            if grid and results[i]["status"] == "succeeded":
                s.accept(pair)
    check = replay_positions(header, resets, steps, results, grid)
    assert check["replayed"] == 32 and check["max_axis_error_m"] == 0
    if use_grid:
        changed = {i: {"status": "failed"} for i in results}
        with pytest.raises(ValueError, match="disagrees"):
            replay_positions(header, resets, steps, changed, grid)
    resets[8]["blue_xyz"][0] -= 0.001
    with pytest.raises(ValueError, match="disagrees"):
        replay_positions(header, resets, steps, results, grid)


def test_probe_starts_preserve_order_and_check_public_constraints(tmp_path):
    import json
    from packages.simulator.src.simulator.utils.cup_sampling import fixed_starts

    path = tmp_path / "test.json"
    examples = [
        {"blue_cup": [8.82, 6.56], "pink_cup": [9.01, 6.55]},
        {"blue_cup": [8.89, 6.53], "pink_cup": [9.08, 6.40]},
    ]
    path.write_text(json.dumps(examples))
    assert fixed_starts(path, 2) == examples
    with pytest.raises(ValueError, match="one start"):
        fixed_starts(path, 1)
    examples[0]["blue_cup"] = [8.99, 6.56]
    path.write_text(json.dumps(examples))
    with pytest.raises(ValueError, match="11 cm"):
        fixed_starts(path, 2)
    examples[0]["pink_cup"] = [9.3, 6.56]
    path.write_text(json.dumps(examples))
    with pytest.raises(ValueError, match="public"):
        fixed_starts(path, 2)


def test_stratified_timing_diagnostic_has_matched_marginal_coverage():
    from scripts.cup_pipeline.expert_probe import stratified

    for seed in (2213, 2214):
        proposals = stratified(seed)
        assert proposals == stratified(seed)
        assert list(proposals) == list(range(1, 17))
        for name in ORIGINS:
            assert sorted(cell(name, v[name]) for v in proposals.values()) == CELLS
        assert all(math.dist(*v.values()) >= 0.11 for v in proposals.values())
    assert stratified(2213) != stratified(2214)


def test_balanced_starts_span_marginals_and_new_pairs_if_accepted(tmp_path):
    s = CupSampler(1105, balanced=True)
    with pytest.raises(ValueError, match="E1 prefix"):
        CupSampler(1105, feedback(tmp_path / "grid.csv"), balanced=True)
    for _ in range(25):
        for pos in s.batch(4):
            assert math.dist(*pos.values()) >= 0.11
            s.accept(pos)
    assert len(s.pairs) == 100
    assert len(s.counts) == 32
    assert set(s.counts.values()) == {6, 7}


def test_balanced_replay_uses_recorded_cell_after_drift():
    from scripts.cup_pipeline.collection_evidence import replay_positions

    s = CupSampler(1105, balanced=True)
    header = {"seed": 1105, "num_envs": 4}
    reset, first, results = {}, {}, {}
    for start in range(0, 52, 4):
        for i, pos in enumerate(s.batch(4), start=start):
            reset[i] = {name[:4] + "_xyz": [*xy, 1.0] for name, xy in pos.items()}
            results[i] = {"status": "succeeded" if i % 3 else "failed"}
            recorded = {name: [x + 0.012, y + 0.002] for name, (x, y) in pos.items()}
            first[i] = {name[:4] + "_xyz": [*xy, 1.0] for name, xy in recorded.items()}
            if i % 3:
                s.accept(recorded)
    replay = replay_positions(header, reset, first, results, balanced=True)
    assert replay["max_axis_error_m"] == 0 and replay["profile"] == "balanced"
    with pytest.raises(ValueError, match="disagrees"):
        replay_positions(header, reset, reset, results, balanced=True)


@pytest.mark.parametrize("pink_gap", [True, False])
def test_matched_proposals_are_independent_of_which_episodes_survive(
    tmp_path, pink_gap
):
    from scripts.cup_pipeline.collection_evidence import replay_positions

    gaps = {
        "blue_cup": {(0, 2), (0, 3), (1, 3)},
        "pink_cup": {(3, 0)} if pink_gap else set(),
    }
    reference = feedback(tmp_path / "regions.csv", gaps)
    stream = CupSampler(1107, reference, recovery=True)
    frozen = stream.counts.copy()
    header = {"seed": 1107, "num_envs": 4}
    resets = {}
    for b in range(72):
        assert stream.batch_index == b
        assert recovery_delay(b, 0) == 0
        assert recovery_delay(b, 15) == (15 if b % 3 == 0 else 0)
        for i, pos in enumerate(stream.batch(4), start=4 * b):
            assert math.dist(*pos.values()) >= 0.11
            for k, name in enumerate(ORIGINS):
                ij = cell(name, pos[name])
                assert ij in CELLS
                assert (ij in gaps[name]) == (bool(gaps[name]) and k == b % 3)
                for idx, x, origin in zip(ij, pos[name], ORIGINS[name], strict=True):
                    assert 0.007 <= x - origin - 0.05 * idx <= 0.043
            resets[i] = {k[:4] + "_xyz": [*v, 1.0] for k, v in pos.items()}
    assert stream.counts == frozen
    with pytest.raises(ValueError, match="ignore acceptance"):
        stream.accept(pos)
    for status in ("succeeded", "failed"):
        outcomes = {k: {"status": status} for k in resets}
        verified = replay_positions(
            header, resets, {}, outcomes, reference, recovery=True
        )
        assert verified == {
            "profile": "recovery",
            "replayed": 288,
            "max_axis_error_m": 0,
        }
    resets[16]["pink_xyz"][0] += 0.002
    with pytest.raises(ValueError, match="disagrees"):
        replay_positions(header, resets, {}, outcomes, reference, recovery=True)


def test_matched_proposals_need_real_blue_gaps_and_covered_cells(tmp_path):
    with pytest.raises(ValueError, match="development grid"):
        CupSampler(1107, recovery=True)
    for gaps in (None, {}, {"pink_cup": {(0, 3)}}, {"blue_cup": set(CELLS)}):
        grid = feedback(tmp_path / "grid.csv", gaps)
        with pytest.raises(ValueError, match="blue gap"):
            CupSampler(1107, grid, recovery=True)
    grid = feedback(tmp_path / "grid.csv", {"blue_cup": {(0, 3)}})
    grid.write_text(grid.read_text().replace("True,6,2,0,1", "True,6,2,2,1"))
    with pytest.raises(ValueError, match="counts"):
        CupSampler(1107, grid, recovery=True)
    for batch, steps in ((-1, 15), (2, 14), (3, -1)):
        with pytest.raises(ValueError, match="schedule"):
            recovery_delay(batch, steps)
