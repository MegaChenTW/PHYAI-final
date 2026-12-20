"""Tests for the separate repeatability diagnostic."""

import pytest

from report.repetition import flips, invocation, rollout_sources


def test_preserve_changed_and_unchanged_outcomes():
    first = ["succeeded", "failed"]
    rows = [dict(episode=i, status=[first[i % 2], first[i // 2 % 2]]) for i in range(8)]
    assert flips(rows) == {
        "gains": 2,
        "losses": 2,
        "shared_hits": 2,
        "shared_misses": 2,
    }
    with pytest.raises(ValueError):
        flips(rows[:-1])
    rows[5]["status"][0] = "aborted"
    with pytest.raises(ValueError):
        flips(rows)


def test_only_count_and_staged_path_can_differ(tmp_path):
    def command(name, rounds, horizon):
        folder = tmp_path / name
        folder.mkdir()
        line = (
            f"python scripts/rollout.py --eval_rounds {rounds} --policy_checkpoint_path "
            f"outputs/runs/{name}/pretrained_model --policy_action_horizon {horizon}\n"
        )
        (folder / "console.log").write_text(line)
        return invocation(folder, rounds)

    original = command("e1_dev", 32, 100)
    assert original == command("e1_framecheck", 8, 100)
    assert original != command("short", 8, 25)
    with pytest.raises(ValueError):
        invocation(tmp_path / "e1_dev", 8)


def test_missing_scene_source_requires_known_legacy_revision(tmp_path):
    path = tmp_path / "sources.sha256"
    log = tmp_path / "console.log"
    path.write_text("a  scripts/rollout.py\nb  eval/cup_stacking_eval.py\n")
    log.write_text("time\nunknown commit\n")
    with pytest.raises(ValueError, match="Unknown legacy"):
        rollout_sources(tmp_path)
    path.write_text(
        path.read_text()
        + "c  packages/simulator/src/simulator/utils/scene_factors.py\n"
    )
    assert rollout_sources(tmp_path)["scripts/rollout.py"] == "a"
