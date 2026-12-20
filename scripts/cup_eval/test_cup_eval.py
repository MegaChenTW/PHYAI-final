"""CPU tests with small synthetic LeRobot shards and official-format rollout logs."""

import json
import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from data_verification.rollout_log import read_rollout_log
from data_verification.store import file_sha256

from scripts.cup_eval.__main__ import EVAL, check_public, main
from scripts.cup_eval.pairing import differences, pair
from scripts.cup_eval.report import rate

BLUE = [8.81, 6.39, 1.0]
PINK = [9.11, 6.49, 1.0]


def dataset(root: Path, full=False):
    (root / "meta").mkdir(parents=True)
    (root / "data").mkdir()
    pairs = [(BLUE, PINK)] * 2
    if full:
        pairs = [
            ([8.825 + i * 0.05, 6.405 + j * 0.05, 1.0], [9.025 + i * 0.05, 6.405 + j * 0.05, 1.0])
            for i in range(4)
            for j in range(4)
        ] * 2
    # A second frame at an unrelated position must not inflate first-frame coverage.
    columns = {
        "episode_index": [i for i in range(len(pairs)) for _ in range(2)],
        "frame_index": [0, 1] * len(pairs),
    }
    features = {}
    for c, name in enumerate(("blue_cup", "pink_cup")):
        key = f"object_position.{name}"
        features[key] = {"dtype": "float32", "shape": [3]}
        values = [v for pair in pairs for v in (pair[c], [0.0, 0.0, 0.0])]
        columns[key] = pa.array(values, type=pa.list_(pa.float32(), 3))
    (root / "meta/info.json").write_text(json.dumps({"features": features, "fps": 60}))
    pq.write_table(pa.table(columns), root / "data/demo.parquet")
    return root


def rollout(root, seed=42, *, improved=False, aborted=False):
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{seed}.jsonl"
    records = [
        {
            "type": "header",
            "version": 1,
            "eval_file": "eval/cup_stacking_eval.py",
            "eval_sha256": file_sha256(EVAL),
            "seed": seed,
            "task": "Public-CupStacking-Eval-v0",
            "episode_length_s": 20,
            "num_envs": 1,
            "checkpoint": str(root / "pretrained_model"),
            "robot_base": {"pos": [9, 6, 0.9], "rot": [0.707, 0, 0, 0.707]},
            "fixed_objects": {},
        }
    ]
    positions = [
        (BLUE, PINK),
        (BLUE, [9.11, 6.5801, 1.0]),
        ([8.85, 6.43, 1.0], PINK),
        ([9.00, 6.58, 1.0], [9.20, 6.58, 1.0]),
        ([8.82, 6.4, 1.0], PINK),
    ]
    successes = {0, 1, 3} if improved else {0, 2}
    for i, (blue, pink) in enumerate(positions):
        records.append(
            {
                "type": "episode",
                "episode": i,
                "status": "succeeded" if i in successes else "failed",
                "instruction": "pick up the blue cup and place it on the pink cup.",
                "factors": {
                    "object_position": {"blue_cup": blue, "pink_cup": pink},
                    "lighting": {"rect_light": [3000.0 + seed + i, 4000.0]},
                },
            }
        )
    if aborted:
        records.append({"type": "episode", "episode": len(positions), "status": "aborted", "factors": {}})
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    return path


def run(*args):
    return main(list(map(str, args)))


def read(path):
    return json.loads(path.read_text())


def test_wilson():
    assert rate(0, 0) == {"successes": 0, "trials": 0, "rate": None, "wilson_low": None, "wilson_high": None}
    assert rate(1, 2)["wilson_low"] == pytest.approx(0.09453121)
    assert rate(1, 2)["wilson_high"] == pytest.approx(0.90546879)
    assert rate(10, 10)["wilson_low"] == pytest.approx(0.7224672)
    assert rate(0, 10)["wilson_high"] == pytest.approx(0.2775328)
    assert rate(0, 10)["wilson_low"] == 0
    assert rate(10, 10)["wilson_high"] == 1


def test_end_to_end(tmp_path):
    sparse, dense = tmp_path / "verify-E1", tmp_path / "verify-E2"
    for target, full in ((sparse, False), (dense, True)):
        ds = dataset(tmp_path / f"data-{target.name}", full=full)
        assert run("verify", "--dataset", ds, "--output", target) == 0
        check = read(target / "verify.json")["checks"][0]
        assert check["passed"] == full
        assert len(check["violations"]) == (0 if full else 30)
        assert len(list((target / "store/figures").glob("*.png"))) == 2
        regions = read(target / "summary.json")["regions"]
        assert len(regions) == 32
        assert sum(c["covered"] for c in regions) == (32 if full else 2)
        assert {c["minimum"] for c in regions} == {2}
        assert {c["object"] for c in regions} == {"blue_cup", "pink_cup"}
        assert {(c["i"], c["j"]) for c in regions} == {(i, j) for i in range(4) for j in range(4)}
        assert [(c["x_min"], c["y_min"]) for c in regions[::16]] == [(8.80, 6.38), (9.0, 6.38)]
        assert [(c["x_max"], c["y_max"]) for c in regions[15::16]] == [(9.0, 6.58), (9.2, 6.58)]

    old = {p: file_sha256(p) for p in sparse.rglob("*") if p.is_file()}
    assert run("verify", "--dataset", ds, "--output", sparse) == 1
    first, second = tmp_path / "E1", tmp_path / "E2"
    for target, verify, improved in ((first, sparse, False), (second, dense, True)):
        logs = [rollout(tmp_path / "logs" / target.name, s, improved=improved) for s in (42, 43)]
        assert (
            run(
                "compare",
                "--verification",
                verify,
                "--rollout-log",
                *logs,
                "--output",
                target,
                "--expected-trials",
                5,
            )
            == 0
        )
        assert len(list((target / "store/figures/compare").glob("*.png"))) == 4
        assert len(list((target / "store/findings").glob("*.ttl"))) == 3
        assert (target / "regions.csv").is_file()
        assert "N/A" in (target / "report.md").read_text()
        logs[0].write_text("overwritten by the next rollout")
    summary = read(first / "summary.json")
    assert summary["groups"]["overall"] == rate(4, 10)
    assert summary["groups"]["in"] == rate(2, 4)
    assert summary["groups"]["out"] == rate(2, 6)
    assert summary["groups"]["blue_cup_in"] == rate(2, 6)
    assert summary["groups"]["pink_cup_in"] == rate(4, 6)
    cells = {(c["object"], c["i"], c["j"]): c for c in summary["regions"]}
    assert cells["blue_cup", 1, 1]["successes"] == 2  # inner edge
    assert cells["blue_cup", 3, 3]["trials"] == 2  # upper edge
    assert cells["pink_cup", 2, 4]["episodes"] is None  # outside the spec
    assert cells["pink_cup", 2, 4]["trials"] == 2
    assert cells["pink_cup", 0, 0]["rate"] is None
    assert sum(c["trials"] for c in cells.values()) == 20
    # Two successes remain outside the rectangle even after every required cell is covered.
    assert read(second / "summary.json")["groups"]["in"] == rate(4, 8)
    assert read(second / "summary.json")["groups"]["out"] == rate(2, 2)
    assert {p: file_sha256(p) for p in sparse.rglob("*") if p.is_file()} == old

    pair = tmp_path / "paired"
    assert run("pair", "--baseline", first, "--candidate", second, "--output", pair) == 0
    result = read(pair / "pair.json")
    assert result["matched"]
    assert result["groups"]["overall"]["gained"] == 4
    assert result["groups"]["overall"]["lost"] == 2
    assert result["groups"]["overall"]["share_gained_among_changes"] == rate(4, 6)
    parts = [result["groups"][k] for k in ("inside_both", "newly_covered", "lost_coverage", "outside_both")]
    assert sum(r["gained"] for r in parts) == 4
    assert sum(r["lost"] for r in parts) == 2
    assert sum(r["baseline"]["trials"] for r in parts) == 10
    assert parts[1]["baseline"]["trials"] == result["newly_covered"]
    assert result["groups"]["baseline_in"]["candidate"] == rate(2, 4)
    assert result["groups"]["baseline_out"]["candidate"] == rate(4, 6)
    # Any change to archived logs must stop reuse.
    tampered = tmp_path / "tampered"
    shutil.copytree(first, tampered)
    next((tampered / "logs").glob("*.jsonl")).write_text("")
    assert run("pair", "--baseline", tampered, "--candidate", second, "--output", tmp_path / "bad") == 1


def test_pair_checks_episode_ids_and_all_logged_conditions(tmp_path):
    a = read_rollout_log(rollout(tmp_path / "A"))
    b = read_rollout_log(rollout(tmp_path / "B", improved=True))
    b.runs.reverse()
    assert differences(a, b) == []  # The episode id determines the pair, even if lines move.
    b.header["num_envs"] = 2
    b.header["robot_base"]["pos"][1] += 0.1
    b.runs[-1].factors["object_position"]["blue_cup"][0] += 1e-7
    b.runs[-2].factors["object_position"]["pink_cup"][2] += 0.01
    b.runs[-3].factors["lighting"]["rect_light"][1] += 1
    b.runs[-4].instruction = "another instruction"
    b.runs.pop(0)
    assert not pair(tmp_path, {42: (a, set())}, {42: (b, set()), 43: (b, set())})
    result = read(tmp_path / "pair.json")
    assert not result["matched"] and "groups" not in result
    for reason in (
        "num_envs",
        "robot_base",
        "blue_cup xyz",
        "pink_cup xyz",
        "lighting",
        "instruction",
        "Episode 4 missing",
        "Seed 43 missing",
    ):
        assert any(reason in text for text in result["issues"])


@pytest.mark.parametrize(
    "field,value",
    [
        ("eval_sha256", "0" * 64),
        ("episode_length_s", 21),
        ("task", "HCIS-CupStacking-SingleArm-v0"),
        ("seed", None),
        ("num_envs", 0),
        ("checkpoint", ""),
    ],
)
def test_public_eval_only(tmp_path, field, value):
    log = read_rollout_log(rollout(tmp_path))
    log.header[field] = value
    with pytest.raises(ValueError):
        check_public(log, 5)


def test_bad_input_and_aborts(tmp_path):
    source = dataset(tmp_path / "training")
    target = tmp_path / "verification"
    assert run("verify", "--dataset", source, "--output", target) == 0
    raw = rollout(tmp_path / "rollout", aborted=True)
    cmd = ("compare", "--verification", target, "--rollout-log", raw)
    assert run(*cmd, raw, "--output", tmp_path / "duplicate") == 1
    assert run(*cmd, "--expected-trials", "7", "--output", tmp_path / "short") == 1
    aborted = tmp_path / "aborted"
    assert run(*cmd, "--output", aborted, "--expected-trials", "6") == 0
    summary = read(aborted / "summary.json")
    assert summary["aborted"] == 1
    assert summary["groups"]["overall"] == rate(2, 5)
    assert run("pair", "--baseline", aborted, "--candidate", aborted, "--output", tmp_path / "invalid") == 1
    assert "aborted" in read(tmp_path / "invalid/pair.json")["issues"][0]
    # An updated dataset must never silently change the meaning of the previous store.
    (source / "meta/revision").write_text("changed")
    stale = tmp_path / "stale"
    assert run(*cmd, "--output", stale) == 1
    assert "changed after it entered the store" in (stale / "compare.log").read_text()
    assert not (stale / "summary.json").exists()
    info_path = source / "meta/info.json"
    info = read(info_path)
    del info["features"]["object_position.pink_cup"]
    info_path.write_text(json.dumps(info))
    invalid = tmp_path / "invalid-verification"
    assert run("verify", "--dataset", source, "--output", invalid) == 1
    assert read(invalid / "verify.json")["checks"][0]["errors"]
    assert read(invalid / "manifest.json")["status"] == "failed"
