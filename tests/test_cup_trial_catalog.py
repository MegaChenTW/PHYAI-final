"""Index small synthetic ACT archives without a simulator, checkpoints or live data."""

import csv
import hashlib
import json

import pytest

from scripts.cup_pipeline.trial_catalog import build


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


@pytest.fixture
def study(tmp_path, monkeypatch):
    monkeypatch.delenv("CUP_DESIGN", raising=False)
    keys = ("e1", "e2")
    settings = {
        "selected": "e2",
        "weights": {key: key * 32 for key in keys},
        "trials": {
            key: dict(model=key, short=key.upper(), horizon=100, heldout=True)
            for key in keys
        },
    }
    write_json(tmp_path / "report/study.json", settings)
    for key in keys:
        write_json(
            tmp_path / "outputs/train" / key / "reload.json",
            {"model_sha256": settings["weights"][key]},
        )
    return tmp_path


def evaluation(root, key, split, *, intensity=3500, count=None):
    seed, expected = (4107, 32) if split == "dev" else (95173, 100)
    run = root / "outputs/runs" / f"{key}_{split}"
    compare = root / "outputs/study" / key / split
    trace = compare.with_name(split + "_trace")
    run_id = "20260101T010000Z-1"
    clips = run / "clips" / run_id
    clips.mkdir(parents=True)
    (run / "checkpoint.sha256").write_text(f"config\n{key * 32} weights\n")
    (run / "command.sh").write_text("rollout --horizon 100")
    records = [
        dict(
            type="header",
            version=1,
            seed=seed,
            num_envs=8,
            task="cup",
            eval_sha256="a" * 64,
            episode_length_s=20,
            fixed_objects={},
            robot_base={"pos": [9, 6, 1], "rot": [1, 0, 0, 0]},
        )
    ]
    rows = []
    for i in range(expected if count is None else count):
        status = "succeeded" if i == 0 else "failed"
        records.append(
            dict(
                type="episode",
                episode=i,
                status=status,
                instruction="stack cups",
                factors={
                    "object_position": {
                        "blue_cup": [8.9, 6.4, 1],
                        "pink_cup": [9.1, 6.5, 1],
                    },
                    "lighting": {"rect_light": [intensity, 4400]},
                },
            )
        )
        name = f"episode-{i:06d}-env-{i % 8:02d}.mp4"
        (clips / name).write_bytes(b"0123ftypisom" + f"{run.name}-{i}".encode())
        rows.append(
            dict(
                episode=i,
                env_id=i % 8,
                run_id=run_id,
                experiment_id=run.name,
                seed=seed,
                status_match=True,
                strict_match=True,
                official_status=status,
                video=name,
                video_frames=12,
                issues="",
                failure_stage="",
                duration_s=1,
            )
        )
    log = "".join(json.dumps(row) + "\n" for row in records)
    (run / "rollout.jsonl").write_text(log)
    (compare / "logs").mkdir(parents=True)
    (compare / "logs/test.jsonl").write_text(log)
    comparison = dict(
        seed=seed, rollout="test", inside_runs=[0] if key == "e1" else [1]
    )
    write_json(compare / "compare.json", {"comparisons": [comparison]})
    hashes = {
        name: hashlib.sha256((compare / name).read_bytes()).hexdigest()
        for name in ("compare.json", "logs/test.jsonl")
    }
    write_json(
        compare / "manifest.json",
        dict(command="compare", status="complete", sha256=hashes),
    )
    write_json(
        trace / "summary.json",
        dict(issues=[], evidence_errors=[], official={"succeeded": 1}),
    )
    with (trace / "episodes.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def test_reindex_only_replaces_the_requested_split(study):
    live = study / "outputs/live"
    for key in ("e1", "e2"):
        for split in ("dev", "final"):
            evaluation(study, key, split)
    build("dev", ["e1"], study)
    dev = live / "trials-dev.json"
    final = live / "trials-final.json"
    assert dev.is_file() and not final.exists()
    original = dev.read_bytes()
    build("final", ["e1", "e2"], study)
    assert dev.read_bytes() == original
    heldout = final.read_bytes()
    with dev.open("rb") as old:
        build("dev", ["e1", "e2"], study)
        assert old.read() == original  # Existing readers retain a complete snapshot.
    assert final.read_bytes() == heldout
    for path, split, seed, count in (
        (dev, "dev", 4107, 32),
        (final, "final", 95173, 100),
    ):
        catalog = json.loads(path.read_bytes())
        data = catalog["data"]
        assert (data["split"], data["seed"], len(data["trials"])) == (
            split,
            seed,
            count,
        )
        assert data["selected"] == "e2"
        outcomes = data["trials"][0]["outcomes"]
        assert outcomes["e1"]["inside"] is True and outcomes["e2"]["inside"] is False
        assert len(catalog["media"]) == count * 2
        for slot, digest in catalog["media"].items():
            assert slot.startswith(split + "-")
            assert (
                hashlib.sha256((live / f"trial-{slot}.mp4").read_bytes()).hexdigest()
                == digest
            )
    with pytest.raises(ValueError, match="complete held-out cohort"):
        build("final", ["e1"], study)
    assert final.read_bytes() == heldout


@pytest.mark.parametrize(
    "problem, message",
    [
        ("partial", "Incomplete evaluation"),
        ("lighting", "Unmatched reset conditions"),
        ("hash", "Archived file changed"),
        ("snapshot", "Log snapshot mismatch"),
    ],
)
def test_rejected_final_never_publishes_a_catalog(study, problem, message):
    evaluation(study, "e1", "final")
    evaluation(
        study,
        "e2",
        "final",
        intensity=3400 if problem == "lighting" else 3500,
        count=99 if problem == "partial" else 100,
    )
    if problem == "hash":
        (study / "outputs/study/e2/final/compare.json").write_text("{}")
    if problem == "snapshot":
        (study / "outputs/runs/e2_final/rollout.jsonl").write_text("{}")
    with pytest.raises(ValueError, match=message):
        build("final", ["e1", "e2"], study)
    assert not list((study / "outputs/live").glob("trials*.json"))
