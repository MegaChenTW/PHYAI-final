"""Build a read-only local trial index from completed, paired ACT evaluations."""

import argparse
import csv
import hashlib
import json
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

from scripts.cup_eval.__main__ import archive, experiment
from scripts.cup_eval.pairing import differences
from scripts.cup_view.server import MAX_VIDEO, MAX_INDEX

ROOT = Path(__file__).resolve().parents[2]


def read(path):
    return json.loads(path.read_text())


def require(test, message):
    if not test:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_examples(run, trace, compare, seed, expected, weights, horizon, reference):
    archive(compare, "compare")
    cohort = experiment(compare)
    require(list(cohort) == [seed], "Unexpected evaluation seed")
    log, inside = cohort[seed]
    require(log.finished == expected and not log.aborted, "Incomplete evaluation")
    require(log.header["num_envs"] == 8, "Wrong parallelism")
    require(not differences(reference or log, log), "Unmatched reset conditions")
    require(digest(log.path) == digest(run / "rollout.jsonl"), "Log snapshot mismatch")
    require(
        (run / "checkpoint.sha256").read_text().splitlines()[1].split()[0] == weights
        and (run / "command.sh").read_text().split()[-1] == str(horizon),
        "Wrong policy or action horizon",
    )
    summary = read(trace / "summary.json")
    require(
        not summary["issues"] and not summary["evidence_errors"], "Trace check failed"
    )
    require(
        summary["official"]["succeeded"] == log.successes, "Audit disagrees with log"
    )
    with (trace / "episodes.csv").open() as f:
        rows = list(csv.DictReader(f))
    lookup = {int(r["episode"]): r for r in rows}
    require(len(rows) == len(lookup) == expected, "Missing trial in trace")
    samples = {}
    for trial in log.runs:
        i = trial.index
        row = lookup[i]
        require(
            row["status_match"] == row["strict_match"] == "True"
            and row["official_status"] == trial.status
            and row["experiment_id"] == run.name
            and int(row["seed"]) == seed
            and int(row["video_frames"]) > 0
            and not row["issues"],
            f"Mismatch at {run.name} trial {i}",
        )
        name = f"episode-{i:06d}-env-{int(row['env_id']):02d}.mp4"
        clip = run / "clips" / row["run_id"] / name
        require(
            name == row["video"]
            and re.fullmatch(r"[0-9]+T[0-9]+Z-[0-9]+", row["run_id"])
            and not clip.is_symlink()
            and clip.resolve().is_relative_to((run / "clips").resolve())
            and clip.is_file()
            and 12 <= clip.stat().st_size <= MAX_VIDEO,
            "Invalid clip reference",
        )
        samples[i] = (
            {
                "win": trial.succeeded,
                "stage": row["failure_stage"] or None,
                "seconds": float(row["duration_s"]),
                "inside": i in inside,
            },
            clip,
        )
    return log, samples


def mount(live, slot, clip):
    # The catalog names regular files in a single loopback directory. Never serve a path from a request.
    target = live / f"trial-{slot}.mp4"
    try:
        os.link(clip, target)
    except FileExistsError:
        require(
            not target.is_symlink() and target.samefile(clip),
            f"Conflicting clip for {slot}",
        )
    return digest(clip)


def build(split, ids, root=ROOT):
    expected, seed = {"dev": (32, 4107), "final": (100, 95173)}[split]
    spec = Path(os.environ.get("CUP_DESIGN", root / "report/design.json"))
    settings = read(spec if spec.is_file() else root / "report/study.json")
    selected = settings.get("selected")
    require(ids and len(set(ids)) == len(ids), "Specify distinct completed runs")
    if split == "final":
        require(
            selected
            and set(ids)
            == {key for key, t in settings["trials"].items() if t["heldout"]},
            "The complete held-out cohort and the sealed decision are required",
        )
    out = root / "outputs"
    live = out / "live"
    live.mkdir(exist_ok=True, parents=True)
    media, models, trials = {}, {}, []
    reference = None
    for key in ids:
        require(
            re.fullmatch(r"e[1-9]", key) and key in settings["trials"],
            "Unknown configuration",
        )
        spec = settings["trials"][key]
        train = out / "train" / spec["model"]
        weights = read(train / "reload.json")["model_sha256"]
        if selected:
            require(
                weights == settings["weights"][spec["model"]],
                "Selection no longer matches",
            )
        model = {"label": spec["short"], "horizon": spec["horizon"], "weights": weights}
        folder = out / "study" / key
        log, samples = load_examples(
            out / "runs" / f"{key}_{split}",
            folder / (split + "_trace"),
            folder / split,
            seed,
            expected,
            weights,
            spec["horizon"],
            reference,
        )
        models[key] = model
        if reference is None:
            reference = log
            trials = [
                {
                    "episode": r.index,
                    "blue": r.object_positions["blue_cup"][:2],
                    "pink": r.object_positions["pink_cup"][:2],
                    "light": r.lighting["rect_light"],
                    "outcomes": {},
                }
                for r in sorted(log.runs, key=lambda r: r.index)
            ]
        for i, (outcome, clip) in samples.items():
            slot = f"{split}-{key}-{i}"
            media[slot] = mount(live, slot, clip)
            trials[i]["outcomes"][key] = outcome
    public = dict(
        split=split,
        seed=seed,
        selected=selected if selected in models else None,
        models=models,
        trials=trials,
    )
    body = json.dumps(dict(data=public, media=media), allow_nan=False).encode()
    require(len(body) <= MAX_INDEX, "Trial catalog too large")
    with NamedTemporaryFile(dir=live, delete=False) as f:
        f.write(body)
        temp = Path(f.name)
    temp.replace(live / f"trials-{split}.json")
    print(f"Indexed {len(media)} clips across {len(trials)} matched {split} starts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["dev", "final"])
    parser.add_argument("ids", nargs="+")
    args = parser.parse_args()
    build(args.split, args.ids)
