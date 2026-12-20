"""Copy selected, unedited evaluation clips to the three fixed local viewer slots."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from scripts.cup_view.server import MAX_VIDEO


def choices(baseline, selected):
    """Show a paired gain if possible, then the first remaining failure with clearance."""
    if not baseline or baseline.keys() != selected.keys():
        raise ValueError("Use the same complete set of episodes for both policies")
    ids = sorted(baseline)
    won = [i for i in ids if selected[i]["official_status"] == "succeeded"]
    gains = [i for i in won if baseline[i]["official_status"] == "failed"]
    lifted = [i for i in ids if selected[i]["first_clearance_step"]]
    index = (gains or won or lifted or ids)[0]
    slots = {"baseline": baseline[index], "selected": selected[index]}
    failures = [i for i in ids if i not in won and i != index]
    if failures:
        failure = next((i for i in failures if i in lifted), failures[0])
        slots["failure"] = selected[failure]
    return slots


def load(output, facts, key):
    folder = output / "study" / key / "final_trace"
    spec = facts["trials"][key]
    result = spec["final"]
    run = output / "runs" / (key + "_final")
    weights = facts["models"][spec["model"]]["weights"]
    if (
        hashlib.sha256((run / "rollout.jsonl").read_bytes()).hexdigest()
        != result["official_sha256"]
        or (run / "checkpoint.sha256").read_text().splitlines()[1].split()[0] != weights
    ):
        raise ValueError("Run differs from the audited report")
    with (folder / "episodes.csv").open() as f:
        rows = list(csv.DictReader(f))
    by_index = {int(r["episode"]): r for r in rows}
    if len(rows) != 100 or set(by_index) != set(range(100)):
        raise ValueError("Incomplete final evaluation")
    for row in rows:
        if (
            row["strict_match"] != "True"
            or row["status_match"] != "True"
            or row["issues"]
            or row["experiment_id"] != run.name
            or row["official_status"] not in {"failed", "succeeded"}
            or int(row["seed"]) != result["seed"]
        ):
            raise ValueError("Missing evidence or inconsistent official outcome")
        row["path"] = run / "clips" / row["run_id"] / row["video"]
        if not row["path"].resolve().is_relative_to((run / "clips").resolve()):
            raise ValueError("Invalid clip path")
        row["model"] = spec["model"]
        row["horizon"] = spec["horizon"]
        row["weights"] = weights
    return by_index


def write_clips(slots, folder):
    folder.mkdir(exist_ok=True, parents=True)
    summary = {}
    for name, row in slots.items():
        path = row["path"]
        data = path.read_bytes()
        if not (12 <= len(data) <= MAX_VIDEO and data[4:8] == b"ftyp"):
            raise ValueError(f"Unsupported clip size or format for {name}")
        stage = row["failure_stage"]
        label = (
            f"{row['experiment_id'].upper()} · seed {row['seed']} · trial {row['episode']} "
            f"· {row['official_status']}"
            + (f" ({stage})" if stage else "")
            + f" · {row['model'].upper()} step 20000 · horizon {row['horizon']}"
            + f" · weights {row['weights'][:10]}"
        )
        target = folder / ("rec-" + name + ".mp4")
        caption = target.with_suffix(".txt")
        for dest, raw in ((target, data), (caption, (label + "\n").encode())):
            # Preserve any prior editorial choice, even if the study changes.
            if dest.exists():
                if dest.read_bytes() != raw:
                    raise ValueError(
                        f"Viewer slot already used by a different run at {dest}"
                    )
            else:
                with dest.open("xb") as out:
                    out.write(raw)
        summary[name] = {
            "caption": label,
            "source": path.name,
            "sha256": hashlib.sha256(data).hexdigest(),
        }
    return summary


def development_clip(output):
    """Show the first completed E1 development hit without changing any official log."""
    folder = output / "runs/e1_dev"
    with (folder / "audit.jsonl").open() as f:
        header = json.loads(next(f))
        result = next(
            r
            for r in map(json.loads, f)
            if r["type"] == "result" and r["status"] == "succeeded"
        )
    weights = json.loads((output / "train/e1/reload.json").read_text())["model_sha256"]
    if (
        header["seed"] != 4107
        or header["experiment_id"] != "e1_dev"
        or result["run_id"] != header["run_id"]
        or result["reason"] != "terminated"
        or not result["strict_success"]
        or result["first_strict_step"] != result["step"]
        or (folder / "checkpoint.sha256").read_text().splitlines()[1].split()[0]
        != weights
        or (folder / "command.sh").read_text().split()[-1] != "100"
    ):
        raise ValueError("Inconsistent E1 development hit")
    clip = folder / "clips" / header["run_id"] / result["video"]
    if not clip.resolve().is_relative_to((folder / "clips").resolve()):
        raise ValueError("Invalid clip path")
    row = {
        "experiment_id": "e1_dev",
        "episode": result["episode"],
        "seed": header["seed"],
        "official_status": f"geometry met at {result['sim_time_s']:.2f} s",
        "model": "e1",
        "horizon": 100,
        "failure_stage": "",
        "weights": weights,
        "path": clip,
    }
    return write_clips({"development": row}, output / "live")


def publish_local(output, facts):
    key = facts["selected"]
    if key != "e1" and not facts["pairs"]["final"]["e1-vs-" + key]["matched"]:
        raise ValueError("Unmatched initial conditions")
    left = load(output, facts, "e1")
    right = left if key == "e1" else load(output, facts, key)
    return write_clips(choices(left, right), output / "live")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--facts", type=Path, default=Path("report/facts.json"))
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    parser.add_argument("--development", action="store_true")
    args = parser.parse_args()
    manifest = (
        development_clip(args.outputs)
        if args.development
        else publish_local(args.outputs, json.loads(args.facts.read_text()))
    )
    print(json.dumps(manifest, indent=2))
