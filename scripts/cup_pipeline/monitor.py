"""Mirror LeRobot training CSV files into TensorBoard, or print current progress."""

from argparse import ArgumentParser
from pathlib import Path
import csv
import json
import os
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "outputs"


def rows(run):
    with (run / "metrics.csv").open() as f:
        for row in csv.DictReader(f):
            if row.get("epochs"):
                yield row


def report():
    subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,utilization.gpu,memory.used,power.draw,temperature.gpu",
            "--format=csv",
        ],
        check=False,
    )
    print(f"Free storage: {shutil.disk_usage(ROOT).free / 2**30:.1f} GiB")
    for meta in sorted((ROOT / "datasets/local").glob("cup_*/meta/info.json")):
        try:
            d = json.loads(meta.read_text())
        except json.JSONDecodeError:
            continue
        print(
            meta.parents[1].name,
            d["total_episodes"],
            "episodes",
            d["total_frames"],
            "frames",
        )
    for metrics in sorted((OUTPUT / "train").glob("*/metrics.csv")):
        last = next(reversed(list(rows(metrics.parent))), None)
        if last:
            print(metrics.parent.name, "step", last["steps"], "loss", last["loss"])
    for audit in sorted((OUTPUT / "runs").glob("*/audit.jsonl")):
        done, success = 0, 0
        last = None
        with audit.open() as f:
            for line in f:
                if line.startswith('{"type":"result"'):
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    done += 1
                    success += row["status"] == "succeeded"
                last = line
        print(
            audit.parent.name,
            f"{success}/{done} accepted or successful",
            (last or "")[:107],
        )


def events(follow):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from torch.utils.tensorboard import SummaryWriter

    writers = {}
    seen = {}
    try:
        while True:
            for metrics in sorted((OUTPUT / "train").glob("*/metrics.csv")):
                run = metrics.parent
                name = run.name
                for row in rows(run):
                    step = int(row["steps"])
                    if step <= seen.get(name, 0):
                        continue
                    if name not in writers:
                        path = OUTPUT / "tb" / name
                        writers[name] = SummaryWriter(
                            str(path), purge_step=step if path.exists() else None
                        )
                    for key in (
                        "loss",
                        "grad_norm",
                        "lr",
                        "update_s",
                        "dataloading_s",
                        "epochs",
                    ):
                        writers[name].add_scalar("train/" + key, float(row[key]), step)
                    seen[name] = step
                if name in writers:
                    writers[name].flush()
            if not follow:
                break
            time.sleep(10)
    finally:
        for writer in writers.values():
            writer.close()


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--events", action="store_true")
    parser.add_argument("--follow", action="store_true")
    args = parser.parse_args()
    if args.events:
        events(args.follow)
    else:
        report()
