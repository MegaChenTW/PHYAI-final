"""Read aggregate counters for the loopback camera viewer. No process or user details."""

import csv
import json
import math
import re
import shutil
import subprocess
import threading
import time


def cards():
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,utilization.gpu,memory.used",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=2,
    )
    return [
        {"id": int(i), "utilization": int(util), "gib": round(int(mem) / 1024, 1)}
        for i, util, mem in csv.reader(result.stdout.splitlines())
        if int(i) in (0, 1)
    ]


def latest_training(root):
    files = [
        p
        for p in (root / "train").glob("*/metrics.csv")
        if re.fullmatch("[A-Za-z0-9_-]+", p.parent.name)
        and p.is_file()
        and not p.is_symlink()
        and not p.parent.is_symlink()
    ]
    if not files:
        return None
    path = max(files, key=lambda p: p.stat().st_mtime_ns)
    info = json.loads((path.parent / "run.json").read_text())
    status = info["status"]
    if status not in ("verified", "running", "failed"):
        return None
    step, loss = 0, None
    with path.open() as f:
        for row in csv.DictReader(f):
            if row.get("epochs"):
                step, loss = int(row["steps"]), float(row["loss"])
    if loss is not None and not math.isfinite(loss):
        loss = None
    return {
        "id": path.parent.name,
        "step": step,
        "steps": int(info["options"]["steps"]),
        "loss": loss,
        "status": status,
        "age_s": max(0, round(time.time() - path.stat().st_mtime)),
    }


class Dashboard:
    """Share one short cache across clients. Only read complete, new audit rows."""

    def __init__(self, root):
        self.root = root
        self.lock = threading.Lock()
        self.time = 0
        self.cached = {}
        self.audit = None

    def attempts(self, run, *, diagnostic=False):
        audit = self.root / "runs" / run / "audit.jsonl"
        if audit.is_symlink() or audit.parent.is_symlink() or not audit.is_file():
            return None
        with audit.open("rb") as f:
            st = audit.stat()
            key = (run, st.st_dev, st.st_ino, diagnostic)
            if self.audit != key or st.st_size < self.offset:
                self.audit = key
                self.offset = self.done = self.ok = self.extra = 0
            f.seek(self.offset)
            for line in f:
                if not line.endswith(b"\n"):
                    break
                if b'"type":"result"' in line:
                    value = json.loads(line)
                    if value["type"] == "result" and value["status"] != "aborted":
                        self.done += 1
                        self.ok += int(
                            value.get("strict_success") is True
                            if diagnostic
                            else value["status"] == "succeeded"
                        )
                        self.extra += int(value.get("reason") == "quota_complete")
                self.offset += len(line)
        return {
            "id": run,
            "completed": self.done,
            "successes": self.ok,
            "unused": self.extra,
        }

    def sample(self, label):
        kind, _, run = label.partition(" | ")
        if kind not in (
            "State machine",
            "State machine diagnostic",
            "ACT",
        ) or not re.fullmatch("[A-Za-z0-9_-]+", run):
            return {}
        with self.lock:
            now = time.monotonic()
            if now - self.time < 8 and self.cached.get("run") == run:
                return self.cached
            data = {
                "run": run,
                "free_gib": round(shutil.disk_usage(self.root).free / 2**30, 1),
            }
            for name, read in [
                ("gpus", cards),
                ("training", lambda: latest_training(self.root)),
                (
                    "simulation",
                    lambda: self.attempts(
                        run, diagnostic=kind == "State machine diagnostic"
                    ),
                ),
            ]:
                try:
                    data[name] = read()
                except (
                    ValueError,
                    KeyError,
                    OSError,
                    TypeError,
                    subprocess.SubprocessError,
                ):
                    # A busy writer or missing telemetry tool never interrupts the video.
                    continue
            self.cached = data
            self.time = now
            return data
