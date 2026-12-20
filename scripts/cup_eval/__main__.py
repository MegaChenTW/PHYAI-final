"""Archive Cup Stacking verification, compare rollout logs and audit paired experiments."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from data_verification.rollout_log import RolloutLog, read_rollout_log
from data_verification.store import dataset_fingerprint, file_sha256

from .pairing import Experiment, pair
from .report import display, save_json, write_report

ROOT = Path(__file__).resolve().parents[2]
SPEC = ROOT / "my_specs/object_pose.ttl"
EVAL = ROOT / "eval/cup_stacking_eval.py"


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def official(out: Path, manifest: dict, command: str, *options) -> dict:
    """Run the unmodified course CLI. Preserve text, figures, JSON, Turtle and exit codes."""
    argv = [sys.executable, "scripts/store.py", command, *map(str, options)]
    report = out / f"{command}.json"
    if command != "ingest":
        argv.extend(["--format", "text", "--json", str(report)])
    log = out / f"{command}.log"
    with log.open("w") as stream:
        proc = subprocess.run(argv, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
    manifest["commands"].append({"argv": argv, "exit_code": proc.returncode})
    result = read(report) if report.is_file() else {}
    # An unmet cell minimum is a useful diagnostic. Other failures stop this run.
    if command == "verify" and proc.returncode == 1 and result.get("checks"):
        (check,) = result["checks"]
        if check["violations"] and not check["errors"]:
            return result
    if proc.returncode or (command != "ingest" and not result.get("passed")):
        raise ValueError(f"Official {command} failed. See {log}")
    return result


def archive(root: Path, kind: str) -> dict:
    manifest = read(root / "manifest.json")
    if manifest["command"] != kind or manifest["status"] != "complete":
        raise ValueError(f"Expected a completed {kind} archive at {root}")
    for name, digest in manifest["sha256"].items():
        if file_sha256(root / name) != digest:
            raise ValueError(f"Archived file changed since {kind} — {root / name}")
    return manifest


def verify(args, manifest: dict) -> None:
    out = args.output
    dataset = args.dataset.resolve()
    manifest.update(dataset=str(dataset), dataset_fingerprint=dataset_fingerprint(dataset))
    spec = out / SPEC.name
    shutil.copyfile(SPEC, spec)
    official(
        out,
        manifest,
        "ingest",
        "--dataset",
        dataset,
        "--task",
        "HCIS-CupStacking-SingleArm-v0",
        "--stores",
        out,
        "--name",
        "store",
    )
    result = official(out, manifest, "verify", "--store", out / "store", "--spec", spec)
    if dataset_fingerprint(dataset) != manifest["dataset_fingerprint"]:
        raise ValueError("The dataset changed during verification. Verify the finished version in a new directory.")
    (check,) = result["checks"]
    write_report(out, check, [], [])
    print(
        f"Coverage {'met' if check['passed'] else 'UNMET'} | episodes={check['num_episodes']} "
        f"| violations={len(check['violations'])} | warnings={len(check['warnings'])}"
    )


def check_public(log: RolloutLog, expected: int | None) -> None:
    h = log.header
    if (
        h.get("task") != "Public-CupStacking-Eval-v0"
        or h.get("episode_length_s") != 20
        or h.get("eval_sha256") != file_sha256(EVAL)
        or Path(h.get("eval_file", "")).name != EVAL.name
    ):
        raise ValueError(f"{log.path} does not match {EVAL} and its graded 20-second timeout")
    if type(h.get("seed")) is not int or type(h.get("num_envs")) is not int or h["num_envs"] < 1:
        raise ValueError(f"Invalid seed or num_envs in {log.path}")
    if not isinstance(h.get("checkpoint"), str) or not h["checkpoint"]:
        raise ValueError(f"Missing checkpoint in {log.path}")
    if expected is not None and (
        expected < 1 or len(log.runs) != expected or {r.index for r in log.runs} != set(range(expected))
    ):
        raise ValueError(f"Expected {expected} consecutive episode records from zero in {log.path}")


def compare(args, manifest: dict) -> None:
    out, source = args.output, args.verification.resolve()
    verified = archive(source, "verify")
    manifest.update(
        verification=str(source),
        dataset=verified["dataset"],
        dataset_fingerprint=verified["dataset_fingerprint"],
        expected_trials=args.expected_trials,
        logs={},
    )
    # Reuse the exact verification. Never run a destructive tool in a previous directory.
    shutil.copytree(source / "store", out / "store")
    for name in (SPEC.name, "verify.json"):
        shutil.copyfile(source / name, out / name)
    (out / "logs").mkdir()
    logs = {}
    for i, original in enumerate(args.rollout_log):
        path = out / "logs" / f"rollout-{i:03}.jsonl"
        shutil.copyfile(original, path)
        try:
            log = read_rollout_log(path)
        except AttributeError as exc:
            raise ValueError(f"Malformed rollout record or factors in {original}") from exc
        check_public(log, args.expected_trials)
        seed = log.header["seed"]
        if seed in logs:
            raise ValueError(f"Repeated seed {seed} would double-count rollout trials")
        logs[seed] = log
        manifest["logs"][log.name] = {"source": str(original.resolve()), "seed": seed}
    settings = {(log.header["checkpoint"], log.header["num_envs"]) for log in logs.values()}
    if len(settings) != 1:
        raise ValueError("Use one checkpoint and one num_envs setting per comparison")
    ((checkpoint, num_envs),) = settings
    manifest.update(checkpoint=checkpoint, num_envs=num_envs, eval_sha256=file_sha256(EVAL))
    result = official(
        out,
        manifest,
        "compare",
        "--store",
        out / "store",
        "--spec",
        out / SPEC.name,
        "--rollout-log",
        *(log.path for log in logs.values()),
    )
    comparisons = result["comparisons"]
    if len(comparisons) != len(logs):
        raise ValueError("Official compare did not return exactly one result per log")
    notes = []
    if args.expected_trials is None:
        notes.append("Planned trial counts were not supplied. Check completeness against the rollout commands.")
    for c in comparisons:
        log = logs[c["seed"]]
        if (c["runs"], c["successes"], c["aborted"]) != (log.finished, log.successes, log.aborted):
            raise ValueError(f"Official counts disagree with {log.path}")
        for warning in c["warnings"]:
            if warning["verifier"] != "object_pose":
                notes.append(warning["message"])
    summary = write_report(out, read(out / "verify.json")["checks"][0], comparisons, notes)
    print(f"Excluded {summary['aborted']} aborted episodes.")
    for label in ("overall", "in", "out"):
        print(f"{label}  {display(summary['groups'][label])}")
    for note in notes:
        print(f"WARNING  {note}", file=sys.stderr)


def experiment(path: Path) -> Experiment:
    return {
        c["seed"]: (read_rollout_log(path / "logs" / f"{c['rollout']}.jsonl"), set(c["inside_runs"]))
        for c in read(path / "compare.json")["comparisons"]
    }


def audit(args, manifest: dict) -> bool:
    a, b = args.baseline.resolve(), args.candidate.resolve()
    left, right = archive(a, "compare"), archive(b, "compare")
    if left["sha256"][SPEC.name] != right["sha256"][SPEC.name]:
        raise ValueError("Experiments used different Object Poses specs")
    manifest.update(baseline=str(a), candidate=str(b))

    def label(path: Path):
        return f"{path.parent.name}/{path.name}" if a.name == b.name else path.name

    return pair(args.output, experiment(a), experiment(b), label(a), label(b))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m scripts.cup_eval", description=__doc__)
    commands = parser.add_subparsers(required=True, dest="command")
    v = commands.add_parser("verify", help="Ingest a local dataset and verify the fixed pose spec")
    v.add_argument("--dataset", type=Path, required=True, help="Local LeRobot v3 dataset root")
    c = commands.add_parser("compare", help="Compare recorded rollout logs to a verified training set")
    c.add_argument("--verification", type=Path, required=True, help="Output directory of verify")
    c.add_argument("--rollout-log", type=Path, nargs="+", required=True, help="One JSONL per distinct seed")
    c.add_argument("--expected-trials", type=int, help="Planned --eval_rounds per log, including aborted trials")
    p = commands.add_parser("pair", help="Check two comparison directories for identical test conditions")
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--candidate", type=Path, required=True)
    for sub in (v, c, p):
        sub.add_argument("--output", type=Path, required=True, help="New output directory (must not exist)")
    args = parser.parse_args(argv)
    args.output = out = args.output.resolve()
    try:
        for field in ("verification", "baseline", "candidate", "dataset"):
            if hasattr(args, field) and out.is_relative_to(getattr(args, field).resolve()):
                raise ValueError("Choose an output directory outside the input directory")
        out.mkdir(parents=True, exist_ok=False)
    except (ValueError, OSError) as exc:
        print(f"Cannot create output — {exc}", file=sys.stderr)
        return 1

    manifest = dict(command=args.command, cwd=str(ROOT), commands=[], status="failed")
    try:
        if args.command == "verify":
            verify(args, manifest)
        elif args.command == "compare":
            compare(args, manifest)
        elif not audit(args, manifest):
            raise ValueError(f"Initial conditions do not match. See {out / 'pair.json'}")
        manifest["sha256"] = {
            str(f.relative_to(out)): file_sha256(f) for f in sorted(out.rglob("*")) if f.is_file()
        }
        manifest["status"] = "complete"
        print(out / "report.md")
        return 0
    except (ValueError, OSError, KeyError, TypeError) as exc:
        manifest["error"] = str(exc)
        print(f"ERROR  {exc}", file=sys.stderr)
        return 1
    finally:
        save_json(out / "manifest.json", manifest)


if __name__ == "__main__":
    sys.exit(main())
