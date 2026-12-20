"""Diagnose CupCapture attempts offline. Run with python -m scripts.cup_trace --help."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

if not __package__:  # Also allow `python scripts/cup_trace` from any working directory.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "scripts.cup_trace"

from .diagnosis import RULES, Diagnosis, Trajectory


@dataclass
class Attempt:
    env_id: int | None
    samples: list[dict] = field(default_factory=list)
    result: dict | None = None


def _index(row, name):
    value = row.get(name)
    if type(value) is not int or value < 0:
        raise ValueError(f"invalid {name} {value!r}")
    return value


def read_audit(path: Path, run_id: str | None):
    """Join interleaved slots by counted episode. Never combine an appended run with a different log."""
    header = None
    attempts = {}
    with path.open(encoding="utf-8") as src:
        for number, line in enumerate(src, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict) or not isinstance(row.get("run_id"), str):
                    raise ValueError("expected a JSON object with run_id")
                if run_id is not None and row["run_id"] != run_id:
                    continue
                if row.get("type") == "header":
                    if header is not None:
                        raise ValueError("multiple run headers, select one with --run-id")
                    if row.get("version") != 1 or row.get("mode") not in {"generate", "rollout"}:
                        raise ValueError("expected a version 1 CupCapture header")
                    dt = row.get("step_dt")
                    if type(dt) not in (int, float) or not math.isfinite(dt) or dt <= 0:
                        raise ValueError("invalid step_dt")
                    if _index(row, "num_envs") == 0:
                        raise ValueError("empty batch")
                    header = row
                    continue
                if header is None or row["run_id"] != header["run_id"]:
                    raise ValueError("expected a matching run header first")
                episode, env, step = (_index(row, name) for name in ("episode", "env_id", "step"))
                if env >= header["num_envs"]:
                    raise ValueError(f"env_id {env} outside the declared batch")
                if not math.isclose(float(row["sim_time_s"]), step * header["step_dt"], abs_tol=1e-6):
                    raise ValueError(f"step and simulation time disagree in episode {episode}")
                if episode not in attempts:
                    attempts[episode] = Attempt(env)
                attempt = attempts[episode]
                if env != attempt.env_id or attempt.result is not None:
                    raise ValueError(f"episode {episode} changed slots or continued after its result")
                if row["type"] == "result":
                    if row.get("status") not in ("failed", "succeeded", "aborted"):
                        raise ValueError(f"invalid result status in episode {episode}")
                    attempt.result = row
                elif row["type"] in ("reset", "step"):
                    if row["type"] == "reset" and attempt.samples:
                        raise ValueError(f"duplicate reset in episode {episode}")
                    attempt.samples.append(row)
                else:
                    raise ValueError(f"unexpected event {row['type']!r}")
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{path}, line {number} — {exc}") from exc
    if header is None or not attempts:
        raise ValueError(f"{path} has no audit events for the requested run")
    return header, attempts


def _official(path, header):
    if not path:
        return None
    if header["mode"] != "rollout":
        raise ValueError("An official rollout log can only be paired with a rollout audit")
    # Use the same version, duplicate episode and status validation as scripts/store.py.
    from data_verification.rollout_log import read_rollout_log

    log = read_rollout_log(path)
    for key in ("task", "seed", "checkpoint", "num_envs"):
        if header.get(key) != log.header.get(key):
            raise ValueError(f"Official log and audit disagree on {key}")
    return {run.index: run for run in log.runs}


def _counts(statuses):
    counts = Counter(statuses)
    return {name: counts[name] for name in ("succeeded", "failed", "aborted")}


def _compare(trace, attempt, official, episode, mode):
    result = attempt.result or {}
    run = official.get(episode) if official is not None else None
    status = result.get("status")
    strict = result.get("strict_success")
    problems = []
    quality = trace.quality(attempt.result)
    if quality:
        problems.append(quality if attempt.env_id is not None else "missing audit episode")
    if official is not None:
        if run is None:
            problems.append("missing official episode")
        elif attempt.env_id is not None:
            if status != run.status:
                problems.append("status mismatch")
            if trace.rows and trace.rows[0]["type"] == "reset":
                for name in ("blue", "pink"):
                    recorded = run.object_positions.get(name + "_cup")
                    xyz = getattr(trace, name)[0]
                    if not recorded or not np.allclose(recorded, xyz, atol=1e-5, rtol=0):
                        problems.append(f"{name} reset mismatch")
    if mode == "generate" and status != "aborted":
        # The collector's permissive XY verdict is a separate column, never a graded success.
        outcome = {True: "succeeded", False: "failed"}.get(strict)
        source = "final_geometry"
    else:
        source = "official" if run else "audit"
        outcome = run.status if run else status
        if outcome in ("succeeded", "failed"):
            if strict is not None and strict != (outcome == "succeeded"):
                problems.append("terminal strict mismatch")
            if trace.first_strict is not None and (outcome == "failed" or trace.first_strict != result.get("step")):
                problems.append("unexpected earlier strict hit")
    diagnosis = Diagnosis("", "", trace.first_strict if outcome == "succeeded" else None)
    if outcome == "failed":
        diagnosis = Diagnosis("unknown", "Inconsistent or incomplete evidence.") if problems else trace.diagnose()
    return {
        "official_status": run.status if run else None,
        "audit_status": status,
        "status_match": status == run.status if run and status else None,
        "strict_final": strict,
        "strict_match": strict == run.succeeded if run and run.finished and strict is not None else None,
        "outcome": outcome,
        "outcome_source": source,
        "issues": " | ".join(problems),
        "failure_stage": diagnosis.stage,
        "finding": diagnosis.reason,
        "evidence_step": diagnosis.step,
    }


def _write_rows(path, rows):
    with path.open("x", newline="", encoding="utf-8") as out:
        writer = None
        for row in rows:
            if writer is None:
                writer = csv.DictWriter(out, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(
                {k: None if isinstance(v, float) and not math.isfinite(v) else v for k, v in row.items()}
            )


def analyze(args):
    header, attempts = read_audit(args.audit, args.run_id)
    official = _official(args.rollout_log, header)
    episodes = sorted(set(attempts) | set(official or {}))
    if args.frame_episodes and not set(args.frame_episodes).issubset(episodes):
        raise ValueError("--frame-episodes contains an absent episode")
    out = args.out_dir
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"Select an empty output directory to preserve previous results in {out}")
    out.mkdir(parents=True, exist_ok=True)
    reports, frames, errors = [], [], []

    def trajectories():
        for episode in episodes:
            attempt = attempts.get(episode, Attempt(None))
            trace = Trajectory(attempt.samples, header["step_dt"])
            result = attempt.result or {}
            report = {
                "run_id": header["run_id"],
                "experiment_id": header.get("experiment_id"),
                "mode": header["mode"],
                "controller": header.get("controller"),
                "seed": header.get("seed"),
                "checkpoint": header.get("checkpoint"),
                "episode": episode,
                "env_id": attempt.env_id,
                "attempt": episode + 1,
                **_compare(trace, attempt, official, episode, header["mode"]),
                "end_reason": result.get("reason"),
                "end_step": result.get("step"),
                "duration_s": result.get("sim_time_s"),
                **trace.metrics(),
                "video": result.get("video"),
                "video_frames": result.get("frames"),
            }
            for name in ("blue", "pink"):
                reset = trace.rows and trace.rows[0]["type"] == "reset"
                for k, axis in enumerate("xyz"):
                    report[f"reset_{name}_{axis}_m"] = getattr(trace, name)[0, k] if reset else None
            for k, axis in enumerate("xyz"):
                report[f"final_d{axis}_m"] = (result.get("delta_xyz") or [None] * 3)[k]
            reports.append(report)
            if args.frames and (args.frame_episodes is None or episode in args.frame_episodes):
                from .evidence import extract

                try:
                    if report["issues"]:
                        raise ValueError("Cannot label frames from inconsistent or incomplete evidence")
                    frames.extend(extract(args, header, report, trace))
                except (ValueError, OSError) as exc:
                    errors.append(f"Episode {episode} — {exc}")
            yield from trace.as_rows()

    _write_rows(out / "trajectory.csv", trajectories())
    _write_rows(out / "episodes.csv", reports)
    if args.frames:
        _write_rows(out / "evidence.csv", frames)
    summary = {
        "version": 1,
        "audit": str(args.audit),
        "header": header,
        "criteria": asdict(RULES),
        "rollout_log": str(args.rollout_log) if args.rollout_log else None,
        "official": _counts(run.status for run in official.values()) if official is not None else None,
        "audit_status": _counts(r["audit_status"] for r in reports),
        "comparison": {
            field: {str(match).lower(): sum(r[field] is match for r in reports) for match in (True, False)}
            for field in ("status_match", "strict_match")
        }
        if official is not None
        else None,
        "terminal_strict": {
            "true": sum(r["strict_final"] is True for r in reports),
            "false": sum(r["strict_final"] is False for r in reports),
            "missing": sum(r["strict_final"] is None for r in reports),
        },
        "failure_stages": dict(Counter(r["failure_stage"] for r in reports if r["failure_stage"])),
        "issues": {str(r["episode"]): r["issues"] for r in reports if r["issues"]},
        "evidence_frames": len({r["image"] for r in frames}),
        "evidence_errors": errors,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m scripts.cup_trace",
        description="Diagnose CupCapture attempts offline and check outcomes against the official rollout log.",
    )
    parser.add_argument(
        "--audit", required=True, type=Path, help="CUP_AUDIT JSONL with reset, step and result rows"
    )
    parser.add_argument("--run-id", help="Select a run from an appended audit file")
    parser.add_argument(
        "--rollout-log", type=Path, help="Official rollout JSONL to compare by header, episode and reset poses"
    )
    parser.add_argument(
        "--out-dir", type=Path, required=True, help="New or empty directory for CSV, JSON and optional PNG files"
    )
    parser.add_argument(
        "--frames", action="store_true", help="Extract annotated evidence frames from the paired MP4s"
    )
    parser.add_argument(
        "--clips-dir", type=Path, help="Override recording_dir with a folder containing metadata.jsonl and MP4s"
    )
    parser.add_argument(
        "--frame-episodes", nargs="+", type=int, help="Limit frame extraction to these zero-based episodes"
    )
    args = parser.parse_args(argv)
    if (args.clips_dir or args.frame_episodes) and not args.frames:
        parser.error("--clips-dir and --frame-episodes require --frames")
    try:
        summary = analyze(args)
    except (ValueError, OSError, ImportError) as exc:
        parser.error(str(exc))
    if summary["official"] is not None:
        scores = summary["official"]
        finished = scores["succeeded"] + scores["failed"]
        score = f"{scores['succeeded']}/{finished}" if finished else "N/A"
        print(f"Official successes {score}, aborted {scores['aborted']}")
        for field, label in (
            ("status_match", "Matching audit statuses"),
            ("strict_match", "Matching strict verdicts"),
        ):
            checks = summary["comparison"][field]
            paired = sum(checks.values())
            count = f"{checks['true']}/{paired}" if paired else "N/A"
            print(f"{label} {count}")
    else:
        print("No official log supplied. Outcomes are diagnostic.")
    stages = ", ".join(f"{stage} {n}" for stage, n in summary["failure_stages"].items())
    print(f"Failure stages {stages or 'N/A'}")
    print(f"Evidence frames {summary['evidence_frames']}, outputs in {args.out_dir}")
    for episode, issue in summary["issues"].items():
        print(f"Episode {episode} — {issue}", file=sys.stderr)
    for error in summary["evidence_errors"]:
        print(error, file=sys.stderr)
    return int(bool(summary["issues"] or summary["evidence_errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
