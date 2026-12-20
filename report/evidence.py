"""Collect compact, audited results for the course report. No dataset or policy weights are exported."""

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from statistics import median

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.cup_eval.report import rate  # noqa: E402
from scripts.cup_eval.__main__ import archive  # noqa: E402
from report.closing import summarize as closing_summary  # noqa: E402
from report.paired import paired_range  # noqa: E402

STUDY = ROOT / "outputs/study"
TRAIN = ROOT / "outputs/train"
RUNS = ROOT / "outputs/runs"
SPEC = ROOT / "my_specs/object_pose.ttl"
LIGHT = ROOT / "my_specs/image_augmentation.ttl"
EVALUATOR = ROOT / "eval/cup_stacking_eval.py"
SOURCES = {}


def require(comparison, msg):
    if not comparison:
        raise ValueError(msg)


def sha(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def remember(file):
    key = str(file.relative_to(ROOT))
    digest = sha(file)
    if key in SOURCES and digest != SOURCES[key]:
        raise ValueError(f"Evidence changed while reading {key}")
    SOURCES[key] = digest
    return digest


def read(file):
    remember(file)
    return json.loads(file.read_text())


def table(file):
    remember(file)
    with file.open() as f:
        return list(csv.DictReader(f))


def elapsed(file):
    remember(file)
    times = []
    with file.open(errors="replace") as f:
        for line in f:
            try:
                t = datetime.fromisoformat(line.strip())
            except ValueError:
                continue
            if t.tzinfo:
                times.append(t)
    require(len(times) >= 2, f"No time bounds in {file}")
    return {
        "start": times[0].isoformat(),
        "end": times[-1].isoformat(),
        "seconds": int((times[-1] - times[0]).total_seconds()),
    }


def verify_dataset(root):
    digest = hashlib.sha256()
    data = ROOT / "datasets/local" / ("cup_" + root.name)
    for line in (root / "dataset.sha256").read_text().splitlines():
        checksum, name = line.split(maxsplit=1)
        require(len(checksum) == 64 and name, "Invalid dataset file hash")
        require(sha(data / name) == checksum, f"Changed data in {data / name}")
        digest.update(line.encode() + b"\n")
    require(
        digest.hexdigest() == remember(root / "dataset.sha256"), "Inconsistent manifest"
    )
    return digest.hexdigest()


def coverage(root, light_dir="lighting"):
    verify = root / "verify"
    archive(verify, "verify")
    require(sha(verify / SPEC.name) == remember(SPEC), "Frozen pose spec changed")
    require(
        sha(root / light_dir / LIGHT.name) == remember(LIGHT), "Lighting spec changed"
    )
    check = read(verify / "verify.json")["checks"][0]
    light = read(root / light_dir / "verify.json")["checks"][0]
    require(not check["errors"] and not light["errors"], "Verification error")
    regions = read(verify / "summary.json")["regions"]
    counts = {
        name: sum(r["covered"] for r in regions if r["object"] == name and r["in_area"])
        for name in ("blue_cup", "pink_cup")
    }
    require(sum(counts.values()) + len(check["violations"]) == 32, "Coverage mismatch")
    illumination = light["axes"][0]["coverage"][0]["counts"]
    require(
        sum(n < 2 for row in illumination for n in row) == len(light["violations"]),
        "Light mismatch",
    )
    return {
        "regions": regions,
        "covered": counts,
        "pose_met": check["passed"],
        "pose_violations": len(check["violations"]),
        "pose_warnings": len(check["warnings"]),
        "light_violations": len(light["violations"]),
        "light_warnings": len(light["warnings"]),
        "light_counts": illumination,
        "light_met": light["passed"],
    }


def quality(root):
    rows = table(root / "quality.csv")
    require(
        all(
            r["hit"] == "True" and r["final"] == "True" and int(r["frames"]) == 595
            for r in rows
        ),
        "Invalid demonstration",
    )
    return {
        "episodes": len(rows),
        "frames": sum(int(r["frames"]) for r in rows),
        "gripper_pairs": sum(int(r["grip_transitions"]) == 2 for r in rows),
        "max_joint_step": max(float(r["max_joint_step"]) for r in rows),
        "max_abs_dx_mm": 1000 * max(abs(float(r["dx"])) for r in rows),
        "max_abs_dy_mm": 1000 * max(abs(float(r["dy"])) for r in rows),
        "min_dz_mm": 1000 * min(float(r["dz"]) for r in rows),
        "max_dz_mm": 1000 * max(float(r["dz"]) for r in rows),
        "dataset_sha256": verify_dataset(root),
    }


def model(key, label):
    root, train = STUDY / key, TRAIN / key
    details = read(train / "run.json")
    ckpt = read(train / "reload.json")
    require(
        details["status"] == "verified" and ckpt["action_shape"] == [1, 8],
        "Unverified checkpoint",
    )
    directory = (train / "lerobot/checkpoints/last/pretrained_model").resolve()
    require(
        sha(directory / "model.safetensors") == ckpt["model_sha256"],
        "Weight hash mismatch",
    )
    cfg = read(directory / "config.json")
    params = read(directory / "train_config.json")
    opts = details["options"]
    if key in ("e1", "e2", "e3", "e5", "e7", "e8"):
        base = {
            "type": "act",
            "chunk_size": 100,
            "n_action_steps": 100,
            "n_obs_steps": 1,
            "vision_backbone": "resnet18",
            "latent_dim": 32,
            "dim_model": 512,
            "n_heads": 8,
            "n_encoder_layers": 4,
            "n_decoder_layers": 1,
            "n_vae_encoder_layers": 4,
            "dim_feedforward": 3200,
            "dropout": 0.1,
            "kl_weight": 10,
            "optimizer_lr": 1e-5,
            "optimizer_weight_decay": 1e-4,
            "optimizer_lr_backbone": 1e-5,
            "temporal_ensemble_coeff": None,
            "use_amp": False,
        }
        require(
            all(cfg[k] == v for k, v in base.items()),
            f"Model configuration changed in {key}",
        )
        require(
            params["optimizer"]["type"] == "adamw"
            and params["optimizer"]["grad_clip_norm"] == 10,
            "Unexpected optimizer",
        )
        require(
            params["dataset"]["use_imagenet_stats"]
            and not params["dataset"]["image_transforms"]["enable"],
            "Input normalization or augmentation changed",
        )
        require(
            (opts["seed"], opts["batch_size"], opts["steps"], opts["save_freq"])
            == (1000, 16, 20000, 5000),
            "Training protocol changed",
        )
    rows = table(train / "metrics.csv")
    curve = [[int(r["steps"]), float(r["loss"])] for r in rows]
    require(
        all(math.isfinite(y) for _, y in curve) and curve[-1][0] == opts["steps"],
        "Loss trace mismatch",
    )
    require(
        [p[0] for p in curve]
        == list(range(opts["log_freq"], opts["steps"] + 1, opts["log_freq"])),
        "Incomplete loss trace",
    )
    qc = quality(root)
    require(
        qc["episodes"] == details["dataset"]["total_episodes"],
        "Dataset identity mismatch",
    )
    return dict(
        label=label,
        **coverage(root),
        **qc,
        curve=curve,
        tail_mean=float(np.mean([y for x, y in curve if x > opts["steps"] - 500])),
        git=details["git_commit"],
        weights=ckpt["model_sha256"],
        interval=elapsed(TRAIN / (key + ".log")),
        optimizer=params["optimizer"],
        policy=cfg,
        seed=opts["seed"],
        steps=opts["steps"],
        batch=opts["batch_size"],
        save_frequency=opts["save_freq"],
    )


def hit_positions(run, clips):
    """Summarize the pre-reset hand on official hits. A gap cannot certify release."""
    audit = run / "audit.jsonl"
    remember(audit)
    hit_ids = {int(r["episode"]) for r in clips if r["official_status"] == "succeeded"}
    hits = {}
    with audit.open() as f:
        for line in f:
            if not line.startswith('{"type":"result"'):
                continue
            row = json.loads(line)
            if row["status"] != "succeeded":
                continue
            index = row["episode"]
            require(
                index not in hits
                and row["strict_success"]
                and row["reason"] == "terminated"
                and row["step"] == row["first_strict_step"],
                "Inconsistent first-hit measurement",
            )
            fingers = row.get("finger_pos")
            gap = sum(fingers) * 1000 if fingers and len(fingers) == 2 else None
            hits[index] = {
                "seconds": row["sim_time_s"],
                "gap_mm": gap,
                "offset_mm": [v * 1000 for v in row["delta_xyz"]],
            }
    require(set(hits) == hit_ids, "Terminal hand sample missing from a success")
    return {
        "episodes": hits,
        "at_most_60_mm": sum(
            v["gap_mm"] is not None and v["gap_mm"] <= 60 for v in hits.values()
        ),
        "at_least_75_mm": sum(
            v["gap_mm"] is not None and v["gap_mm"] >= 75 for v in hits.values()
        ),
        "missing": sum(v["gap_mm"] is None for v in hits.values()),
    }


def light_regions(comparison, counts):
    """Join empty training or test cells to the same axes, in temperature-major order."""
    (light,) = comparison["axes"][0]["lights"]
    cells = {(r["i"], r["j"]): r for r in light["cells"].values()}
    grid = []
    for j, row in enumerate(counts):
        for i, demos in enumerate(row):
            r = cells.pop((i, j), {"runs": 0, "successes": 0, "episodes": demos})
            require(
                demos == r["episodes"],
                "Different V-AUG counts between verification and rollout",
            )
            grid.append(
                dict(
                    i=i,
                    j=j,
                    episodes=demos,
                    covered=demos >= 2,
                    **rate(r["successes"], r["runs"]),
                )
            )
    require(
        len(grid) == 9
        and not cells
        and sum(r["trials"] for r in grid) == comparison["runs"]
        and sum(r["successes"] for r in grid) == comparison["successes"]
        and sum(r["trials"] for r in grid if r["covered"])
        == comparison["runs_in_distribution"]
        and sum(r["successes"] for r in grid if r["covered"])
        == comparison["successes_in_distribution"],
        "Unexpected V-AUG grid or rollout totals",
    )
    return grid


def failure_observations(clips, stages):
    """Summarize measured motions even when no failure stage can be assigned."""
    groups = defaultdict(list)
    by_stage = Counter()
    for r in clips:
        if r["official_status"] == "failed":
            by_stage[r["failure_stage"]] += 1
            groups[r["failure_stage"], r["finding"]].append(r)
        elif r["official_status"] != "succeeded":
            raise ValueError("An aborted episode cannot enter the failure analysis")
    if by_stage != Counter(stages):
        raise ValueError("Failure categories differ from the trace summary")
    observations = []
    for (stage, text), group in sorted(groups.items()):
        gaps = [float(r["min_finger_gap_m"]) for r in group if r["min_finger_gap_m"]]
        shifts = [
            1000 * float(r["max_blue_xy_shift_m"])
            for r in group
            if r["max_blue_xy_shift_m"]
        ]
        if not all(math.isfinite(x) for x in gaps + shifts):
            raise ValueError("Non-finite hand or cup measurement")
        observations.append(
            {
                "stage": stage,
                "finding": text,
                "trials": len(group),
                "gap_observed": len(gaps),
                "gap_at_most_10mm": sum(g <= 0.01 for g in gaps),
                "shift_observed": len(shifts),
                "median_max_shift_mm": median(shifts) if shifts else None,
                "sustained_clearance": sum(
                    bool(r["first_clearance_step"]) for r in group
                ),
            }
        )
    return observations


def outcome(root, analysis, light, trace, run, expected, seed):
    archive(analysis, "compare")
    s = read(analysis / "summary.json")
    c = read(analysis / "compare.json")["comparisons"][0]
    v = read(light / "compare.json")["comparisons"][0]
    t = read(trace / "summary.json")
    clips = table(trace / "episodes.csv")
    official = run / "rollout.jsonl"
    require(
        sha(official)
        == sha(analysis / "logs" / (c["rollout"] + ".jsonl"))
        == sha(light / "rollout.jsonl"),
        "Rollout snapshots differ",
    )
    remember(official)
    with official.open() as f:
        header = json.loads(next(f))
    require(
        remember(EVALUATOR) == header["eval_sha256"]
        and header["episode_length_s"] == 20,
        "Wrong evaluator",
    )
    require(
        header["seed"] == seed == c["seed"] == v["seed"]
        and c["runs"] == expected == v["runs"],
        "Wrong evaluation cohort",
    )
    require(
        c["successes"]
        == v["successes"]
        == t["official"]["succeeded"]
        == s["groups"]["overall"]["successes"],
        "Conflicting outcomes",
    )
    require(
        len(clips) == expected
        and not s["aborted"]
        and not t["issues"]
        and not t["evidence_errors"],
        "Missing trial evidence",
    )
    require(
        all(
            t["comparison"][k]["true"] == expected
            for k in ["status_match", "strict_match"]
        ),
        "Audit disagreement",
    )
    require(
        sha(analysis / "object_pose.ttl") == sha(root / "verify/object_pose.ttl"),
        "Wrong pose spec",
    )
    n, k = v["runs_in_distribution"], v["successes_in_distribution"]
    remember(trace / "trajectory.csv")
    light_check = read(root / "lighting/verify.json")["checks"][0]
    result = dict(
        groups=s["groups"],
        regions=s["regions"],
        seed=seed,
        envs=header["num_envs"],
        light_in=rate(k, n),
        light_out=rate(c["successes"] - k, expected - n),
        light_regions=light_regions(v, light_check["axes"][0]["coverage"][0]["counts"]),
        stages=t["failure_stages"],
        failure_observations=failure_observations(clips, t["failure_stages"]),
        hand_at_hit=hit_positions(run, clips),
        first_closing=closing_summary(clips, trace / "trajectory.csv"),
        evidence_frames=t["evidence_frames"],
        with_clearance=sum(bool(r["first_clearance_step"]) for r in clips),
        with_8cm_rise=sum(float(r["peak_rise_m"] or 0) >= 0.08 for r in clips),
        hand_traces=sum(
            int(r["ee_samples"]) > 0 and int(r["finger_samples"]) > 0 for r in clips
        ),
        official_sha256=sha(official),
    )
    return result


def trial(key, details, models):
    output = {
        "short": details["short"],
        "horizon": details["horizon"],
        "model": details["model"],
    }
    for split, expected, seed in [("dev", 32, 4107), ("final", 100, 95173)]:
        if split == "final" and not details.get("heldout", False):
            continue
        folder, training = STUDY / key, STUDY / details["model"]
        run = RUNS / f"{key}_{split}"
        data = outcome(
            training,
            folder / split,
            folder / (split + "_lighting"),
            folder / (split + "_trace"),
            run,
            expected,
            seed,
        )
        require(data["envs"] == 8, "Mismatched parallelism")
        diagnostic = read(folder / (split + "_proximity") / "summary.json")
        for g in ("in", "out"):
            require(
                diagnostic["groups"]["official_" + g] == data["groups"][g],
                "Incorrect diagnostic denominator",
            )
        data["proximity"] = diagnostic
        checksums = (run / "checkpoint.sha256").read_text().splitlines()
        remember(run / "checkpoint.sha256")
        require(
            checksums[1].split()[0] == models[details["model"]]["weights"],
            "Wrong checkpoint",
        )
        remember(run / "command.sh")
        require(
            (run / "command.sh").read_text().split()[-1] == str(details["horizon"]),
            "Mismatched ACT horizon",
        )
        data["interval"] = elapsed(run / "console.log")
        output[split] = data
    return output


def acquisition(settings):
    from report.acquisition import audit_acquisition
    from report.timing import timing

    runs = {}
    for group, run in settings["collections"].items():
        data = read(RUNS / run / "collection.json")
        data["interval"] = elapsed(RUNS / run / "console.log")
        remember(RUNS / run / "command.sh")
        remember(RUNS / run / "sources.sha256")
        runs[group] = data
    audits = audit_acquisition(ROOT, runs, read, table, remember)
    timings = timing(ROOT, table, read, remember, seeds=(2210, 2211, 2212, 2213, 2214))
    groups = timings["groups"]
    delayed_hits = groups["grid_late"]["terminal"]["successes"]
    original_hits = groups["grid_0"]["terminal"]["successes"]
    delay = 15 if delayed_hits >= original_hits else 0
    expected = [160, 80 + delay, 20, 100, 120, 40, 80 - delay]
    console = (RUNS / runs["balanced"]["id"] / "console.log").read_text()
    require(
        f"[balanced] phase durations {expected}" in console,
        "The balanced collection did not follow the timing decision",
    )
    audits["delay_steps"] = delay
    if "standard" in runs or "delayed" in runs:
        from report.recovery import audit_recovery

        audits["matched"] = audit_recovery(ROOT, runs, remember)
    return runs, audits, timings


def export(design):
    from report.repetition import audit as audit_repeats

    settings = read(design)
    runs, audits, timings = acquisition(settings)
    models = {key: model(key, label) for key, label in settings["models"].items()}
    experiments = {key: trial(key, t, models) for key, t in settings["trials"].items()}
    require(
        settings["weights"] == {k: m["weights"] for k, m in models.items()},
        "Model weights differ from the development decision",
    )
    require(
        settings["development_successes"]
        == {
            k: r["dev"]["groups"]["overall"]["successes"]
            for k, r in experiments.items()
        }
        and settings["development_logs"]
        == {k: r["dev"]["official_sha256"] for k, r in experiments.items()},
        "Development scores differ from the decision record",
    )
    pairs = {}
    for split in ("dev", "final"):
        pairs[split] = {}
        for left, right in settings["pairs"][split]:
            key = left + "-vs-" + right
            folder = STUDY / "pairs" / split / key
            archive(folder, "pair")
            value = read(folder / "pair.json")
            require(value["matched"], "Cannot pool unmatched pairs")
            for group in value["groups"].values():
                group["bootstrap_change_95"] = paired_range(group)
            for side, source in (("baseline", left), ("candidate", right)):
                require(
                    value["groups"]["overall"][side]
                    == experiments[source][split]["groups"]["overall"],
                    "Paired counts disagree",
                )
            pairs[split][key] = value
    return dict(
        collections=runs,
        models=models,
        trials=experiments,
        pairs=pairs,
        expert_timing=timings,
        acquisition_audit=audits,
        development_repeats=audit_repeats(RUNS, settings["trials"], remember),
        selected=settings["selected"],
        evidence_sha256=dict(sorted(SOURCES.items())),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("design", type=Path)
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    data = export(a.design.resolve())
    a.output.parent.mkdir(exist_ok=True, parents=True)
    a.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(
        "Exported",
        len(data["models"]),
        "training runs and",
        len(data["trials"]),
        "evaluations",
    )
