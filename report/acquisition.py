"""Check training data identity and lighting before evaluating or publishing scores."""

import random
from collections import Counter

import numpy as np


def verify_lights(seed, attempts, recorded, *, wide=False):
    """Replay the private collection RNG, including the attempts that were rejected."""
    intensity, kelvin = (
        ((2500, 8000), (3000, 6500)) if wide else ((4500, 5500), (5300, 5900))
    )
    rng = random.Random(f"{seed}:rect_light")
    targets = []
    for k, a in enumerate(attempts, start=1):
        if int(a["attempt"]) != k:
            raise ValueError("Out-of-order light draws")
        level = rng.uniform(*intensity)
        # The course randomizer consumes RGB offsets even with zero color variation.
        for _ in range(3):
            rng.uniform(0, 0)
        temperature = rng.uniform(*kelvin)
        if a["outcome"] == "accepted":
            if int(a["episode"]) != len(targets):
                raise ValueError("Unexpected light-to-episode assignment")
            targets.append((level, temperature))
    if not targets or recorded.shape != (595 * len(targets), 2):
        raise ValueError("Number of lighting records does not match accepted attempts")
    expected = np.repeat(np.asarray(targets, dtype=np.float32), 595, axis=0)
    if not np.array_equal(expected, recorded):
        raise ValueError("The training light trace differs from its seed and settings")
    return {
        "records_verified": len(recorded),
        "intensity": list(intensity),
        "kelvin": list(kelvin),
        "min": recorded.min(axis=0).tolist(),
        "max": recorded.max(axis=0).tolist(),
    }


def audit_acquisition(root, collections, read, table, remember):
    """Hash the four sources, check disjointness and reconstruct the two shared prefixes."""
    from scripts.cup_merge.dataset import read_dataset
    from scripts.cup_pipeline.collection_evidence import attempt_poses

    datasets = root / "datasets/local"
    runs = root / "outputs/runs"
    settings = {
        "e1": ("e1", 1101, 50),
        "random": ("random", 1102, 50),
        "target": ("target", 1103, 50),
        "balanced": ("e5", 1105, 100),
    }
    sources, trajectories, lights = {}, set(), {}
    distal = {}
    for name, collection in collections.items():
        dataset, seed, n = settings[name]
        run = runs / collection["id"]
        raw = read_dataset(datasets / ("cup_" + dataset))
        if (
            len(raw.fingerprints) != n
            or collection["seed"] != seed
            or collection["envs"] != 4
        ):
            raise ValueError("Unexpected collection budget or seed")
        if trajectories.intersection(raw.fingerprints):
            raise ValueError(
                "Common trajectory between supposedly distinct collections"
            )
        trajectories.update(raw.fingerprints)
        attempts = table(run / "attempts.csv")
        if len(attempts) != collection["attempts"] or (
            Counter(r["outcome"] for r in attempts) != collection["outcomes"]
        ):
            raise ValueError("Collection outcome counts changed")
        lights[name] = verify_lights(
            seed, attempts, raw.values["lighting.rect_light"], wide=name == "balanced"
        )
        if name != "e1":
            audit = run / "audit.jsonl"
            remember(audit)
            head, reset, _, results = attempt_poses(audit)
            if head["seed"] != seed or len(reset) != len(attempts):
                raise ValueError("Wrong collection trace")
            ids = [
                i
                for i, r in reset.items()
                if r["blue_xyz"][0] < 8.90 and r["blue_xyz"][1] >= 6.53
            ]
            for label, group in [
                (name, ids),
                (name + "_first60", [i for i in ids if i < 60]),
            ]:
                distal[label] = {
                    "attempts": len(group),
                    "terminal": sum(results[i]["strict_success"] for i in group),
                    "accepted": sum(
                        attempts[i]["outcome"] == "accepted" for i in group
                    ),
                }
            replay = collection["sampling"]
            profile = "targeted" if name == "target" else name
            if (
                replay["profile"] != profile
                or replay["replayed"] != len(attempts)
                or replay["max_axis_error_m"] > 2e-5
            ):
                raise ValueError("Unverified proposals")
        remember(run / "starts.csv")
        sources[name] = raw
    for key, addition in (("e2", "random"), ("e3", "target")):
        if addition not in sources:
            continue
        data = read_dataset(datasets / ("cup_" + key))
        manifest = read(data.root / "merge_manifest.json")
        prefix = sources["e1"]
        extra = sources[addition]
        if not (
            prefix.fingerprints + extra.fingerprints
            == manifest["trajectory_sha256"]
            == data.fingerprints
            and prefix.hashes == manifest["e1"]["sha256"]
            and extra.hashes == manifest["addition"]["sha256"]
            and data.hashes == manifest["output_sha256"]
            and np.array_equal(
                data.values["lighting.rect_light"],
                np.concatenate(
                    [d.values["lighting.rect_light"] for d in (prefix, extra)]
                ),
            )
        ):
            raise ValueError(f"Source, ordering or annotation mismatch in {key}")
    return {"distinct": len(trajectories), "lights": lights, "distal": distal}
