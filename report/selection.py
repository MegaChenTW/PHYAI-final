"""Validate fixed cohorts and seal a choice based only on development outcomes."""

import argparse
import json
from pathlib import Path

if __package__:
    from . import evidence as ev
else:
    import evidence as ev
from scripts.cup_eval.__main__ import archive, main as compare

HERE = Path(__file__).resolve().parent


def rank(configs, scores):
    if scores.keys() != configs.keys() or not scores:
        raise ValueError("Missing development scores")
    return min(
        configs,
        key=lambda k: (-scores[k], configs[k]["horizon"] != 100, int(k[1:])),
    )


def pair(settings, split):
    for left, right in settings["pairs"][split]:
        out = ev.STUDY / "pairs" / split / (left + "-vs-" + right)
        if not out.exists():
            code = compare(
                [
                    "pair",
                    "--baseline",
                    str(ev.STUDY / left / split),
                    "--candidate",
                    str(ev.STUDY / right / split),
                    "--output",
                    str(out),
                ]
            )
            if code:
                raise ValueError(f"Pairing failed at {out}")
        archive(out, "pair")
        p = ev.read(out / "pair.json")
        if not p["matched"] or (p["baseline"], p["candidate"]) != (
            left + "/" + split,
            right + "/" + split,
        ):
            raise ValueError("Wrong matched trial archive")
        g = p["groups"]["overall"]
        print(f"{out.name} | gained {g['gained']} | lost {g['lost']}")


def seal(settings):
    if any((ev.RUNS / (k + "_final")).exists() for k in settings["trials"]):
        raise ValueError(
            "A final run already exists. Use the original selection record."
        )
    _, audit, _ = ev.acquisition(settings)
    print(
        f"Verified {audit['distinct']} distinct demonstrations against the collection logs"
    )
    models = {key: ev.model(key, label) for key, label in settings["models"].items()}
    scores, logs = {}, {}
    for key, t in settings["trials"].items():
        dev = ev.trial(key, {**t, "heldout": False}, models)["dev"]
        scores[key] = dev["groups"]["overall"]["successes"]
        logs[key] = dev["official_sha256"]
    pair(settings, "dev")
    winner = rank(settings["trials"], scores)
    if not settings["trials"][winner]["heldout"]:
        raise ValueError("The selected model needs a final test")
    return {
        **settings,
        "selected": winner,
        "development_successes": scores,
        "development_logs": logs,
        "weights": {k: m["weights"] for k, m in models.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["pair-dev", "freeze", "pair-final"])
    parser.add_argument("--study", type=Path, default=HERE / "study.json")
    parser.add_argument("--selection", type=Path, default=HERE / "design.json")
    args = parser.parse_args()
    if args.operation == "pair-final":
        pair(ev.read(args.selection.resolve()), "final")
        return
    spec = ev.read(args.study.resolve())
    if args.operation == "pair-dev":
        pair(spec, "dev")
        return
    data = seal(spec)
    with args.selection.open("x") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
    print(data["selected"], data["development_successes"])


if __name__ == "__main__":
    main()
