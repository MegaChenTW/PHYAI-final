"""Assemble finalized P6 recordings, preserve their provenance, and verify the merge."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import tempfile

import av
import numpy as np

from p2_collect_merge import CAMS, DS, WS, build, episodes_meta, table, verify
from p5_check import pair_id

BASELINE = "cup_v5_eval"
OUTPUT = "cup_v5_p6_150"
RECORDS = WS / "experiment_records/p6"
TARGET = 100


def read_batch(name, log):
    root = DS / name
    if f"FINALIZED {root}\n" not in log.read_text():
        raise ValueError(f"{name}: missing recorder finalization")
    with (WS / "diagnostics" / f"{name}.jsonl").open() as source:
        header = json.loads(next(source))
        attempts = list(map(json.loads, source))
    required = dict(sm="v5", mode="auto", cup_range="eval", light_range="eval",
                    save_rule="eval", overshoot_frac=0.0)
    if any(header.get(key) != value for key, value in required.items()):
        raise ValueError(f"{name}: different collection settings")
    if Path(header["dataset"]).resolve() != root.resolve():
        raise ValueError(f"{name}: diagnostics dataset mismatch")
    if [row["attempt"] for row in attempts] != list(range(1, header["count"] + 1)):
        raise ValueError(f"{name}: incomplete attempt log")
    metadata = episodes_meta(root)
    exported = []
    for row in attempts:
        count = row["saved_total"]
        if count == len(exported):
            continue
        if count != len(exported) + 1 or count > len(metadata):
            raise ValueError(f"{name}: invalid save count on attempt {row['attempt']}")
        episode = metadata[count - 1]
        if (not row["sm_success"] or not row["eval_success"] or row["steps"] > 1200
                or episode["length"] != row["steps"] - 5 or episode["episode_index"] != count - 1):
            raise ValueError(f"{name}: saved episode disagrees with diagnostics on attempt {row['attempt']}")
        start = row["start"]["blue"][:2] + row["start"]["pink"][:2]
        exported.append(dict(dataset=name, seed=header["seed"], source_episode=count - 1,
                             attempt=row["attempt"], frames=episode["length"], start_xy=start))
    if len(exported) != len(metadata):
        raise ValueError(f"{name}: metadata and save count disagree")
    return exported, dict(dataset=name, seed=header["seed"], attempts=len(attempts), saved=len(exported),
                          failures=[dict(attempt=row["attempt"], label=row["label"])
                                    for row, previous in zip(attempts, [0] + [r["saved_total"] for r in attempts])
                                    if row["saved_total"] == previous])


def select(batches):
    original, baseline = read_batch(BASELINE, WS / "record-cup_v5_eval.log")
    if len(original) != 50 or sum(row["frames"] for row in original) != 44935 or baseline["seed"] != 505:
        raise ValueError("unexpected baseline")
    selected = original.copy()
    starts = {tuple(row["start_xy"]) for row in selected}
    if len(starts) != 50:
        raise ValueError("duplicate baseline cup starts")
    seeds = {505}
    summaries = [baseline]
    excluded = []
    for name in batches:
        expected = 1010 + len(summaries) - 1
        source, summary = read_batch(name, RECORDS / f"record-seed{expected}.log")
        if summary["seed"] != expected or expected in seeds:
            raise ValueError(f"{name}: unexpected or repeated seed")
        seeds.add(expected)
        summaries.append(summary)
        for row in source:
            key = tuple(row["start_xy"])
            if key in starts or len(selected) == 50 + TARGET:
                excluded.append(dict(row, reason="duplicate cup start" if key in starts else "surplus"))
            else:
                selected.append(row)
                starts.add(key)
    for index, row in enumerate(selected):
        row["episode_index"] = index
    return dict(remaining=TARGET + 50 - len(selected), batches=summaries, sources=selected, excluded=excluded)


def coverage(assembled):
    metadata = episodes_meta(assembled)
    frames = table(assembled)
    counts = [Counter(), Counter()]
    lights = [[], []]
    for episode in metadata:
        index = episode["dataset_from_index"]
        pos = {cup: frames[f"object_position.{cup}"][index] for cup in ("blue_cup", "pink_cup")}
        group = int(episode["episode_index"] >= 50)
        counts[group][pair_id(pos)] += 1
        lights[group].append(frames["lighting.rect_light"][index].tolist())
    original, added = counts
    combined = original + added
    return dict(
        baseline_pairs=len(set(original) - {None}), merged_pairs=len(set(combined) - {None}),
        new_pairs=len(set(added) - set(original) - {None}),
        repeated_pairs=sum(n >= 2 for pair, n in combined.items() if pair is not None),
        both_in_area=sum(n for pair, n in combined.items() if pair is not None),
        lighting=[dict(min=np.min(data, axis=0).tolist(), max=np.max(data, axis=0).tolist()) for data in lights],
    )


def video_hashes(root):
    """Hash the compressed video packets for each episode in presentation order."""
    files = defaultdict(list)
    for episode in episodes_meta(root):
        for camera in CAMS:
            prefix = f"videos/{camera}/"
            path = root / prefix / f"chunk-{episode[prefix + 'chunk_index']:03d}" / (
                f"file-{episode[prefix + 'file_index']:03d}.mp4"
            )
            start = round(episode[prefix + "from_timestamp"] * 60)
            length = episode["length"]
            files[path].append((start, length, episode["episode_index"], camera))
    hashes = {}
    for path, spans in files.items():
        with av.open(str(path)) as source:
            stream = source.streams.video[0]
            if (stream.width, stream.height, stream.average_rate) != (640, 480, 60):
                raise ValueError(f"{path}: expected 640×480 at 60 Hz")
            packets = (pkt for pkt in source.demux(stream) if pkt.pts is not None)
            expected_start = 0
            for start, length, index, camera in sorted(spans):
                if start != expected_start:
                    raise ValueError(f"{path}: gap or overlap before episode {index}")
                digest = hashlib.sha256()
                for frame in range(start, start + length):
                    packet = next(packets, None)
                    if packet is None or packet.pts * packet.time_base * 60 != frame:
                        raise ValueError(f"{path}: timeline mismatch at frame {frame}")
                    digest.update(packet.size.to_bytes(8, "big"))
                    digest.update(bytes(packet))
                hashes[index, camera] = digest.hexdigest()
                expected_start += length
            if next(packets, None) is not None:
                raise ValueError(f"{path}: frames after the final episode")
    return hashes


def verify_video_payloads(root, selection):
    originals = {name: video_hashes(DS / name) for name in {row["dataset"] for row in selection}}
    assembled = video_hashes(root)
    for row in selection:
        for camera in CAMS:
            if assembled[row["episode_index"], camera] != originals[row["dataset"]][row["source_episode"], camera]:
                raise ValueError(f"Video stream changed for episode {row['episode_index']}, {camera}")
    return len(assembled)


def run_merge(selection):
    if selection["remaining"]:
        raise ValueError(f"still missing {selection['remaining']} successful recordings")
    out = DS / OUTPUT
    if out.exists():
        raise FileExistsError(out)
    parts = {}
    for row in selection["sources"]:
        parts.setdefault(row["dataset"], []).append(row["source_episode"])
    parts = list(parts.items())
    with tempfile.TemporaryDirectory(prefix="p6-merge-", dir=DS) as staging:
        stage = Path(staging)
        build(parts, DS, stage / "trim", stage, OUTPUT)
        reference = json.loads((DS / BASELINE / "meta/info.json").read_text())
        report = verify(parts, DS, stage, OUTPUT, set(), reference)
        report["coverage"] = coverage(stage / OUTPUT)
        report["matching_video_streams"] = verify_video_payloads(stage / OUTPUT, selection["sources"])
        (RECORDS / "merge-verification.json").write_text(json.dumps(report, indent=2) + "\n")
        if report["problems"] or report["episodes"] != 150 or not report["untouched_identical"]:
            raise ValueError(f"merge verification failed: {report['problems']}")
        os.rename(stage / OUTPUT, out)
    print(f"Verified {report['episodes']} episodes, {report['frames']} frames, "
          f"{report['video_checked']} pixel-identical camera samples", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["remaining", "merge"])
    parser.add_argument("batches", nargs="*")
    args = parser.parse_args()
    selection = select(args.batches)
    if args.mode == "remaining":
        print(selection["remaining"])
    else:
        (RECORDS / "sources.json").write_text(json.dumps(selection, indent=2) + "\n")
        run_merge(selection)


if __name__ == "__main__":
    main()
