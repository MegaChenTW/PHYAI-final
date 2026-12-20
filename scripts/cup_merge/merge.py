"""Append one disjoint addition to a frozen dataset without re-encoding videos."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from lerobot.datasets.compute_stats import aggregate_stats, get_feature_stats
from lerobot.datasets.utils import write_info, write_stats, write_tasks

from .dataset import (
    EPISODES,
    META,
    Dataset,
    dataset_hashes,
    episode_stats,
    read_dataset,
    ref,
    relative,
    require,
    sample_and_ingest,
)

MANIFEST = "merge_manifest.json"


def check(root: Path) -> dict:
    data = read_dataset(root)
    if (root / MANIFEST).is_file():
        manifest = json.loads((root / MANIFEST).read_text())
        require(data.hashes == manifest["output_sha256"], "Dataset files changed since assembly")
        require(data.fingerprints == manifest["trajectory_sha256"], "Trajectory order changed since assembly")
    return sample_and_ingest(data)


def remap_episode(row: dict, arrays: dict, layout: dict, frame_offset: int, episode_offset: int) -> dict:
    result = dict(row)
    start, end = row["dataset_from_index"], row["dataset_to_index"]
    result.update(
        episode_index=row["episode_index"] + episode_offset,
        dataset_from_index=start + frame_offset,
        dataset_to_index=end + frame_offset,
    )
    for group, mapping in layout.items():
        chunk, file = mapping[ref(row, group)]
        result[f"{group}/chunk_index"] = chunk
        result[f"{group}/file_index"] = file
    # All measurements and camera timestamps stay in their original coordinate systems.
    for name, values in arrays.items():
        stats = get_feature_stats(values[start:end], axis=0, keepdims=True)
        for stat, value in stats.items():
            key = f"stats/{name}/{stat}"
            if key in row:
                result[key] = value.tolist()
    return result


def write_dataset(out: Path, baseline: Dataset, addition: Dataset) -> dict:
    """Keep baseline shards byte-for-byte and give each addition shard its own destination."""
    total_eps = len(baseline.episodes) + len(addition.episodes)
    start = baseline.info["total_frames"]
    tasks = list(dict.fromkeys(baseline.tasks + addition.tasks))
    task_map = np.array([tasks.index(text) for text in addition.tasks], dtype=np.int64)
    arrays = {
        "index": addition.values["index"] + start,
        "episode_index": addition.values["episode_index"] + len(baseline.episodes),
    }
    if not np.array_equal(task_map, np.arange(len(task_map))):
        arrays["task_index"] = task_map[addition.values["task_index"]]

    # Each camera, frame data and episode metadata have independent file boundaries.
    layout = {}
    chunk_size = baseline.info["chunks_size"]
    for group, paths in baseline.shards.items():
        for path in paths.values():
            dest = out / path.relative_to(baseline.root)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)
        chunk, file = max(paths)
        first = chunk * chunk_size + file + 1
        layout[group] = {key: divmod(first + i, chunk_size) for i, key in enumerate(addition.shards[group])}

    episodes = list(baseline.episodes)
    copied = {}
    for group, paths in addition.shards.items():
        for key, path in paths.items():
            dest = out / relative(group, layout[group][key])
            dest.parent.mkdir(parents=True, exist_ok=True)
            require(not dest.exists(), f"Shard collision at {dest}")
            copied[str(path.relative_to(addition.root))] = str(dest.relative_to(out))
            if group == "data":
                frames = pq.read_table(path)
                first = frames["index"][0].as_py()
                for name, values in arrays.items():
                    col = frames.schema.get_field_index(name)
                    frames = frames.set_column(
                        col, frames.schema.field(col), pa.array(values[first : first + len(frames)])
                    )
                pq.write_table(frames, dest)
            elif group == META:
                meta = pq.read_table(path)
                rows = [remap_episode(r, arrays, layout, start, len(baseline.episodes)) for r in meta.to_pylist()]
                pq.write_table(pa.Table.from_pylist(rows, schema=meta.schema), dest)
                episodes.extend(rows)
            else:
                shutil.copyfile(path, dest)

    info = dict(
        baseline.info,
        total_episodes=total_eps,
        total_frames=start + addition.info["total_frames"],
        total_tasks=len(tasks),
        splits={"train": f"0:{total_eps}"},
    )
    write_info(info, out)
    write_tasks(pd.DataFrame({"task_index": range(len(tasks))}, index=tasks), out)
    write_stats(aggregate_stats([episode_stats(row) for row in episodes]), out)
    return copied


def verify_order(merged: Dataset, baseline: Dataset, addition: Dataset, copied: dict) -> None:
    """Compare every frame and all unchanged episode metadata back to their sources."""
    require(merged.fingerprints == baseline.fingerprints + addition.fingerprints, "Trajectory order changed")
    for src, offset, ep0 in ((baseline, 0, 0), (addition, baseline.info["total_frames"], len(baseline.episodes))):
        segment = slice(offset, offset + src.info["total_frames"])
        for name, original in src.values.items():
            target = merged.values[name][segment]
            if name == "index":
                expected = original + offset
            elif name == "episode_index":
                expected = original + ep0
            elif name == "task_index":
                expected = np.asarray(src.tasks)[original]
                target = np.asarray(merged.tasks)[target]
            else:
                expected = original
            require(np.array_equal(target, expected), f"{name} changed during assembly from {src.root}")
        for name, digest in src.hashes.items():
            if name.startswith("videos/") or (src is baseline and name.startswith(("data/", "meta/episodes/"))):
                target = name if src is baseline else copied[name]
                require(merged.hashes[target] == digest, f"Copy checksum mismatch for {name}")
        for i, row in enumerate(src.episodes):
            result = merged.episodes[ep0 + i]
            for group in src.shards:
                old_path = str(relative(group, ref(row, group)))
                expected_path = old_path if src is baseline else copied[old_path]
                require(
                    str(relative(group, ref(result, group))) == expected_path,
                    f"Episode {ep0 + i} references the wrong {group} file",
                )
            for key, value in row.items():
                if (
                    key in ("episode_index", "dataset_from_index", "dataset_to_index")
                    or key.endswith(("/chunk_index", "/file_index"))
                    or key.startswith(("stats/index/", "stats/task_index/", "stats/episode_index/"))
                ):
                    continue
                require(result[key] == value, f"Metadata {key} changed for episode {ep0 + i}")


def merge(e1_root: Path, addition_root: Path, output: Path, expected_addition: int | None = None) -> dict:
    """Append to E1, which always has exactly 50 episodes."""
    return _merge(e1_root, addition_root, output, expected_addition, source_key="e1", expected_baseline=EPISODES)


def merge_baseline(
    baseline_root: Path,
    addition_root: Path,
    output: Path,
    *,
    expected_baseline: int,
    expected_addition: int | None = None,
) -> dict:
    """Append to a frozen prefix of an explicitly specified size."""
    require(expected_baseline > 0, "Expected baseline size must be positive")
    return _merge(
        baseline_root,
        addition_root,
        output,
        expected_addition,
        source_key="baseline",
        expected_baseline=expected_baseline,
    )


def _merge(
    baseline_root: Path,
    addition_root: Path,
    output: Path,
    expected_addition: int | None,
    *,
    source_key: str,
    expected_baseline: int,
) -> dict:
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Refusing to replace {output}")
    target = output.resolve()
    source_name = "E1" if source_key == "e1" else "Baseline"
    roots = (baseline_root.resolve(strict=True), addition_root.resolve(strict=True))
    require(roots[0] != roots[1], f"{source_name} and addition must be distinct datasets")
    require(not any(target.is_relative_to(p) for p in roots), "Output must be outside both source datasets")
    baseline = read_dataset(baseline_root)
    count = len(baseline.episodes)
    require(
        count == expected_baseline, f"{source_name} must have exactly {expected_baseline} episodes, got {count}"
    )
    addition = read_dataset(addition_root)
    if expected_addition is not None:
        require(len(addition.episodes) == expected_addition, f"Expected {expected_addition} addition episodes")
    require(baseline.info["features"] == addition.info["features"], "Different source feature schemas")
    duplicates = set(baseline.fingerprints) & set(addition.fingerprints)
    require(not duplicates, f"{len(duplicates)} duplicate trajectories between {source_name} and addition")

    target.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".cup-merge-") as work:
        stage = Path(work) / target.name
        copied = write_dataset(stage, baseline, addition)
        merged = read_dataset(stage)
        verify_order(merged, baseline, addition, copied)
        checks = sample_and_ingest(merged)
        for src in (baseline, addition):
            require(dataset_hashes(src.root) == src.hashes, f"Source changed during assembly at {src.root}")
        report = {
            source_key: {
                "source": str(baseline.root),
                "episodes": [0, count],
                "frames": [0, baseline.info["total_frames"]],
                "sha256": baseline.hashes,
            },
            "addition": {
                "source": str(addition.root),
                "episodes": [count, checks["episodes"]],
                "frames": [baseline.info["total_frames"], checks["frames"]],
                "sha256": addition.hashes,
                "shards": copied,
            },
            "trajectory_sha256": merged.fingerprints,
            "output_sha256": merged.hashes,
            "checks": checks,
        }
        (stage / MANIFEST).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        require(not target.exists() and not target.is_symlink(), f"Output appeared during assembly at {target}")
        stage.rename(target)
    return checks
