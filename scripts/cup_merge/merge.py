"""Append one disjoint addition to a frozen E1 without re-encoding videos."""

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


def write_dataset(out: Path, e1: Dataset, addition: Dataset) -> dict:
    """Keep E1 shards byte-for-byte and give each addition shard its own destination."""
    total_eps = len(e1.episodes) + len(addition.episodes)
    start = e1.info["total_frames"]
    tasks = list(dict.fromkeys(e1.tasks + addition.tasks))
    task_map = np.array([tasks.index(text) for text in addition.tasks], dtype=np.int64)
    arrays = {
        "index": addition.values["index"] + start,
        "episode_index": addition.values["episode_index"] + len(e1.episodes),
    }
    if not np.array_equal(task_map, np.arange(len(task_map))):
        arrays["task_index"] = task_map[addition.values["task_index"]]

    # Each camera, frame data and episode metadata have independent file boundaries.
    layout = {}
    chunk_size = e1.info["chunks_size"]
    for group, paths in e1.shards.items():
        for path in paths.values():
            dest = out / path.relative_to(e1.root)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)
        chunk, file = max(paths)
        first = chunk * chunk_size + file + 1
        layout[group] = {key: divmod(first + i, chunk_size) for i, key in enumerate(addition.shards[group])}

    episodes = list(e1.episodes)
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
                rows = [remap_episode(r, arrays, layout, start, len(e1.episodes)) for r in meta.to_pylist()]
                pq.write_table(pa.Table.from_pylist(rows, schema=meta.schema), dest)
                episodes.extend(rows)
            else:
                shutil.copyfile(path, dest)

    info = dict(
        e1.info,
        total_episodes=total_eps,
        total_frames=start + addition.info["total_frames"],
        total_tasks=len(tasks),
        splits={"train": f"0:{total_eps}"},
    )
    write_info(info, out)
    write_tasks(pd.DataFrame({"task_index": range(len(tasks))}, index=tasks), out)
    write_stats(aggregate_stats([episode_stats(row) for row in episodes]), out)
    return copied


def verify_order(merged: Dataset, e1: Dataset, addition: Dataset, copied: dict) -> None:
    """Compare every frame and all unchanged episode metadata back to their sources."""
    require(merged.fingerprints == e1.fingerprints + addition.fingerprints, "Trajectory order changed")
    for src, offset, ep0 in ((e1, 0, 0), (addition, e1.info["total_frames"], len(e1.episodes))):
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
            if name.startswith("videos/") or (src is e1 and name.startswith(("data/", "meta/episodes/"))):
                target = name if src is e1 else copied[name]
                require(merged.hashes[target] == digest, f"Copy checksum mismatch for {name}")
        for i, row in enumerate(src.episodes):
            result = merged.episodes[ep0 + i]
            for group in src.shards:
                old_path = str(relative(group, ref(row, group)))
                expected_path = old_path if src is e1 else copied[old_path]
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
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Refusing to replace {output}")
    target = output.resolve()
    roots = (e1_root.resolve(strict=True), addition_root.resolve(strict=True))
    require(roots[0] != roots[1], "E1 and addition must be distinct datasets")
    require(not any(target.is_relative_to(p) for p in roots), "Output must be outside both source datasets")
    e1 = read_dataset(e1_root)
    require(len(e1.episodes) == EPISODES, f"E1 must have exactly {EPISODES} episodes, got {len(e1.episodes)}")
    addition = read_dataset(addition_root)
    if expected_addition is not None:
        require(len(addition.episodes) == expected_addition, f"Expected {expected_addition} addition episodes")
    require(e1.info["features"] == addition.info["features"], "Different source feature schemas")
    duplicates = set(e1.fingerprints) & set(addition.fingerprints)
    require(not duplicates, f"{len(duplicates)} duplicate trajectories between E1 and addition")

    target.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".cup-merge-") as work:
        stage = Path(work) / target.name
        copied = write_dataset(stage, e1, addition)
        merged = read_dataset(stage)
        verify_order(merged, e1, addition, copied)
        checks = sample_and_ingest(merged)
        for src in (e1, addition):
            require(dataset_hashes(src.root) == src.hashes, f"Source changed during assembly at {src.root}")
        report = {
            "e1": {
                "source": str(e1.root),
                "episodes": [0, EPISODES],
                "frames": [0, e1.info["total_frames"]],
                "sha256": e1.hashes,
            },
            "addition": {
                "source": str(addition.root),
                "episodes": [EPISODES, checks["episodes"]],
                "frames": [e1.info["total_frames"], checks["frames"]],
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
