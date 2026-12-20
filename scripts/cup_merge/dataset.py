"""Read complete local LeRobot v3 cup shards and verify their relationships."""

from __future__ import annotations

import hashlib
import tempfile
from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from data_verification import ingest_dataset
from lerobot.datasets.compute_stats import aggregate_stats
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.utils import (
    DEFAULT_DATA_PATH,
    DEFAULT_VIDEO_PATH,
    load_info,
    load_stats,
    load_tasks,
    unflatten_dict,
)

CAMERAS = ("observation.images.front", "observation.images.wrist")
CUPS = ("blue_cup", "pink_cup")
META = "meta/episodes"
FPS = 60
EPISODES = 50
Shard = tuple[int, int]


def require(condition, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def relative(group: str, shard: Shard) -> Path:
    suffix = "mp4" if group.startswith("videos/") else "parquet"
    return Path(group) / f"chunk-{shard[0]:03d}" / f"file-{shard[1]:03d}.{suffix}"


def files(root: Path, group: str) -> dict[Shard, Path]:
    ext = "mp4" if group.startswith("videos/") else "parquet"
    result = {}
    for path in sorted((root / group).rglob(f"*.{ext}")):
        key = (int(path.parent.name.removeprefix("chunk-")), int(path.stem.removeprefix("file-")))
        require(min(key) >= 0 and path == root / relative(group, key), f"Invalid shard path {path}")
        result[key] = path
    require(result, f"No {group} shards under {root}")
    return result


def ref(row: dict, group: str) -> Shard:
    return row[f"{group}/chunk_index"], row[f"{group}/file_index"]


def episode_stats(row: dict) -> dict:
    return unflatten_dict({k[6:]: np.asarray(v) for k, v in row.items() if k.startswith("stats/")})


def dataset_hashes(root: Path) -> dict[str, str]:
    """Fingerprint the complete on-disk training inputs, excluding scratch images and reports."""
    paths = [root / "meta" / name for name in ("info.json", "stats.json", "tasks.parquet")]
    for group, pattern in (("data", "*.parquet"), (META, "*.parquet"), ("videos", "*.mp4")):
        paths.extend(sorted((root / group).rglob(pattern)))
    return {str(p.relative_to(root)): sha256(p) for p in paths}


def check_video(path: Path, frames: int, feature: dict) -> None:
    """Use packet presentation times to check every frame, including reordered codecs."""
    with av.open(str(path)) as video:
        require(len(video.streams.video) == 1, f"Expected one video stream in {path}")
        stream = video.streams.video[0]
        require((stream.height, stream.width, 3) == feature["shape"], f"Camera dimensions differ in {path}")
        require(stream.average_rate == FPS, f"Unexpected frame rate in {path}")
        info = feature.get("info") or feature.get("video_info", {})
        if "video.codec" in info:
            require(info["video.codec"] == stream.codec_context.codec.canonical_name, f"Codec mismatch in {path}")
        pts = sorted(p.pts for p in video.demux(stream) if p.pts is not None)
        require(len(pts) == frames, f"Frame count mismatch in {path}, expected {frames} and found {len(pts)}")
        times = np.asarray(pts) * float(stream.time_base)
        require(np.allclose(times, np.arange(frames) / FPS, rtol=0, atol=1e-4), f"Video timing gap in {path}")


def check_stats(root: Path, info: dict, episodes: list[dict], values: dict) -> None:
    """Use recorder precision for moments and LeRobot's sample-weighted aggregation."""
    recorded = load_stats(root)
    require(recorded and recorded.keys() == info["features"].keys(), f"Missing feature statistics in {root}")
    per_episode = []
    for row in episodes:
        stats = episode_stats(row)
        per_episode.append(stats)
        require(stats.keys() == recorded.keys(), f"Incomplete episode statistics in {root}")
        for key, data in stats.items():
            context = f"{root} episode {row['episode_index']} {key}"
            require(data.keys() == recorded[key].keys(), f"Inconsistent statistics for {context}")
            require(all(np.isfinite(v).all() for v in data.values()), f"Non-finite statistics for {context}")
            shape = (3, 1, 1) if key in CAMERAS else info["features"][key]["shape"]
            require(
                all(v.shape == shape for name, v in data.items() if name != "count"),
                f"Invalid statistic shape for {context}",
            )
            require(
                data["count"].shape == (1,) and 0 < data["count"][0] <= row["length"],
                f"Invalid count for {context}",
            )
            if key in CAMERAS:
                # LeRobot samples images before compression. Their count can differ from length.
                continue
            require(data["count"][0] == row["length"], f"Wrong frame count for {context}")
            x = values[key][row["dataset_from_index"] : row["dataset_to_index"]]
            mean = x.mean(axis=0)
            # LeRobot 0.4.4 uses E[x^2] - E[x]^2 on the original array dtype.
            std = np.sqrt(np.maximum(0, (x**2).mean(axis=0) - mean**2))
            for stat, value in (("min", x.min(axis=0)), ("max", x.max(axis=0)), ("mean", mean), ("std", std)):
                require(np.allclose(data[stat], value, rtol=1e-5, atol=1e-6), f"Incorrect {stat} for {context}")
    for key, stats in aggregate_stats(per_episode).items():
        for stat, expected in stats.items():
            value = recorded[key][stat]
            require(
                value.shape == expected.shape and np.allclose(value, expected, rtol=1e-7, atol=1e-9),
                f"Global {key}/{stat} disagrees with episode statistics in {root}",
            )


@dataclass
class Dataset:
    root: Path
    info: dict
    tasks: list[str]
    shards: dict[str, dict[Shard, Path]]
    episodes: list[dict]
    values: dict[str, np.ndarray]
    fingerprints: list[str]
    hashes: dict[str, str]


def read_dataset(root: Path) -> Dataset:
    """Read and validate local files first, before LeRobot can attempt its Hub fallback."""
    root = root.resolve(strict=True)
    hashes = dataset_hashes(root)
    info = load_info(root)
    require(
        info["codebase_version"] == "v3.0" and info["robot_type"] == "franka_panda" and info["fps"] == FPS,
        f"Expected a v3.0 Franka Cup Stacking dataset at {root}",
    )
    require(
        info["data_path"] == DEFAULT_DATA_PATH and info["video_path"] == DEFAULT_VIDEO_PATH,
        f"Expected standard LeRobot shard paths in {root}",
    )
    features = info["features"]
    require(
        {k for k, v in features.items() if v["dtype"] == "video"} == set(CAMERAS),
        f"Expected front and wrist videos at {root}",
    )
    shapes = {"action": (8,), "observation.state": (9,), **{f"object_position.{cup}": (3,) for cup in CUPS}}
    for key, shape in shapes.items():
        require(
            features[key]["dtype"] == "float32" and features[key]["shape"] == shape, f"Invalid {key} in {root}"
        )
    for key in ("index", "episode_index", "task_index", "frame_index", "timestamp"):
        dtype = "float32" if key == "timestamp" else "int64"
        require(features[key]["dtype"] == dtype and features[key]["shape"] == (1,), f"Invalid {key} in {root}")
    tasks = load_tasks(root)
    names = tasks.index.tolist()
    require(
        len(names) == info["total_tasks"]
        and len(set(names)) == len(names)
        and all(isinstance(t, str) and t for t in names)
        and tasks["task_index"].tolist() == list(range(len(names))),
        f"Invalid task mapping in {root}",
    )
    groups = ["data", META, *(f"videos/{key}" for key in CAMERAS)]
    shards = {group: files(root, group) for group in groups}
    require(len(hashes) == 3 + sum(map(len, shards.values())), f"Unaccounted training files in {root}")
    require(
        info["chunks_size"] > 0 and all(f < info["chunks_size"] for group in shards.values() for _, f in group),
        f"Invalid file index for chunks_size in {root}",
    )

    episodes = []
    for key, path in shards[META].items():
        rows = pq.read_table(path).to_pylist()
        require(rows and all(ref(r, META) == key for r in rows), f"Incorrect episode shard reference in {path}")
        episodes.extend(rows)
    require(
        len(episodes) == info["total_episodes"] and info["splits"] == {"train": f"0:{len(episodes)}"},
        f"Expected a complete training split in {root}",
    )

    tables, spans, n = [], {}, 0
    for key, path in shards["data"].items():
        table = pq.read_table(path)
        require(len(table) and set(table.column_names) == features.keys() - set(CAMERAS), f"Bad columns in {path}")
        tables.append(table.select(tables[0].column_names) if tables else table)
        spans[key] = (n, n + len(table))
        n += len(table)
    require(n == info["total_frames"], f"Incorrect total_frames in {root}")
    table = pa.concat_tables(tables)
    values = {}
    for name, col in zip(table.column_names, table.columns, strict=True):
        arr = col.combine_chunks()
        if pa.types.is_fixed_size_list(arr.type) or pa.types.is_list(arr.type):
            require(
                np.all(arr.value_lengths().to_numpy() == features[name]["shape"][0]), f"Ragged {name} at {root}"
            )
            values[name] = arr.flatten().to_numpy().reshape(n, -1)
        else:
            values[name] = arr.to_numpy()
        require(
            values[name].shape == ((n,) if features[name]["shape"] == (1,) else (n, *features[name]["shape"])),
            f"Inconsistent frame shape for {name} at {root}",
        )
        require(
            values[name].dtype == np.dtype(features[name]["dtype"]) and np.isfinite(values[name]).all(),
            f"Invalid frame values for {name} at {root}",
        )
    require(np.array_equal(values["index"], np.arange(n)), f"Non-contiguous frame index at {root}")
    require(
        np.all((values["task_index"] >= 0) & (values["task_index"] < len(names))), f"Invalid task index at {root}"
    )

    fingerprints = []
    video_lengths = {key: {} for key in CAMERAS}
    start = 0
    for i, row in enumerate(episodes):
        context = f"{root} episode {i}"
        length = row["length"]
        end = start + length
        require(
            row["episode_index"] == i
            and length > 0
            and row["dataset_from_index"] == start
            and row["dataset_to_index"] == end,
            f"Invalid episode boundary for {context}",
        )
        lo, hi = spans[ref(row, "data")]
        require(lo <= start < end <= hi, f"Wrong data shard for {context}")
        require(np.all(values["episode_index"][start:end] == i), f"Mixed episode IDs for {context}")
        require(
            np.array_equal(values["frame_index"][start:end], np.arange(length)), f"Bad frame_index for {context}"
        )
        require(
            np.allclose(values["timestamp"][start:end], np.arange(length) / FPS, rtol=0, atol=1e-5),
            f"Bad timestamps for {context}",
        )
        text = {names[k] for k in np.unique(values["task_index"][start:end])}
        require(set(row["tasks"]) == text, f"Task text mismatch for {context}")
        digest = hashlib.sha256()
        for field in ("action", "observation.state", "object_position.blue_cup", "object_position.pink_cup"):
            digest.update(values[field][start:end].tobytes())
        fingerprints.append(digest.hexdigest())
        for key, lengths in video_lengths.items():
            group = f"videos/{key}"
            shard = ref(row, group)
            pos = lengths.get(shard, 0)
            require(
                abs(row[f"{group}/from_timestamp"] - pos / FPS) < 1e-4
                and abs(row[f"{group}/to_timestamp"] - (pos + length) / FPS) < 1e-4,
                f"Invalid {key} boundaries for {context}",
            )
            lengths[shard] = pos + length
        start = end
    require(start == n, f"Metadata leaves unclaimed frames at {root}")
    require(len(set(fingerprints)) == len(episodes), f"Duplicate trajectory in {root}")
    for key, lengths in video_lengths.items():
        videos = shards[f"videos/{key}"]
        require(lengths.keys() == videos.keys(), f"Missing or unreferenced {key} files at {root}")
        for shard, count in lengths.items():
            check_video(videos[shard], count, features[key])
    check_stats(root, info, episodes, values)
    return Dataset(root, info, names, shards, episodes, values, fingerprints, hashes)


def sample_and_ingest(data: Dataset) -> dict:
    """Exercise the actual training reader and official coverage ingest on CPU."""
    horizon = 100
    ds = LeRobotDataset(
        "local/" + data.root.name,
        root=data.root,
        video_backend="pyav",
        download_videos=False,
        delta_timestamps={"action": [i / FPS for i in range(horizon)]},
    )
    require(
        len(ds) == data.info["total_frames"] and ds.num_episodes == len(data.episodes),
        "LeRobot sample counts disagree with the local shards",
    )
    samples = 0
    for row in data.episodes:
        end = row["dataset_to_index"]
        for i in (row["dataset_from_index"], end - 1):
            sample = ds[i]
            samples += 1
            for key in ("index", "episode_index", "frame_index", "task_index", "observation.state"):
                require(np.array_equal(sample[key].numpy(), data.values[key][i]), f"LeRobot {key} mismatch at {i}")
            require(sample["task"] == data.tasks[data.values["task_index"][i]], f"Wrong task at {i}")
            indices = i + np.arange(horizon)
            expected = data.values["action"][np.minimum(indices, end - 1)]
            require(
                np.array_equal(sample["action"].numpy(), expected)
                and np.array_equal(sample["action_is_pad"].numpy(), indices >= end),
                f"LeRobot action chunk crosses an episode boundary at {i}",
            )
            for key in CAMERAS:
                h, w, c = data.info["features"][key]["shape"]
                require(tuple(sample[key].shape) == (c, h, w), f"Wrong decoded {key} shape at {i}")
    with tempfile.TemporaryDirectory(prefix="cup-ingest-") as tmp:
        _, placements = ingest_dataset(data.root, tmp, name="check", task="HCIS-CupStacking-SingleArm-v0")
        require(
            placements.episode_indices == list(range(len(data.episodes)))
            and placements.object_names == list(CUPS)
            and len(placements.placements) == len(data.episodes) * len(CUPS),
            "Coverage ingest did not recover both cups in every episode",
        )
        for item in placements.placements:
            i = data.episodes[item.episode_index]["dataset_from_index"]
            require(
                np.array_equal([item.x, item.y, item.z], data.values[f"object_position.{item.object_name}"][i]),
                f"Coverage ingest changed the initial position at {i}",
            )
    return dict(
        episodes=ds.num_episodes,
        frames=len(ds),
        tasks=data.tasks,
        boundary_samples=samples,
        action_horizon=horizon,
        coverage_positions=len(placements.placements),
        video_backend=ds.video_backend,
    )
