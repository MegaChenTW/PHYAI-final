"""End-to-end tests with synthetic data only. No simulator or Hub needed."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import av
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from lerobot.datasets.compute_stats import (
    aggregate_stats,
    compute_episode_stats,
    get_feature_stats,
    sample_indices,
)
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.utils import (
    DEFAULT_DATA_PATH,
    DEFAULT_VIDEO_PATH,
    flatten_dict,
    write_info,
    write_stats,
)

from scripts.cup_merge.__main__ import main
from scripts.cup_merge.merge import check, merge, merge_baseline

FRONT = "observation.images.front"
WRIST = "observation.images.wrist"
TEXT = "pick up the blue cup and place it on the pink cup."
COLOR = "pick up the blue object and place it on the pink object."
H, W = 48, 64


def encode(path: Path, levels: list[int]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as dest:
        stream = dest.add_stream("libx264", rate=60)
        stream.width, stream.height = W, H
        stream.pix_fmt = "yuv420p"
        stream.options = {"preset": "ultrafast", "crf": "12", "threads": "1"}
        for level in levels:
            frame = av.VideoFrame.from_ndarray(np.full((H, W, 3), level, dtype=np.uint8), format="rgb24")
            dest.mux(stream.encode(frame))
        dest.mux(stream.encode())


def synthetic(root: Path, ids: range, tasks: list[str], length: int | None = None) -> Path:
    # Distinct shard boundaries exercise references into four independent file sequences.
    groups = {"data": 21, "meta/episodes": 27, f"videos/{FRONT}": 16, f"videos/{WRIST}": 33}
    chunks = {group: {} for group in groups}
    features = {}
    episodes = []
    offset = 0
    for i, identifier in enumerate(ids):
        n = length or 3 + identifier % 4
        ix = np.arange(n)
        frames = {
            "action": np.tile(np.arange(8, dtype="float32"), (n, 1)) + np.float32(identifier),
            "observation.state": np.tile(np.arange(9, dtype="float32"), (n, 1)) + np.float32(identifier / 10),
            "object_position.blue_cup": np.tile([8.825 + (i % 4) * 0.05, 6.405, 1.0], (n, 1)).astype("float32"),
            "object_position.pink_cup": np.tile([9.12, 6.55, 1.0], (n, 1)).astype("float32"),
            "lighting.rect_light": np.tile([4500 + identifier, 5100], (n, 1)).astype("float32"),
            "object_color.blue_cup": np.tile([0.2, 0.4, 0.9], (n, 1)).astype("float32"),
            "object_color.pink_cup": np.tile([1.0, 0.08, 0.6], (n, 1)).astype("float32"),
            "timestamp": (ix / 60).astype("float32"),
            "frame_index": ix,
            "episode_index": np.full(n, i),
            "index": ix + offset,
            "task_index": (ix + i) % len(tasks),
        }
        frames["action"][:, 0] += ix / 10
        frames["action"][:, -1] = np.where(ix % 2, 1, -1)
        for name, arr in frames.items():
            features[name] = {"dtype": str(arr.dtype), "shape": list(arr.shape[1:]) or [1], "names": None}
        stats = compute_episode_stats(frames, features)
        row = {
            "episode_index": i,
            "length": n,
            "tasks": [tasks[j] for j in np.unique(frames["task_index"])],
            "dataset_from_index": offset,
            "dataset_to_index": offset + n,
            "fixture_id": identifier,
        }
        for group, limit in groups.items():
            shard = divmod(i // limit, 2)
            row[group + "/chunk_index"], row[group + "/file_index"] = shard
            items = chunks[group].setdefault(shard, [])
            if group == "data":
                items.append(
                    pa.table(
                        {
                            name: pa.array(arr.tolist(), type=pa.list_(pa.float32(), arr.shape[1]))
                            if arr.ndim == 2
                            else pa.array(arr)
                            for name, arr in frames.items()
                        }
                    )
                )
            elif group == "meta/episodes":
                items.append(row)
            else:
                key = group.removeprefix("videos/")
                features[key] = {
                    "dtype": "video",
                    "shape": [H, W, 3],
                    "names": ["height", "width", "channels"],
                    "info": {"video.codec": "h264", "video.fps": 60},
                }
                row[group + "/from_timestamp"] = len(items) / 60
                levels = (20 + (100 if key == WRIST else 0) + (identifier * 3 + ix) % 90).tolist()
                items.extend(levels)
                row[group + "/to_timestamp"] = len(items) / 60
                channel = np.repeat(np.asarray(levels)[sample_indices(n), None] / 255.0, 3, axis=1)
                stats[key] = {
                    k: v if k == "count" else v.reshape(3, 1, 1)
                    for k, v in get_feature_stats(channel, 0, False).items()
                }
        row.update({f"stats/{k}": v.tolist() for k, v in flatten_dict(stats).items()})
        episodes.append(stats)
        offset += n
    for group, shards in chunks.items():
        for (chunk, file), items in shards.items():
            base = root / group / f"chunk-{chunk:03}" / f"file-{file:03}"
            base.parent.mkdir(parents=True, exist_ok=True)
            if group == "data":
                pq.write_table(pa.concat_tables(items), base.with_suffix(".parquet"))
            elif group == "meta/episodes":
                pq.write_table(pa.Table.from_pylist(items), base.with_suffix(".parquet"))
            else:
                encode(base.with_suffix(".mp4"), items)
    write_info(
        dict(
            codebase_version="v3.0",
            robot_type="franka_panda",
            fps=60,
            total_episodes=len(ids),
            total_frames=offset,
            total_tasks=len(tasks),
            features=features,
            splits={"train": f"0:{len(ids)}"},
            data_path=DEFAULT_DATA_PATH,
            video_path=DEFAULT_VIDEO_PATH,
            chunks_size=2,
            data_files_size_in_mb=100,
            video_files_size_in_mb=200,
        ),
        root,
    )
    pd.DataFrame({"task_index": range(len(tasks))}, index=tasks).to_parquet(root / "meta/tasks.parquet")
    write_stats(aggregate_stats(episodes), root)
    return root


@pytest.fixture(scope="module")
def sources(tmp_path_factory):
    root = tmp_path_factory.mktemp("synthetic")
    return synthetic(root / "E1", range(50), [TEXT]), synthetic(root / "add", range(50, 100), [COLOR, TEXT])


def hashes(path):
    return {
        str(p.relative_to(path)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in path.rglob("*")
        if p.is_file()
    }


def test_full_cli_merge(sources, tmp_path):
    e1, addition = sources
    before = [hashes(folder) for folder in sources]
    out = tmp_path / "combined"
    assert (
        main(
            [
                "merge",
                "--e1",
                str(e1),
                "--addition",
                str(addition),
                "--output",
                str(out),
                "--expected-addition",
                "50",
            ]
        )
        == 0
    )
    assert before == [hashes(folder) for folder in sources]
    manifest = json.loads((out / "merge_manifest.json").read_text())
    assert list(manifest) == ["e1", "addition", "trajectory_sha256", "output_sha256", "checks"]
    assert manifest["checks"] == {
        "episodes": 100,
        "frames": 450,
        "tasks": [TEXT, COLOR],
        "boundary_samples": 200,
        "action_horizon": 100,
        "coverage_positions": 200,
        "video_backend": "pyav",
    }
    assert manifest["e1"] == {
        "source": str(e1),
        "episodes": [0, 50],
        "frames": [0, 223],
        "sha256": before[0],
    }
    assert manifest["addition"]["episodes"] == [50, 100]
    assert manifest["addition"]["frames"] == [223, 450]
    for folder in sources:
        for path in (folder / "videos").rglob("*.mp4"):
            rel = str(path.relative_to(folder))
            target = out / (rel if folder == e1 else manifest["addition"]["shards"][rel])
            assert target.read_bytes() == path.read_bytes()
            assert not target.samefile(path)
    for group in ("data", "meta/episodes"):
        for path in (e1 / group).rglob("*.parquet"):
            assert path.read_bytes() == (out / path.relative_to(e1)).read_bytes()
    rows = [
        row for p in sorted((out / "meta/episodes").rglob("*.parquet")) for row in pq.read_table(p).to_pylist()
    ]
    assert [r["fixture_id"] for r in rows] == list(range(100))
    assert rows[50]["stats/episode_index/mean"] == [50.0]
    assert rows[50]["stats/index/min"] == [rows[49]["dataset_to_index"]]
    assert rows[50]["stats/task_index/mean"] == pytest.approx([0.6])
    assert rows[50][f"videos/{WRIST}/from_timestamp"] == 0
    ds = LeRobotDataset("local/combined", root=out, video_backend="pyav", download_videos=False)
    assert ds.num_episodes == 100 and ds.num_frames == 450
    for ep in (0, 49, 50, 51, 99):
        row = rows[ep]
        for j in range(row["length"]):
            sample = ds[row["dataset_from_index"] + j]
            assert sample["episode_index"].item() == ep
            assert sample["frame_index"].item() == j
            assert sample["task"] == (TEXT if ep < 50 or (j + ep - 50) % 2 else COLOR)
            assert sample["action"][0].item() == pytest.approx(ep + j / 10)
            assert sample["action"][7].item() == (1 if j % 2 else -1)
            assert sample[FRONT].mean().item() * 255 == pytest.approx(20 + (ep * 3 + j) % 90, abs=3)
            assert sample[WRIST].mean().item() * 255 == pytest.approx(120 + (ep * 3 + j) % 90, abs=3)
    assert ds.meta.stats["index"]["max"].tolist() == [449]
    assert ds.meta.stats["episode_index"]["max"].tolist() == [99]
    assert ds.meta.stats["action"]["count"].tolist() == [450]
    assert ds.meta.stats[FRONT]["count"].tolist() == [450]

    # Independently compare all training actions, states and randomization fields.
    def columns(roots):
        return pa.concat_tables(
            [pq.read_table(p) for root in roots for p in sorted((root / "data").rglob("*.parquet"))]
        )

    original, result = columns(sources), columns([out])
    for col in original.column_names:
        if col not in ("episode_index", "index", "task_index"):
            assert result[col].equals(original[col])
    actions = np.array(original["action"].to_pylist())
    for stat in ("min", "max", "mean", "std"):
        np.testing.assert_allclose(ds.meta.stats["action"][stat], getattr(actions, stat)(axis=0), rtol=1e-6)
    assert check(out) == manifest["checks"]
    with pytest.raises(FileExistsError):
        merge(e1, addition, out)


def test_baseline_cli_merge(tmp_path):
    # A previous merge is a valid prefix. Its manifest stays with the source.
    first = synthetic(tmp_path / "first", range(2), [TEXT])
    second = synthetic(tmp_path / "second", range(2, 3), [TEXT])
    baseline = tmp_path / "prefix"
    merge_baseline(first, second, baseline, expected_baseline=2)
    prefix = json.loads((baseline / "merge_manifest.json").read_text())
    addition = synthetic(tmp_path / "add", range(3, 5), [COLOR, TEXT])
    before = hashes(baseline), hashes(addition)
    out = tmp_path / "combined"
    args = [
        "merge",
        "--baseline",
        str(baseline),
        "--expected-baseline",
        "3",
        "--addition",
        str(addition),
        "--expected-addition",
        "2",
        "--output",
        str(out),
    ]
    assert main(args) == 0
    assert before == (hashes(baseline), hashes(addition))
    manifest = json.loads((out / "merge_manifest.json").read_text())
    assert list(manifest) == ["baseline", "addition", "trajectory_sha256", "output_sha256", "checks"]
    assert manifest["baseline"] == {
        "source": str(baseline),
        "episodes": [0, 3],
        "frames": [0, 12],
        "sha256": prefix["output_sha256"],
    }
    assert manifest["addition"]["source"] == str(addition)
    assert manifest["addition"]["episodes"] == [3, 5]
    assert manifest["addition"]["frames"] == [12, 21]
    assert manifest["addition"]["sha256"] == before[1]
    output_hashes = hashes(out)
    del output_hashes["merge_manifest.json"]
    assert manifest["output_sha256"] == output_hashes
    for name, digest in before[0].items():
        if name.startswith(("data/", "meta/episodes/", "videos/")):
            assert output_hashes[name] == digest
    for name, dest in manifest["addition"]["shards"].items():
        if name.startswith("videos/"):
            assert output_hashes[dest] == before[1][name]
    assert len(manifest["trajectory_sha256"]) == 5
    assert manifest["trajectory_sha256"][:3] == prefix["trajectory_sha256"]
    assert check(out) == manifest["checks"]
    assert manifest["checks"] == {
        "episodes": 5,
        "frames": 21,
        "tasks": [TEXT, COLOR],
        "boundary_samples": 10,
        "action_horizon": 100,
        "coverage_positions": 10,
        "video_backend": "pyav",
    }


@pytest.mark.parametrize(
    "options",
    [
        ["--baseline", "prefix"],
        ["--baseline", "prefix", "--expected-baseline", "0"],
        ["--baseline", "prefix", "--expected-baseline", "-1"],
        ["--baseline", "prefix", "--expected-baseline", "2.5"],
        ["--e1", "prefix", "--expected-baseline", "3"],
        ["--e1", "prefix", "--baseline", "other", "--expected-baseline", "3"],
        ["--expected-baseline", "3"],
    ],
)
def test_rejects_invalid_baseline_options(options, tmp_path, capsys):
    out = tmp_path / "combined"
    with pytest.raises(SystemExit) as exc:
        main(["merge", *options, "--addition", "add", "--output", str(out)])
    assert exc.value.code == 2
    assert "baseline" in capsys.readouterr().err.splitlines()[-1]
    assert not out.exists()


def test_baseline_checks_both_counts(tmp_path, capsys):
    baseline = synthetic(tmp_path / "prefix", range(3), [TEXT])
    addition = synthetic(tmp_path / "add", range(3, 5), [TEXT])
    out = tmp_path / "combined"
    args = ["merge", "--baseline", str(baseline), "--addition", str(addition), "--output", str(out)]
    assert main([*args, "--expected-baseline", "100"]) == 1
    assert "Baseline must have exactly 100 episodes, got 3" in capsys.readouterr().err
    assert main([*args, "--expected-baseline", "3", "--expected-addition", "50"]) == 1
    assert "Expected 50 addition episodes" in capsys.readouterr().err
    assert not out.exists()


def test_refuses_overlap_and_wrong_counts(sources, tmp_path):
    e1, addition = sources
    out = tmp_path / "combined"
    alias = tmp_path / "alias"
    alias.symlink_to(e1)
    with pytest.raises(ValueError, match="distinct datasets"):
        merge(e1, alias, out)
    with pytest.raises(ValueError, match="outside both"):
        merge(e1, addition, addition / "result")
    duplicate = synthetic(tmp_path / "overlap", range(4, 6), [TEXT])
    with pytest.raises(ValueError, match="duplicate trajectories"):
        merge(e1, duplicate, out)
    with pytest.raises(ValueError, match="exactly 50"):
        merge(duplicate, e1, out)
    with pytest.raises(ValueError, match="Expected 49"):
        merge(e1, addition, out, 49)
    assert not out.exists()


@pytest.mark.parametrize(
    "problem,reason",
    [
        ("stats", "Global action/mean"),
        ("frames", "Bad frame_index"),
        ("episodes", "Invalid episode boundary"),
        ("timing", "Invalid observation.images.front boundaries"),
        ("missing_video", "Missing or unreferenced"),
        ("tasks", "Task text mismatch"),
        ("schema", "feature schemas"),
        ("offset", "Non-contiguous frame index"),
        ("shape", "Invalid statistic shape"),
        ("image_count", "Invalid count"),
        ("episode_stats", "Incorrect mean"),
    ],
)
def test_invalid_additions_cannot_publish(sources, tmp_path, problem, reason):
    e1, addition = sources
    broken = tmp_path / "broken"
    shutil.copytree(addition, broken)
    if problem in ("stats", "schema"):
        path = broken / "meta" / ("stats.json" if problem == "stats" else "info.json")
        content = json.loads(path.read_text())
        if problem == "stats":
            content["action"]["mean"][0] += 1
        else:
            content["features"]["action"]["names"] = ["wrong"] * 8
        path.write_text(json.dumps(content))
    elif problem == "missing_video":
        next((broken / f"videos/{FRONT}").rglob("*.mp4")).unlink()
    else:
        group = "data" if problem in ("frames", "offset") else "meta/episodes"
        file = broken / group / "chunk-000/file-000.parquet"
        table = pq.read_table(file)
        rows = table.to_pylist()
        key, value = {
            "frames": ("frame_index", 1),
            "offset": ("index", 1),
            "episodes": ("dataset_to_index", 1),
            "timing": (f"videos/{FRONT}/from_timestamp", 0.1),
            "tasks": ("tasks", [TEXT]),
            "shape": ("stats/action/mean", [0.0]),
            "image_count": (f"stats/{FRONT}/count", [999]),
            "episode_stats": ("stats/action/mean", [0.0] * 8),
        }[problem]
        rows[0][key] = value
        pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), file)
    out = tmp_path / "combined"
    with pytest.raises(ValueError, match=reason):
        merge(e1, broken, out)
    assert not out.exists()


def test_failure_during_final_check_is_atomic(sources, tmp_path, monkeypatch):
    def fail(_):
        raise RuntimeError("injected validation failure")

    monkeypatch.setattr("scripts.cup_merge.merge.sample_and_ingest", fail)
    before = [hashes(p) for p in sources]
    with pytest.raises(RuntimeError, match="injected"):
        merge(*sources, tmp_path / "failed")
    assert not list(tmp_path.iterdir())
    assert before == [hashes(p) for p in sources]


def test_source_mutation_prevents_publish(sources, tmp_path, monkeypatch):
    changing = shutil.copytree(sources[1], tmp_path / "recording")

    def late_write(_):
        (changing / "data/chunk-000/file-002.parquet").write_bytes(b"new shard")

    monkeypatch.setattr("scripts.cup_merge.merge.sample_and_ingest", late_write)
    with pytest.raises(ValueError, match="Source changed"):
        merge(sources[0], changing, tmp_path / "result")
    assert list(tmp_path.iterdir()) == [changing]


def test_any_size_addition_with_unchanged_task_ids(sources, tmp_path):
    # Match the real pilot's 595-frame episodes, including full 100-step chunks.
    small = synthetic(tmp_path / "small", range(200, 203), [TEXT], length=595)
    out = tmp_path / "result"
    checks = merge(sources[0], small, out, 3)
    assert checks["episodes"] == 53
    assert checks["frames"] == 223 + 3 * 595
    assert checks["tasks"] == [TEXT]
    assert checks["coverage_positions"] == 106
    stats = json.loads((out / "meta/stats.json").read_text())
    assert stats[WRIST]["count"] == [223 + 3 * 120]
    assert stats["observation.state"]["count"] == [223 + 3 * 595]
    # Any later rewrite of the file, even without changing its JSON content, breaks provenance.
    with (out / "meta/info.json").open("a") as f:
        f.write("\n")
    with pytest.raises(ValueError, match="files changed"):
        check(out)
