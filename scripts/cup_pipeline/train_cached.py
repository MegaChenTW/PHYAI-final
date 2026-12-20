"""Run the local ACT wrapper with a validated, in-process PyAV RGB cache for Linux.

Only video reads and lookups of action rows are cached. LeRobot owns sampling,
index clipping, padding, image conversion, normalization, optimization and checkpoints.
"""

import os
import runpy
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import MethodType

import av
import numpy as np
import torch


def _read_video(self, query_timestamps, ep_idx):
    first, end = self._cup_bounds[ep_idx]
    out = {}
    for key, ts in query_timestamps.items():
        local = np.rint(np.asarray(ts) * self.fps).astype(int)
        if (
            (np.abs(local / self.fps - np.array(ts)) > self.tolerance_s).any()
            or (local < 0).any()
            or (first + local >= end).any()
        ):
            raise ValueError((key, ep_idx, ts))
        data = (
            self._cup_rgb[key][first + local[0]]
            if len(local) == 1
            else self._cup_rgb[key][first + local]
        )
        out[key] = torch.from_numpy(data).movedim(-1, -3).float() / 255
    return out


def _read_action(self, indices):
    return {"action": self._cup_actions[indices["action"]]}


def cache(ds):
    if (
        ds.episodes is not None
        or ds.image_transforms
        or set(ds.delta_indices) != {"action"}
    ):
        raise ValueError(
            "Expected all episodes, no augmentations, ACT action timestamps only"
        )
    n = ds.num_frames
    available = (
        int(
            next(
                s
                for s in Path("/proc/meminfo").read_text().splitlines()
                if s.startswith("MemAvailable:")
            ).split()[1]
        )
        * 1024
    )
    size = n * 480 * 640 * 3 * len(ds.meta.video_keys)
    if size > available * 0.6:
        raise MemoryError("Insufficient memory for local cache, use uncached wrapper")
    print(f"Validating {n} frames in {size / 2**30:.2f} GiB of camera data", flush=True)
    episodes = list(ds.meta.episodes)
    bounds = [
        (int(e["dataset_from_index"]), int(e["dataset_to_index"])) for e in episodes
    ]
    if (
        bounds[0][0] != 0
        or bounds[-1][1] != n
        or any(a[1] != b[0] for a, b in zip(bounds, bounds[1:]))
    ):
        raise ValueError("Discontinuous episodes")

    def decode(key):
        arr = np.empty((n, 480, 640, 3), dtype=np.uint8)
        files = {}
        for i, (start, end) in enumerate(bounds):
            file = ds.root / ds.meta.get_video_file_path(i, key)
            chunks = files.setdefault(file, [])
            off = episodes[i][f"videos/{key}/from_timestamp"] * ds.fps
            if abs(round(off) - off) > 0.1:
                raise ValueError(f"Invalid video offset {off}")
            chunks.append((int(round(off)), start, end))
        for file, chunks in files.items():
            indices = {}
            for off, start, end in chunks:
                for j in range(end - start):
                    indices[off + j] = start + j
            if len(indices) != sum(end - start for _, start, end in chunks):
                raise ValueError("Overlapping video offsets")
            with av.open(str(file)) as reader:
                reader.streams.video[0].thread_count = 4
                for frame in reader.decode(video=0):
                    pos = frame.time * ds.fps
                    if abs(round(pos) - pos) > 0.1:
                        raise ValueError(f"Invalid frame timestamp {file} {pos}")
                    idx = indices.pop(round(pos), None)
                    if idx is not None:
                        arr[idx] = frame.to_ndarray(format="rgb24")
            if indices:
                raise ValueError(f"Missing video frames in {file}: {len(indices)}")
        return key, arr

    with ThreadPoolExecutor(max_workers=2) as pool:
        ds._cup_rgb = dict(pool.map(decode, ds.meta.video_keys))
    ds._cup_bounds = bounds
    ds._cup_actions = torch.from_numpy(
        np.stack(ds.hf_dataset.with_format("numpy")["action"])
    )
    examples = sorted(set([0, n // 2, n - 1, bounds[0][1] - 1, bounds[-1][0]]))
    reference = [ds[i] for i in examples]
    ds._query_videos = MethodType(_read_video, ds)
    ds._query_hf_dataset = MethodType(_read_action, ds)
    for i, sample in zip(examples, reference, strict=True):
        new = ds[i]
        for key in [
            *ds.meta.video_keys,
            "action",
            "action_is_pad",
            "observation.state",
        ]:
            torch.testing.assert_close(new[key], sample[key], rtol=0, atol=0)
    print(f"Cache matched LeRobot PyAV exactly at {examples}", flush=True)
    return ds


if __name__ == "__main__":
    os.environ.update(HF_HUB_OFFLINE="1", WANDB_MODE="disabled")
    from lerobot.scripts import lerobot_train

    original = lerobot_train.make_dataset
    lerobot_train.make_dataset = lambda cfg: cache(original(cfg))
    train = Path(__file__).resolve().parents[1] / "cup_act" / "train.py"
    sys.path.insert(0, str(train.parent))
    runpy.run_path(str(train), run_name="__main__")
