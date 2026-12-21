"""P2-3/P2-4 (handoff §3.2 steps 3-4): build the 50-episode cup_v78_c2_act dataset from the batch datasets and
verify it against the batch originals. Batch datasets are never modified.

usage (workspace root, project venv):
  physical-ai26-course-project/.venv/bin/python -I offline-checks/p2_collect_merge.py build <staging_dir>
  physical-ai26-course-project/.venv/bin/python -I offline-checks/p2_collect_merge.py verify
  physical-ai26-course-project/.venv/bin/python -I offline-checks/p2_collect_merge.py test <trial_root> <staging_dir>

build   reads experiment_records/p2_collect_selection.json (p2_collect_select.py). For each batch in order, a batch
        with unselected episodes (surplus or duplicate starts) is first trimmed into <staging_dir> with LeRobot
        delete_episodes, which decodes and re-encodes that batch's video files (AV1, the recorder's codec); a batch
        used whole is not touched. The parts are then concatenated with LeRobot merge_datasets (video files are
        concatenated, not re-encoded) into datasets/local/cup_v78_c2_act (refuses to overwrite).
verify  checks the merged dataset against the original batch episodes, episode by episode:
          info: total episodes/frames, fps 60, codebase v3.0, features identical to cup_v5_eval
          episodes meta: episode_index 0..N-1, lengths = source lengths, dataset_from/to contiguous,
                         video from/to timestamps span length/fps inside the video files
          data: index 0..total-1, episode_index, frame_index 0..len-1, timestamp = frame_index/fps,
                action, observation.state, object positions, lighting and colors identical to the source frames
          video: first, middle and last frame of every episode decoded from merged and source; untouched batches must
                 be pixel-identical (all batches, since nothing is re-encoded)
          stats: stats.json mean/std/min/max of action and state, mean/min/max of object positions, recomputed from
                 the data (object position std only reported: float32 recorder stats, also off in cup_v5_eval)
        writes experiment_records/p2_collect_verify.json
test    the same build + verify on the E53 temporary trial datasets (p2_act_seed505 whole + p2_act_seed606 episodes
        0-4) inside <staging_dir>, to check the procedure before the formal data exist.
"""
import json
import math
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

WS = Path(__file__).resolve().parent.parent
DS = WS / 'physical-ai26-course-project' / 'datasets' / 'local'
NAME = 'cup_v78_c2_act'
TAB = ['action', 'observation.state', 'object_position.blue_cup', 'object_position.pink_cup', 'lighting.rect_light',
       'object_color.blue_cup', 'object_color.pink_cup']
CAMS = ['observation.images.front', 'observation.images.wrist']


def open_ds(root, name):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    return LeRobotDataset(f'local/{name}', root=str(Path(root) / name))


def remux_keep(input_path, output_path, episodes_to_keep, fps, vcodec=None, pix_fmt=None):
    """Lossless replacement for LeRobot's _keep_episodes_from_video_with_av: copies the compressed packets of the
    kept frame ranges [start, end) and renumbers their timestamps; nothing is decoded or re-encoded. Requires what
    the recorder's videos have (checked): presentation order = decode order (pts == dts) and a key frame at the
    start of every kept range (each episode is encoded separately). vcodec / pix_fmt are ignored (no encoding)."""
    import av
    from fractions import Fraction
    inp = av.open(str(input_path))
    vin = inp.streams.video[0]
    tb = vin.time_base
    step = Fraction(1, int(fps)) / tb
    if step.denominator != 1:
        raise ValueError(f'{input_path}: time base {tb} is not a multiple of 1/{fps}')
    step = int(step)
    out = av.open(str(output_path), 'w', format='mp4')
    vout = out.add_stream_from_template(vin, opaque=True)   # copy codec parameters, no encoder needed
    vout.time_base = tb
    ranges = sorted(episodes_to_keep)
    new_index, first_of_range, written = 0, {start: None for start, _ in ranges}, 0
    for pkt in inp.demux(vin):
        if pkt.pts is None:
            continue
        if pkt.dts != pkt.pts:
            raise ValueError(f'{input_path}: reordered packets, remux not safe')
        frame = int(pkt.pts) // step
        hit = next(((a, b) for a, b in ranges if a <= frame < b), None)
        if hit is None:
            continue
        if first_of_range[hit[0]] is None:
            if frame != hit[0] or not pkt.is_keyframe:
                raise ValueError(f'{input_path}: kept range {hit} does not start on a key frame')
            first_of_range[hit[0]] = frame
        new = sum(b - a for a, b in ranges if b <= hit[0]) + (frame - hit[0])
        if new != new_index:
            raise ValueError(f'{input_path}: missing packet before frame {frame}')
        pkt.stream = vout
        pkt.time_base = tb            # pts below are in the input time base; mux rescales to the output stream's
        pkt.pts = pkt.dts = new * step
        out.mux(pkt)
        new_index += 1
        written += 1
    out.close()
    inp.close()
    if written != sum(b - a for a, b in ranges):
        raise ValueError(f'{output_path}: wrote {written} packets, expected {sum(b - a for a, b in ranges)}')


def build(parts, root, staging, out_root, out_name):
    """parts: [(batch_name, [episode indices to keep in order])]."""
    import lerobot.datasets.dataset_tools as dataset_tools
    from lerobot.datasets.dataset_tools import delete_episodes, merge_datasets
    dataset_tools._keep_episodes_from_video_with_av = remux_keep      # lossless trim, see remux_keep
    out = Path(out_root) / out_name
    if out.exists():
        raise SystemExit(f'refusing to overwrite {out}')
    staging = Path(staging)
    staging.mkdir(parents=True, exist_ok=True)
    built, plan = [], []
    for name, keep in parts:
        src = open_ds(root, name)
        n = src.meta.total_episodes
        if keep != sorted(keep) or not set(keep) <= set(range(n)):
            raise SystemExit(f'{name}: bad keep list {keep}')
        drop = [e for e in range(n) if e not in keep]
        if drop:
            tdir = staging / f'{name}_trim'
            if tdir.exists():
                shutil.rmtree(tdir)
            ds = delete_episodes(src, drop, output_dir=str(tdir), repo_id=f'local/{name}_trim')
            plan.append(dict(batch=name, source_episodes=n, kept=keep, dropped=drop, reencoded=False, trimmed_by='packet copy', part=str(tdir)))
        else:
            ds = src
            plan.append(dict(batch=name, source_episodes=n, kept=keep, dropped=[], reencoded=False, part=str(Path(root) / name)))
        built.append(ds)
    merge_datasets(built, f'local/{out_name}', output_dir=str(out))
    with open(out.parent / f'{out_name}.build.json', 'w') as f:
        json.dump(dict(parts=plan, output=str(out)), f, indent=1)
    return plan


def table(root):
    files = sorted((Path(root) / 'data').rglob('*.parquet'))
    return {c: np.concatenate([np.asarray(pq.read_table(f, columns=[c]).column(0).to_pylist()) for f in files])
            for c in TAB + ['timestamp', 'frame_index', 'episode_index', 'index', 'task_index']}


def episodes_meta(root):
    files = sorted((Path(root) / 'meta' / 'episodes').rglob('*.parquet'))
    rows = []
    for f in files:
        t = pq.read_table(f).to_pylist()
        rows += [{k: v for k, v in r.items() if not k.startswith('stats/')} for r in t]
    return sorted(rows, key=lambda r: r['episode_index'])


def psnr(a, b):
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return math.inf if mse == 0 else 10 * math.log10(1.0 / mse)


def verify(parts, root, out_root, out_name, reencoded, ref_info=None):
    problems = []
    out = Path(out_root) / out_name
    info = json.load(open(out / 'meta' / 'info.json'))
    fps = info['fps']
    src_eps = []                                       # (batch, source episode index)
    for name, keep in parts:
        src_eps += [(name, e) for e in keep]
    N = len(src_eps)
    src_meta = {name: episodes_meta(Path(root) / name) for name, _ in parts}
    src_tab = {name: table(Path(root) / name) for name, _ in parts}
    lengths = [src_meta[b][e]['length'] for b, e in src_eps]
    if info['total_episodes'] != N or info['total_frames'] != sum(lengths):
        problems.append(f'info totals {info["total_episodes"]}/{info["total_frames"]} vs {N}/{sum(lengths)}')
    if fps != 60 or info.get('codebase_version') != 'v3.0':
        problems.append(f'fps {fps} codebase {info.get("codebase_version")}')
    if ref_info is not None:
        a = {k: (v.get('dtype'), v.get('shape'), v.get('names')) for k, v in info['features'].items()}
        b = {k: (v.get('dtype'), v.get('shape'), v.get('names')) for k, v in ref_info['features'].items()}
        if a != b:
            problems.append(f'features differ from reference: {sorted(set(a.items()) ^ set(b.items()), key=str)[:6]}')
    em = episodes_meta(out)
    if [r['episode_index'] for r in em] != list(range(N)):
        problems.append('episode_index in meta not 0..N-1')
    if [r['length'] for r in em] != lengths:
        problems.append('episode lengths differ from sources')
    pos = 0
    for r in em:
        if (r['dataset_from_index'], r['dataset_to_index']) != (pos, pos + r['length']):
            problems.append(f'episode {r["episode_index"]}: dataset_from/to {r["dataset_from_index"]},{r["dataset_to_index"]}')
        pos += r['length']
        for cam in CAMS:
            span = r[f'videos/{cam}/to_timestamp'] - r[f'videos/{cam}/from_timestamp']
            if abs(span - r['length'] / fps) > 0.5 / fps:
                problems.append(f'episode {r["episode_index"]} {cam}: video span {span:.4f} s vs {r["length"] / fps:.4f}')
    tab = table(out)
    total = int(sum(lengths))
    if len(tab['index']) != total or not np.array_equal(tab['index'], np.arange(total)):
        problems.append('data index not 0..total-1')
    pos = 0
    max_ts = 0.0
    for i, (b, e) in enumerate(src_eps):
        n = lengths[i]
        sl = slice(pos, pos + n)
        sm = src_meta[b][e]
        ss = slice(sm['dataset_from_index'], sm['dataset_to_index'])
        if not np.array_equal(tab['episode_index'][sl], np.full(n, i)):
            problems.append(f'episode {i}: episode_index column')
        if not np.array_equal(tab['frame_index'][sl], np.arange(n)):
            problems.append(f'episode {i}: frame_index')
        dt = np.abs(tab['timestamp'][sl] - np.arange(n) / fps)
        max_ts = max(max_ts, float(dt.max()))
        for c in TAB:
            if not np.array_equal(tab[c][sl], src_tab[b][c][ss]):
                problems.append(f'episode {i} ({b}/{e}): {c} differs from source')
        pos += n
    if max_ts > 1e-4:
        problems.append(f'timestamp off frame_index/fps by {max_ts}')
    stats = json.load(open(out / 'meta' / 'stats.json'))
    stat_err = {}
    for c in ['action', 'observation.state', 'object_position.blue_cup', 'object_position.pink_cup']:
        x = tab[c].astype(np.float64)
        for k, v in (('mean', x.mean(0)), ('std', x.std(0)), ('min', x.min(0)), ('max', x.max(0))):
            err = float(np.max(np.abs(np.asarray(stats[c][k]) - v)))
            stat_err[f'{c}/{k}'] = err
            # object_position std: the recorder's float32 per-episode variance of ~6-9 m coordinates is already off by
            # up to ~5e-3 m in every source dataset (cup_v5_eval included); reported, not tested
            if c.startswith('object_position') and k == 'std':
                continue
            if err > 1e-4 * max(1.0, float(np.max(np.abs(v)))):
                problems.append(f'stats {c}/{k} off by {err}')
    for cam in CAMS:
        if cam not in stats or not all(0 <= float(np.min(stats[cam][k])) and float(np.max(stats[cam][k])) <= 1
                                       for k in ('mean', 'min', 'max')):
            problems.append(f'stats {cam} missing or outside [0, 1]')
    import av
    packets = {}
    for cam in CAMS:
        files = {}
        for r in em:
            key = (r[f'videos/{cam}/chunk_index'], r[f'videos/{cam}/file_index'])
            files[key] = files.get(key, 0) + r['length']
        for (ci, fi), n in files.items():
            path = out / 'videos' / cam / f'chunk-{ci:03d}' / f'file-{fi:03d}.mp4'
            with av.open(str(path)) as c:
                got = sum(1 for p in c.demux(c.streams.video[0]) if p.pts is not None)
            packets[f'{cam}/{ci}/{fi}'] = (got, n)
            if got != n:
                problems.append(f'{path.name} {cam}: {got} video frames, episodes need {n}')
    merged = open_ds(out_root, out_name)
    srcs = {name: open_ds(root, name) for name, _ in parts}
    video = []
    pos = 0
    for i, (b, e) in enumerate(src_eps):
        n = lengths[i]
        sm = src_meta[b][e]
        for k in sorted({0, n // 2, n - 1}):
            m_item, s_item = merged[pos + k], srcs[b][sm['dataset_from_index'] + k]
            if int(m_item['frame_index']) != k or int(m_item['episode_index']) != i:
                problems.append(f'episode {i} frame {k}: merged item index mismatch')
            for cam in CAMS:
                a, s = m_item[cam].numpy(), s_item[cam].numpy()
                d = float(np.max(np.abs(a - s)))
                p = psnr(a, s)
                video.append(dict(episode=i, batch=b, frame=k, cam=cam, max_abs=round(d, 5), psnr=None if math.isinf(p) else round(p, 2)))
                if b not in reencoded and d != 0:
                    problems.append(f'episode {i} {cam} frame {k}: untouched batch frame differs ({d})')
        pos += n
    re_rows = [v for v in video if v['batch'] in reencoded]
    return dict(episodes=N, frames=total, fps=fps, problems=problems, max_timestamp_error=max_ts, video_packets=packets,
                stats_max_abs_error={k: v for k, v in stat_err.items()}, video_checked=len(video),
                untouched_identical=all(v['max_abs'] == 0 for v in video if v['batch'] not in reencoded),
                reencoded_psnr_min=min((v['psnr'] for v in re_rows if v['psnr'] is not None), default=None),
                reencoded_max_abs=max((v['max_abs'] for v in re_rows), default=None),
                sources=[f'{b}/{e}' for b, e in src_eps])


def formal_parts():
    sel = json.load(open(WS / 'experiment_records' / 'p2_collect_selection.json'))
    if not sel['complete']:
        raise SystemExit(f'selection has {sel["selected"]} of {sel["target"]}; stop')
    parts = []
    for b in sel['batches']:
        if b.get('ran') and b['selected']:
            keep = [x['batch_episode'] for x in sel['episodes'] if x['batch'] == b['batch']]
            parts.append((f'{NAME}_{b["batch"]}', keep))
    return parts


def main():
    mode = sys.argv[1]
    ref_info = json.load(open(DS / 'cup_v5_eval' / 'meta' / 'info.json'))
    if mode == 'test':
        root, staging = Path(sys.argv[2]), Path(sys.argv[3])
        parts = [('p2_act_seed505', [0, 1, 2]), ('p2_act_seed606', [0, 1, 2, 3, 4])]
        plan = build(parts, root, staging, staging, 'merge_test')
        res = verify(parts, root, staging, 'merge_test', {p['batch'] for p in plan if p['reencoded']}, ref_info)
        print(json.dumps({k: v for k, v in res.items() if k != 'sources'}, indent=1))
        return
    parts = formal_parts()
    if mode == 'build':
        plan = build(parts, DS, Path(sys.argv[2]), DS, NAME)
        print(json.dumps(plan, indent=1))
    elif mode == 'verify':
        plan = json.load(open(DS / f'{NAME}.build.json'))['parts']
        res = verify(parts, DS, DS, NAME, {p['batch'] for p in plan if p['reencoded']}, ref_info)
        res['build'] = plan
        with open(WS / 'experiment_records' / 'p2_collect_verify.json', 'w') as f:
            json.dump(res, f, indent=1)
        print(json.dumps({k: v for k, v in res.items() if k not in ('sources', 'build')}, indent=1))


if __name__ == '__main__':
    main()
