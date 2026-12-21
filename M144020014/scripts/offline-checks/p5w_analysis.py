"""Summarise fully matched W runs. Distances are mm, heights relative to blue cup."""
from collections import Counter
from statistics import median
import json
import math
import subprocess
import tempfile
from pathlib import Path
from PIL import Image
from p5_check import WS, REPO, p15, paired, match

def approach(attempt):
    event = next((e for e in attempt['events'] if e['event']=='close'), None)
    metrics = dict(close_step=None, close_z=None, close_xy=None, h200=None, high_close=None)
    if event is None:
        return metrics
    t = event['step']
    for step, hand, blue, *_ in attempt['trace_full'][:t]:
        dz = round(1000*(hand[2]-blue[2]), 2)
        xy = round(1000*math.dist(hand[:2], blue[:2]), 3)
        if dz <= 200 and metrics['h200'] is None:
            metrics['h200'] = xy
    assert step == t and hand == event['hand'] and blue == event['blue']
    metrics.update(close_step=t, close_z=dz, close_xy=xy, high_close=dz>100)
    return metrics

def rate(rows):
    n = len(rows)
    s = sum(r['status']=='succeeded' for r in rows)
    return dict(n=n, successes=s, wilson95=p15.wilson95(s,n))

def summarise(rows):
    aligned_fail = [r for r in rows if r['exclusive']=='aligned, failed']
    metrics = {}
    for k in ['h200','close_z','close_xy','close_step']:
        values = [r[k] for r in rows if r[k] is not None]
        metrics[k] = dict(n=len(values), median=median(values) if values else None)
    return dict(overall=rate(rows), classes=Counter(r['exclusive'] for r in rows),
                events={k:sum(r[k] is not None for r in rows) for k in ('lift','A','D','Z','R')},
                after_alignment=rate([r for r in rows if r['A']]),
                after_lift=rate([r for r in rows if r['lift']]),
                high_close=sum(r['high_close'] is True for r in rows),
                high_close_lift=sum(r['high_close'] is True and bool(r['lift']) for r in rows),
                approach=metrics,
                descent_failures={str(thr):Counter(r['D_class_3_5_7'][j] for r in aligned_fail)
                                  for j,thr in enumerate((3,5,7))},
                breakdown={k:{str(v):rate([r for r in rows if r[k] is v]) for v in (True,False,None)}
                           for k in ('in_distribution','pair_seen_own')})

def verify_images(folder, rows):
    expected = {f"ep{r['ep']:02d}_{tick:04d}.jpg" for r in rows for tick in range(1,r['steps'],100)}
    actual = {f.name for f in folder.glob('*.jpg')}
    assert actual == expected, (folder, sorted(actual ^ expected)[:10])
    for path in actual:
        with Image.open(folder/path) as im:
            assert im.size == (1280,480) and im.mode=='RGB'
            im.load()
    return len(actual)

def analyse(runs, seed, verify=False):
    base = REPO/'outputs/p5/w'
    dest = WS/'experiment_records/p5/analysis_w'
    result = dict(seed=seed, models={}, comparisons={})
    rows = []
    for model, (tracks, group) in runs.items():
        folder = base/model
        subprocess.run(['sha256sum','--quiet','-c','evaluator_sha256.txt'], cwd=folder, check=True)
        subprocess.run(['sha256sum','--quiet','-c','../sha256_after.txt'], cwd=folder/'pretrained_model', check=True)
        attempts = [x for x in p15.jl(folder/'diag.jsonl') if x['type']=='attempt']
        for r, a in zip(group, attempts, strict=True):
            assert r['ep']==a['attempt']
            assert r['status']=='succeeded' or r['steps']==1200
            r.update(approach(a))
        stats = summarise(group)
        stats['frames'] = verify_images(folder/'shots', group)
        stats['official'] = json.loads((folder/'compare/compare.json').read_text())['comparisons'][0]['rollout']
        assert (REPO/'outputs/rollout'/(stats['official']+'.jsonl')).read_bytes()==(folder/'official.jsonl').read_bytes()
        result['models'][model] = stats
        rows.extend(group)
    lift_rows = [dict(r,status='succeeded' if r['lift'] else 'failed') for r in rows]
    for a,b in [('weighted','hybrid'),('weighted','v5'),('hybrid','v5')]:
        eps = match(runs[a][0], runs[b][0])
        assert eps==list(range(50)), (a,b,eps)
        key = a+'_vs_'+b
        result['comparisons'][key] = dict(success=paired(rows,a,b,eps), lift=paired(lift_rows,a,b,eps))
        print(key, result['comparisons'][key])
    assert len(rows)==150
    data = json.dumps(result,indent=2,allow_nan=False)
    if verify:
        assert (dest/'summary.json').read_text()==data+'\n'
        with tempfile.TemporaryDirectory() as tmp:
            csv = Path(tmp)/'episodes.csv'
            p15.write_rows(str(csv),rows)
            assert csv.read_bytes()==(dest/'episodes.csv').read_bytes()
        print('PASS: identical summary and all 150 episode rows')
        return
    dest.mkdir(exist_ok=False)
    p15.write_rows(str(dest/'episodes.csv'),rows)
    (dest/'summary.json').write_text(data+'\n')
