"""P4 (LOCAL_EVAL_HANDOFF.md §4, handoff §3.4): check and analyse the formal paired evaluation written by run-p4.sh.
Reads existing files only; no simulator.

usage (workspace root): physical-ai26-course-project/.venv/bin/python -I offline-checks/p4_check.py [--selftest]
Inputs   physical-ai26-course-project/outputs/p4/{v3,v5,v78}/{official.jsonl, diag.jsonl, rollout.log, sha256_*.txt,
         compare/compare.json}
Outputs  experiment_records/p4/p4_episodes.csv (150 rows), p4_summary.json
--selftest  runs the same pipeline on the P3-C (V7.8-C2) and P1 round-1 (V5) seed-42 runs, 5 episodes, no V3, and
            writes to experiment_records/p4_selftest/ only (checks the code; these are not P4 results).

Score    official JSONL only: success = official status 'succeeded' (|dx|, |dy| <= 20 mm and blue 80-100 mm above
         pink at the same step; it can happen before the gripper opens). Timeout = failure.
Checks   per model as p3c_check.validate (header, argv: seed 20261217, 50 rounds, h100, policy, checkpoint path
         outputs/p4/<model>/pretrained_model, no TE; episodes 0..49 in official and diag; outcome agreement; complete
         traces; '[diag] attach failed' count; working-copy hashes); source hashes unchanged; all models same
         scenario per episode (cups, lighting, instruction) -> matched set.
Per model successes / n, Wilson 95 %, lift / A / X / B / D / Z / R counts and the exclusive classes of P1.5,
         coverage: a cup is covered when its start is inside its area and its cell holds >= 2 training episodes of the
         model's own store (course rule); in-distribution = both cups covered; seen / unseen ordered cell pair.
Main     V5 vs V7.8-C2 on matched episodes: both / only V7.8-C2 / only V5 / neither, difference
         (only V7.8-C2 - only V5) / matched, two-sided exact McNemar on the discordant pairs. "Supports improvement" only
         if the difference is positive and p < 0.05. V3 is a reference (V3 vs V5 listed descriptively).
"""
import importlib.util
import json
import math
import os
import sys

WS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
spec = importlib.util.spec_from_file_location('p3c', os.path.join(WS, 'offline-checks', 'p3c_check.py'))
p3c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p3c)
p15 = p3c.p15
REPO = p15.REPO
STORE = {'V3': 'cup_v3_eval', 'V5': 'cup_v5_eval', 'V7.8-C2': 'cup_v78_c2_act'}
SELFTEST = '--selftest' in sys.argv[1:]
if SELFTEST:
    SEED, N = 42, 5
    RUNS = {k: v for k, v in p3c.RUNS.items()}                       # V7.8-C2 P3-C, V5 P1 b1
    OUT = os.path.join(WS, 'experiment_records', 'p4_selftest')
else:
    SEED, N = 20261217, 50
    RUNS = {name: dict(dir=os.path.join(REPO, 'outputs/p4', m), official='official.jsonl',
                       suffix=f'/p4/{m}/pretrained_model')
            for name, m in (('V3', 'v3'), ('V5', 'v5'), ('V7.8-C2', 'v78'))}
    OUT = os.path.join(WS, 'experiment_records', 'p4')
p3c.SEED, p3c.N = SEED, N          # validate() reads these module globals


def mcnemar(u, v):
    n = u + v
    if n == 0:
        return None
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(u, v) + 1)) / 2 ** n)


def paired(rows, a, b, eps):
    ra = {r['ep']: r for r in rows if r['model'] == a}
    rb = {r['ep']: r for r in rows if r['model'] == b}
    cells = {'both': 0, f'only_{a}': 0, f'only_{b}': 0, 'neither': 0}
    for e in eps:
        x, y = ra[e]['status'] == 'succeeded', rb[e]['status'] == 'succeeded'
        cells[{(True, True): 'both', (True, False): f'only_{a}', (False, True): f'only_{b}',
               (False, False): 'neither'}[(x, y)]] += 1
    u, v = cells[f'only_{a}'], cells[f'only_{b}']
    m = len(eps)
    p = mcnemar(u, v)
    out = dict(matched=m, **cells, difference=(u - v) / m if m else None, mcnemar_two_sided=p)
    out['verdict'] = ('no matched episodes' if not m else 'tie (no discordant pairs)' if p is None else
                      f'supports {a} better' if u > v and p < 0.05 else
                      f'supports {b} better' if v > u and p < 0.05 else 'insufficient evidence')
    return out


def coverage_info(rows):
    cell, _ = p3c.cell_pairs()
    from rdflib import RDF, Graph, Namespace
    cp = Namespace('http://taica.course/cp/ontology#')
    cupcells, pairs = {}, {}
    for store in set(STORE.values()):
        g = Graph().parse(os.path.join(REPO, 'stores', store, 'dataset.ttl'))
        cnt, pc = {'blue_cup': {}, 'pink_cup': {}}, {}
        for ep in g.subjects(RDF.type, cp.Episode):
            if g.value(ep, cp['index']) is None or '/episode/' not in str(ep):
                continue
            c = {}
            for obj in g.objects(ep, cp.hasTaskObject):
                name = str(g.value(obj, cp.name))
                pt = g.value(obj, cp.hasPosition)
                c[name] = cell(name, float(g.value(pt, cp.positionX)), float(g.value(pt, cp.positionY)))
            for name in cnt:
                if c.get(name):
                    cnt[name][c[name]] = cnt[name].get(c[name], 0) + 1
            if c.get('blue_cup') and c.get('pink_cup'):
                k = (c['blue_cup'], c['pink_cup'])
                pc[k] = pc.get(k, 0) + 1
        cupcells[store], pairs[store] = cnt, pc
    for r in rows:
        store = STORE[r['model']]
        cb, cpk = cell('blue_cup', *r['blue0']), cell('pink_cup', *r['pink0'])
        cov_b = bool(cb) and cupcells[store]['blue_cup'].get(cb, 0) >= 2
        cov_p = bool(cpk) and cupcells[store]['pink_cup'].get(cpk, 0) >= 2
        r['covered_blue'], r['covered_pink'], r['in_distribution'] = cov_b, cov_p, cov_b and cov_p
        r['train_pair_own'] = pairs[store].get((cb, cpk), 0) if cb and cpk else None
        r['pair_seen_own'] = None if r['train_pair_own'] is None else r['train_pair_own'] > 0


def main():
    runs, rows, checks = {}, [], {}
    for name, cfg in RUNS.items():
        if not os.path.isdir(cfg['dir']):
            raise SystemExit(f'{name}: missing {cfg["dir"]}')
        head, oe, diag, ck = p3c.validate(name, cfg)
        src = os.path.join(cfg['dir'], 'source_sha256.txt')
        ck['source_sha256_file'] = os.path.exists(src)
        cj = os.path.join(cfg['dir'], 'compare', 'compare.json')
        ck['compare_json'] = os.path.exists(cj)
        checks[name] = ck
        runs[name] = p3c.tracks(name, oe, diag, cfg['official'])
    names = list(RUNS)
    ref = names[0]
    matched, unmatched = [], []
    for i in range(N):
        sc = {n: (runs[n][i]['factors'], runs[n][i]['instruction']) for n in names}
        (matched if all(sc[n] == sc[ref] for n in names) else unmatched).append(i)
    for name in names:
        rows += [p3c.analyse(e) for e in runs[name]]
    coverage_info(rows)
    by_model = {}
    for name in names:
        rs = [r for r in rows if r['model'] == name]
        s = sum(r['status'] == 'succeeded' for r in rs)
        ind = [r for r in rs if r['in_distribution']]
        outd = [r for r in rs if not r['in_distribution']]
        seen = [r for r in rs if r['pair_seen_own']]
        unseen = [r for r in rs if r['pair_seen_own'] is False]
        frac = lambda g: dict(successes=sum(r['status'] == 'succeeded' for r in g), n=len(g)) if g else 'N/A'
        by_model[name] = dict(
            n=len(rs), successes=s, rate=s / len(rs), wilson95=p15.wilson95(s, len(rs)),
            lifted=sum(bool(r['lift']) for r in rs), A=sum(bool(r['A']) for r in rs), X=sum(bool(r['X']) for r in rs),
            B=sum(bool(r['B']) for r in rs), D=sum(bool(r['D']) for r in rs), Z=sum(bool(r['Z']) for r in rs),
            R=sum(bool(r['R']) for r in rs),
            exclusive={k: sum(r['exclusive'] == k for r in rs) for k in
                       ('success', 'not lifted', 'lifted, never aligned', 'aligned, failed')},
            D_class_aligned_failed={c: sum(r['D_class'] == c for r in rs if r['exclusive'] == 'aligned, failed')
                                    for c in sorted({r['D_class'] for r in rs if r['exclusive'] == 'aligned, failed'})},
            in_distribution=frac(ind), out_of_distribution=frac(outd), pair_seen=frac(seen), pair_unseen=frac(unseen),
            store=STORE[name])
    main_cmp = paired(rows, 'V7.8-C2', 'V5', matched) if {'V7.8-C2', 'V5'} <= set(names) else None
    ref_cmp = paired(rows, 'V5', 'V3', matched) if {'V3', 'V5'} <= set(names) else None
    summary = dict(selftest=SELFTEST, seed=SEED, rounds=N, eval_sha256=p15.EVAL_SHA, checks=checks,
                   matched_episodes=len(matched), unmatched_episodes=unmatched, by_model=by_model,
                   main_comparison_v78_vs_v5=main_cmp, reference_v5_vs_v3=ref_cmp,
                   rule='supports improvement only if (only V7.8-C2 - only V5) > 0 and two-sided exact McNemar p < 0.05',
                   rows=rows)
    os.makedirs(OUT, exist_ok=True)
    p15.write_rows(os.path.join(OUT, 'p4_episodes.csv'), rows)
    with open(os.path.join(OUT, 'p4_summary.json'), 'w') as f:
        json.dump(summary, f, indent=1, allow_nan=False)
    print(('SELFTEST (not P4 results) ' if SELFTEST else '') + f'seed {SEED}, {N} episodes, matched {len(matched)}, '
          f'unmatched {unmatched}')
    print('checks:', json.dumps(checks, ensure_ascii=False))
    for name, v in by_model.items():
        w = v['wilson95']
        print(f"{name:8s} {v['successes']}/{v['n']} ({100 * v['rate']:.1f} %, Wilson {100 * w[0]:.1f}-{100 * w[1]:.1f} %) "
              f"lift {v['lifted']} A {v['A']} X {v['X']} B {v['B']} | in-dist {v['in_distribution']} "
              f"out {v['out_of_distribution']} | pair seen {v['pair_seen']} unseen {v['pair_unseen']}")
        print('         exclusive', v['exclusive'], '| aligned-failed by D class', v['D_class_aligned_failed'])
    if main_cmp:
        print('MAIN V7.8-C2 vs V5:', main_cmp)
    if ref_cmp:
        print('REF  V5 vs V3:', ref_cmp)
    print('wrote', OUT)


if __name__ == '__main__':
    main()
