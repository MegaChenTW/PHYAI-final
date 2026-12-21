"""Validate one A5 run or analyse both. Self-test only reads P4 and writes temporary output."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
from collections import Counter
from decimal import Decimal

from rdflib import RDF, Graph, Namespace

WS = Path(__file__).resolve().parents[1]
REPO = WS/'physical-ai26-course-project'
sys.path.insert(0, str(WS/'offline-checks'))
sys.path.insert(0, str(REPO/'packages/data_verification/src'))
from p4_check import paired, p3c, p15
from data_verification.grid import lattice_index


def pair_id(pos):
    result = []
    for cup, x0 in [('blue_cup', '8.8'), ('pink_cup', '9.0')]:
        for v, lo in zip(pos[cup][:2], (x0, '6.38')):
            i = lattice_index(Decimal(str(v)), Decimal(lo), Decimal(lo)+Decimal('.2'), 3)
            if not 0 <= i < 3:
                return None
            result.append(i)
    return tuple(result)


def training(store):
    cp = Namespace('http://taica.course/cp/ontology#')
    g = Graph().parse(REPO/'stores'/store/'dataset.ttl')
    counts = Counter()
    for ep in g.subjects(RDF.type, cp.Episode):
        if '/episode/' not in str(ep) or g.value(ep, cp['index']) is None:
            continue
        positions = {}
        for obj in g.objects(ep, cp.hasTaskObject):
            pt = g.value(obj, cp.hasPosition)
            positions[str(g.value(obj, cp.name))] = [g.value(pt, k) for k in (cp.positionX, cp.positionY)]
        counts[pair_id(positions)] += 1
    assert sum(counts.values()) == 50
    return counts


def match(a, b):
    if any([e['ep'] for e in run] != list(range(50)) for run in (a,b)):
        raise ValueError('incomplete or duplicate episodes')
    return [x['ep'] for x,y in zip(a,b) if all(x[k] == y[k] for k in ('factors','instruction'))]


def read_run(base, name, store, seed):
    d = base/name
    cfg = dict(dir=str(d), official='official.jsonl', suffix='/'+str(d.relative_to(REPO/'outputs'))+'/pretrained_model')
    _, episodes, diag, checks = p3c.validate(name, cfg)
    assert checks['attach_failed'] == 0 and checks['diag_episode_lines'] == 50
    assert checks['config'] == dict(n_action_steps=100,chunk_size=100,temporal_ensemble_coeff=None)
    assert (d/'source_sha256.txt').read_bytes() == (d/'sha256_before.txt').read_bytes()
    assert set(checks['changed_in_working_copy']) <= {'config.json'}
    assert any((d/'shots').glob('*.jpg'))
    report = json.loads((d/'compare/compare.json').read_text())
    cmp, = report['comparisons']
    assert cmp['store'] == 'stores/'+store and cmp['seed'] == seed and cmp['runs']==50
    assert not cmp['errors'] and not cmp['aborted'] and cmp['spec']=='object_pose'
    assert cmp['successes']==sum(e['status']=='succeeded' for e in episodes)
    assert (d/(cmp['rollout']+'.jsonl')).read_bytes()==(d/'official.jsonl').read_bytes()
    covered = cmp['axes'][0]['run_covered']
    counts = training(store)
    tracks = p3c.tracks(name, episodes, diag, cfg['official'])
    rows = []
    for t in tracks:
        r = p3c.analyse(t)
        key = pair_id(t['factors']['object_position'])
        r.update(in_distribution=covered[str(t['ep'])],train_pair_own=counts[key] if key else None,
                 pair_seen_own=bool(counts[key]) if key else None)
        rows.append(r)
    return tracks, rows


def analyse(runs, candidate, out, seed):
    eps = match(runs['v5'][0],runs[candidate][0])
    rows = runs['v5'][1]+runs[candidate][1]
    result = paired(rows,candidate,'v5',eps)
    summary = dict(seed=seed,comparison=result,unmatched=sorted(set(range(50))-set(eps)),models={})
    for name, (_, group) in runs.items():
        def rate(rs):
            n = len(rs)
            s = sum(r['status']=='succeeded' for r in rs)
            return dict(n=n,successes=s,wilson95=p15.wilson95(s,n)) if n else 'N/A'
        summary['models'][name] = dict(overall=rate(group),classes=Counter(r['exclusive'] for r in group),
            breakdown={k:{str(v):rate([r for r in group if r[k] is v]) for v in (True,False,None)}
                       for k in ('in_distribution','pair_seen_own')})
    out.mkdir(parents=True,exist_ok=False)
    p15.write_rows(str(out/'episodes.csv'),rows)
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(summary['comparison'])
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',choices=['a'])
    parser.add_argument('--seed',type=int)
    parser.add_argument('--selftest',action='store_true')
    parser.add_argument('--validate-only',choices=['v5','hybrid'])
    args=parser.parse_args()
    if args.selftest:
        base, candidate, store, seed = REPO/'outputs/p4','v78','cup_v78_c2_act',20261217
    elif args.stage and args.seed:
        base, candidate, store, seed = REPO/'outputs/p5'/args.stage,'hybrid','cup_p5a_hybrid_r1',args.seed
    else:
        parser.error('use --selftest or --stage a --seed N')
    p3c.SEED,p3c.N=seed,50
    runs={}
    for name, ds in [('v5','cup_v5_eval'),(candidate,store)]:
        if not args.selftest and args.validate_only and name!=args.validate_only:
            continue
        runs[name]=read_run(base,name,ds,seed)
        print(name,'validated',sum(r['status']=='succeeded' for r in runs[name][1]),'/50')
    if args.selftest:
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'result'
            res=analyse(runs,candidate,out,seed)
            assert [res[k] for k in ('matched','both','only_v78','only_v5','neither','mcnemar_two_sided')]==[50,6,11,12,21,1.]
            a,b=runs['v5'][0],runs[candidate][0]
            assert match(a,[dict(b[0],instruction='changed')]+b[1:])==list(range(1,50))
            try:
                match(a,b[:-1])
            except ValueError:
                pass
            else:
                raise AssertionError('accepted missing episode')
            try:
                analyse(runs,candidate,out,seed)
            except FileExistsError:
                pass
            else:
                raise AssertionError('accepted existing output')
            print('SELFTEST PASS (P4 only)')
    elif not args.validate_only:
        analyse(runs,candidate,WS/'experiment_records/p5'/('analysis_'+args.stage),seed)


if __name__=='__main__':
    main()
