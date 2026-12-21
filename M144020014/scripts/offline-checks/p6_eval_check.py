"""Validate the P6 local runs of V5 056170, T15 168510 and V5-150 168510 and write the paired summaries.

  python offline-checks/p6_eval_check.py dev       # outputs/p6/dev,  seed 20261231, 2 rounds, v5 + t15
  python offline-checks/p6_eval_check.py formal    # outputs/p6/eval, seed 20261230, 50 rounds, v5 + t15
  python offline-checks/p6_eval_check.py three     # outputs/p6/eval, seed 20261230, 50 rounds, v5 + t15 + v150
  add --verify to recompute and compare with the files already written.
Only reads the run folders; writes experiment_records/p6/eval[-dev|-v150]/{episodes.csv,summary.json}.
In "three", v5 and t15 must reproduce the accepted formal summary, v150 coverage comes from stores/cup_v5_p6_150,
and every row also gets the scene's grid pair counted in the 150-episode training set (original 50 + new 100).
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from collections import Counter
from rdflib import RDF, Graph, Namespace
from p5_check import WS, REPO, p3c, p15, training, pair_id, paired
from p5w_analysis import approach, summarise, verify_images, rate

STAGES = dict(dev=('dev', 20261231, 2, 'eval-dev'), formal=('eval', 20261230, 50, 'eval'),
              three=('eval', 20261230, 50, 'eval-v150'))
STEPS = dict(v5='056170', t15='168510', v150='168510')
ORIG = dict(v5=REPO/'outputs/train/cup_v5_eval/checkpoints/056170/pretrained_model',
            t15=WS/'glows-results/p5t/physical-ai26-course-project/outputs/train/cup_p5t_r1/checkpoints/168510/pretrained_model',
            v150=WS/'glows-results/p6/physical-ai26-course-project/outputs/train/cup_v5_p6_150/checkpoints/168510/pretrained_model')
EARLIER = dict(v5=REPO/'outputs/p5/t-formal/v5/source_sha256.txt', t15=REPO/'outputs/p5/t-dev/t15/source_sha256.txt')
STORE = 'cup_v5_eval'
STORES = dict(v5=STORE, t15=STORE, v150='cup_v5_p6_150')
V150_MANIFEST = WS/'glows-results/p6/cup_v5_p6_150-candidate.sha256'


def hashes(text, only=''):
    """sha256sum lines -> {file name: hash}, keeping only paths that contain `only`."""
    return {Path(f).name: h for h, f in (line.split(None, 1) for line in text.splitlines()) if only in f}


def source_matches_earlier(name, source):
    if name == 'v150':  # the remote manifest lists the downloaded files relative to glows-results/p6
        expected = hashes(V150_MANIFEST.read_text(), only='/168510/pretrained_model/')
        return len(expected) == 7 and hashes(source.read_text()) == expected
    return source.read_bytes() == EARLIER[name].read_bytes()


def pair_counts(store, n):
    """Same counting as p5_check.training, for a store with n training episodes."""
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
    assert sum(counts.values()) == n, (store, sum(counts.values()))
    return counts


def scenes(episodes):
    return [json.dumps([e['factors'], e['instruction']], sort_keys=True) for e in episodes]


def checked_run(folder_name, name, counts, counts150=None):
    folder = REPO/'outputs/p6'/folder_name/name
    cfg = dict(dir=str(folder), official='official.jsonl', suffix=f'/p6/{folder_name}/{name}/pretrained_model')
    head, eps, diag, checks = p3c.validate(name, cfg)
    assert head['checkpoint'] == str(folder/'pretrained_model'), head['checkpoint']
    assert not checks['attach_failed'] and checks['diag_episode_lines'] == p3c.N
    assert checks['config'] == dict(n_action_steps=100, chunk_size=100, temporal_ensemble_coeff=None)
    assert set(checks['changed_in_working_copy']) <= {'config.json'}
    source = folder/'source_sha256.txt'
    assert source.read_bytes() == (folder/'sha256_before.txt').read_bytes() and source_matches_earlier(name, source)
    for manifest, cwd in [(source, ORIG[name]), (folder/'evaluator_sha256.txt', WS),
                          (folder/'sha256_after.txt', folder/'pretrained_model')]:
        subprocess.run(['sha256sum', '-c', '--quiet', manifest], cwd=cwd, check=True)
    evaluator = dict(line.split()[::-1] for line in (folder/'evaluator_sha256.txt').read_text().splitlines())
    assert evaluator[str(REPO/'eval/cup_stacking_eval.py')] == p15.EVAL_SHA
    assert evaluator[str(REPO/'scripts/rollout.py')] == '0179bb5a0c15afca50319fa4117fd15bd1ef864ec13d9b418b9561abe7fcbe41'
    assert (folder/'exit_code').read_text().strip() == '0'
    comp, = json.loads((folder/'compare/compare.json').read_text())['comparisons']
    assert comp['store'] == 'stores/'+STORES[name] and comp['seed'] == p3c.SEED and comp['runs'] == p3c.N
    assert not comp['errors'] and not comp['aborted'] and comp['spec'] == 'object_pose'
    assert comp['successes'] == sum(e['status'] == 'succeeded' for e in eps)
    filename = comp['rollout']+'.jsonl'
    claimed = Path((folder/'official_path.txt').read_text().strip())
    assert claimed == REPO/'outputs/rollout'/filename
    assert (folder/filename).read_bytes() == (folder/'official.jsonl').read_bytes() == claimed.read_bytes()
    rows = []
    for track, attempt in zip(p3c.tracks(name, eps, diag, filename), diag, strict=True):
        row = p3c.analyse(track)
        assert row['status'] == 'succeeded' or row['steps'] == 1200
        key = pair_id(track['factors']['object_position'])
        row.update(approach(attempt), in_distribution=comp['axes'][0]['run_covered'][str(row['ep'])],
                   train_pair_own=counts[key] if key else None, pair_seen_own=bool(counts[key]) if key else None)
        if counts150 is not None:  # same scene property for every model: which training set covers its grid pair
            row.update(train_pair_150=counts150[key] if key else None,
                       pair_stratum=None if not key else 'original 50' if counts[key] else
                       'new 100 only' if counts150[key] else 'neither')
        rows.append(row)
    stats = summarise(rows)
    if counts150 is not None:
        stats['pair_strata'] = {k: rate([r for r in rows if r['pair_stratum'] == k])
                                for k in ('original 50', 'new 100 only', 'neither', None)}
    stats.update(frames=verify_images(folder/'shots', rows), official=comp['rollout'], official_path=str(claimed),
                 official_sha256=hashlib.sha256(claimed.read_bytes()).hexdigest(), step=STEPS[name],
                 coverage=dict(compare_in_distribution=dict(runs=comp['runs_in_distribution'],
                                                            successes=comp['successes_in_distribution']),
                               inside=rate([r for r in rows if r['in_distribution'] is True]),
                               outside=rate([r for r in rows if r['in_distribution'] is False])))
    if not stats['coverage']['outside']['n']:
        stats['coverage']['outside'] = 'N/A (0 runs outside coverage)'
    if counts150 is not None:
        stats['store'] = 'stores/'+STORES[name]
    print(name, stats['overall'], 'inside', stats['coverage']['inside'], stats['classes'])
    return rows, stats, scenes(eps), claimed


def compare(rows, a, b, eps, role):
    both = [i for i in eps if all(next(r['lift'] for r in rows if r['ep'] == i and r['model'] == m) for m in (a, b))]
    return dict(role=role, success=paired(rows, a, b, eps),
                lift=paired([dict(r, status='succeeded' if r['lift'] else 'failed') for r in rows], a, b, eps),
                both_lifted_success=paired(rows, a, b, both))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=list(STAGES))
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    folder_name, p3c.SEED, p3c.N, out_name = STAGES[args.stage]
    three = args.stage == 'three'
    models = ['v5', 't15', 'v150'] if three else ['v5', 't15']
    counts = training(STORE)
    counts150 = None
    if three:
        counts150 = pair_counts(STORES['v150'], 150)
        assert all(counts150[k] >= v for k, v in counts.items()), 'original 50 not contained in the 150-episode store'
    result = dict(stage=args.stage, seed=p3c.SEED, rounds=p3c.N, store=STORE, models={}, comparisons={})
    if three:
        result.update(store=dict(STORES), training_pairs=dict(
            original_50=len([k for k in counts if k]), all_150=len([k for k in counts150 if k])))
    rows, ref, claimed = [], None, []
    for name in models:
        group, stats, conditions, path = checked_run(folder_name, name, counts, counts150)
        if ref is None:
            ref = conditions
        assert ref == conditions and len(set(conditions)) == p3c.N, 'scenes differ between models or repeat'
        rows.extend(group)
        claimed.append(path)
        result['models'][name] = stats
    assert len(set(claimed)) == len(claimed) and len({c.read_bytes() for c in claimed}) == len(claimed)
    result['scenes_identical'] = dict(models=models, episodes=p3c.N, fields=['factors (cup start poses, lighting)',
                                                                            'instruction']) if three else None
    if not three:
        del result['scenes_identical']
    if args.stage in ('formal', 'three'):
        dev = REPO/'outputs/p6/dev/v5/official.jsonl'
        if dev.exists():
            assert set(ref).isdisjoint(scenes([e for e in p15.jl(dev) if e['type'] == 'episode']))
            result['development_overlap'] = 0
    eps = range(p3c.N)
    if three:
        accepted = json.loads((WS/'experiment_records/p6/eval/summary.json').read_text())
        for name in ('v5', 't15'):  # the accepted two-model summary must be reproduced unchanged
            same = {k: v for k, v in result['models'][name].items() if k not in ('pair_strata', 'store')}
            assert json.loads(json.dumps(same, default=str)) == accepted['models'][name], name
        result['comparisons']['v150_vs_v5'] = compare(
            rows, 'v150', 'v5', eps, 'P6 primary comparison (150 vs 50 demonstrations, 168510 vs 56170 updates); '
                                    'supports replacing V5 only if the difference is positive and p < 0.05')
        result['comparisons']['v150_vs_t15'] = compare(
            rows, 'v150', 't15', eps, 'P6 exploratory comparison (150 vs 50 demonstrations, same 168510 updates)')
        result['comparisons']['t15_vs_v5'] = compare(
            rows, 't15', 'v5', eps, 'P6 exploratory comparison (same 50 demonstrations, 3x the updates)')
        assert result['comparisons']['t15_vs_v5'] == accepted['comparisons']['t15_vs_v5']
        stratum = {r['ep']: r['pair_stratum'] for r in rows if r['model'] == 'v5'}
        assert all(stratum[r['ep']] == r['pair_stratum'] for r in rows)
        result['comparisons']['v150_vs_v5']['by_pair_stratum'] = {
            str(k): paired(rows, 'v150', 'v5', [e for e in eps if stratum[e] == k])
            for k in ('original 50', 'new 100 only', 'neither', None)}
    else:
        result['comparisons']['t15_vs_v5'] = compare(
            rows, 't15', 'v5', eps, 'P6 exploratory comparison (same 50 demonstrations, 3x the updates)')
    for key, value in result['comparisons'].items():
        assert value['success']['matched'] == p3c.N
        print(key, value['success'])
    dest = WS/'experiment_records/p6'/out_name
    with tempfile.TemporaryDirectory() as tmp:
        csv = Path(tmp)/'episodes.csv'
        p15.write_rows(str(csv), rows)
        files = {'episodes.csv': csv.read_bytes(),
                 'summary.json': (json.dumps(result, indent=2, allow_nan=False, default=str)+'\n').encode()}
        if not args.verify:
            dest.mkdir(parents=True, exist_ok=False)
        for fn, data in files.items():
            if args.verify:
                assert (dest/fn).read_bytes() == data, fn
            else:
                (dest/fn).write_bytes(data)
    print('PASS', args.stage, len(rows), 'rows,', p3c.N, 'matched scenes ->', dest)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    main()
