"""Post-run semantic/replay verification and a separate v0.3.1 inventory."""
import argparse,json
from pathlib import Path
import numpy as np
from audit031.bounds import selection_failures
from audit031 import challenge,tiger
from audit031.run import load_protocol,summary
from tsasa.canonical import file_sha256,object_sha256,scientific_projection
from tsasa.receipts import verify_chain_dict

ROOT=Path(__file__).resolve().parents[3]
HERE=ROOT/'research/v0.3.1'
INHERITED={'release/manifest.json':'972ba72f8e61173e33e129020861124a06424fff9b7b67eca4ac1f2b7946826f',
           'research/manifest.json':'af0501be70696fb190707e8f0868c5ab5ca931ea69ae560425888103f8bcd30d'}


def safe_path(root,relative):
    path=(root/relative).resolve()
    if not path.is_relative_to(root.resolve()) or path==root.resolve():raise ValueError('unsafe evidence path')
    return path


def inherited_failures():
    failures=[]
    for name,expected in INHERITED.items():
        path=ROOT/name
        if file_sha256(path)!=expected:failures.append(name)
        for entry in json.loads(path.read_text())['files']:
            if file_sha256(safe_path(ROOT,entry['path']))!=entry['sha256']:failures.append(entry['path'])
    original=json.loads((ROOT/'research/results/confirmatory.json').read_text())
    failures.extend(selection_failures(original))
    return failures


def verify_directory(part,*,replay=False):
    p,digest=load_protocol(HERE/'protocol.json')
    directory=HERE/'evidence'/part
    result=json.loads((directory/'experiment.json').read_text())
    failures=[]
    if result['sha256']!=object_sha256({k:v for k,v in result.items() if k!='sha256'},domain='AUDIT031-EXPERIMENT'):failures.append('experiment_digest')
    if result['protocol_sha256']!=digest or result['part']!=part:failures.append('protocol_binding')
    jobs=[(seed,scenario) for seed in p['challenge_seeds'] for scenario in p['scenarios']] if part=='challenge' else [(seed,method) for seed in p['tiger_seeds'] for method in tiger.METHODS]
    expected=[f'{seed}-{case}.json' for seed,case in jobs]+(['references.json'] if part=='tiger' else [])
    if [entry['path'] for entry in result['files']]!=expected or result['run_count']!=len(jobs):failures.append('run_inventory')
    rows=[]
    for index,entry in enumerate(result['files']):
        path=safe_path(directory,entry['path'])
        if file_sha256(path)!=entry['sha256']:failures.append('file_digest')
        row=json.loads(path.read_text())
        if entry['path']=='references.json':continue
        seed,case=jobs[index]
        if row['seed']!=seed or row['scenario' if part=='challenge' else 'method']!=case:failures.append('run_identity')
        if part=='challenge':
            if not challenge.verify_trial(row):failures.append('trial_semantics')
            receipts=row['receipt_chain']['receipts']
            expected_payloads=[{'heads':object_sha256(row['frozen_heads'],domain='AUDIT031-HEADS'),'proposal':row['public_hashes'][0]},
                               {'rows':object_sha256(row['rows'],domain='AUDIT031-ROWS'),'verification':row['public_hashes'][1]},
                               {'evaluation':row['public_hashes'][2],'selections':object_sha256(row['selections'],domain='AUDIT031-SELECTIONS')}]
            if [r['payload'] for r in receipts]!=expected_payloads:failures.append('receipt_links')
            delta=p['global_delta']/(2*len(p['challenge_seeds'])*len(p['scenarios']))
            budgets={'proposal':p['proposal_n'],'verification':p['scarce_n'] if case=='scarce' else p['verify_n'],'evaluation':p['challenge_eval_n']}
            if row['delta']!=delta or row['budgets']!=budgets or row['instance']!=challenge.instance(seed,case):failures.append('trial_protocol')
            if replay:
                fresh=challenge.run(case,seed=seed,proposal_n=budgets['proposal'],verify_n=budgets['verification'],evaluation_n=budgets['evaluation'],delta=delta)
                if fresh['sha256']!=row['sha256']:failures.append(f'replay:{seed}:{case}')
        else:
            science=object_sha256(scientific_projection(row),domain='AUDIT031-TIGER')
            values=np.asarray(row['returns'])
            if science!=row['scientific_sha256']:failures.append('tiger_scientific_hash')
            if len(values)!=p['tiger_eval_n'] or not np.isfinite(values).all() or (values < -163).any() or (values>10).any() or float(values.mean())!=row['mean_return']:failures.append('tiger_returns')
            if row['nominal_steps']!=p['tiger_steps'] or row['training_reward_scale']!=.01:failures.append('tiger_protocol')
            # Representative exact retraining: first seed, all four architectures.
            if replay and seed==p['tiger_seeds'][0]:
                fresh=tiger.train(case,seed=seed,steps=p['tiger_steps'],evaluation_episodes=p['tiger_eval_n'])
                if object_sha256(scientific_projection(fresh),domain='AUDIT031-TIGER')!=science:failures.append('tiger_retrain:'+case)
                import jax
                jax.clear_caches()
        rows.append(row)
    if object_sha256(summary(part,rows),domain='AUDIT031-SUMMARY')!=object_sha256(result['summary'],domain='AUDIT031-SUMMARY'):failures.append('summary')
    return sorted(set(failures))


def inventory():
    return [{'path':str(p.relative_to(ROOT)),'sha256':file_sha256(p),'bytes':p.stat().st_size}
            for p in sorted(HERE.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p!=HERE/'manifest.json']


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--part',choices=('challenge','tiger'))
    parser.add_argument('--replay',action='store_true')
    parser.add_argument('--write-manifest',action='store_true')
    parser.add_argument('--manifest',action='store_true')
    args=parser.parse_args()
    if args.write_manifest:
        entries=inventory();(HERE/'manifest.json').write_text(json.dumps({'schema':'tsasa-audit031-inventory','files':entries,
            'sha256':object_sha256(entries,domain='AUDIT031-INVENTORY'),'inherited_manifest_sha256':INHERITED},indent=2,sort_keys=True)+'\n')
        print('manifest written',len(entries));return
    failures=inherited_failures()
    if args.manifest:
        record=json.loads((HERE/'manifest.json').read_text());entries=inventory()
        if record['files']!=entries or record['sha256']!=object_sha256(entries,domain='AUDIT031-INVENTORY'):failures.append('inventory')
    if args.part:failures.extend(verify_directory(args.part,replay=args.replay))
    print(json.dumps({'verified':not failures,'part':args.part,'replay':args.replay,'failures':failures},indent=2))
    raise SystemExit(1 if failures else 0)


if __name__=='__main__':main()
