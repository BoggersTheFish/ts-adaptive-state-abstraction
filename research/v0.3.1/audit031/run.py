"""Frozen fresh-instance/external experiments with per-run recoverable evidence."""
import argparse,gc,json,platform
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from audit031 import challenge,tiger
from research.run import paired_summary
from tsasa.canonical import object_sha256,file_sha256,scientific_projection

ROOT=Path(__file__).resolve().parents[3]


def runtime():return {name:version(name) for name in ('numpy','scipy','jax','jaxlib','flax','optax','gymnax')}|{'python':platform.python_version()}


def load_protocol(path):
    raw=path.read_bytes()
    if sha256(raw).hexdigest()!=path.with_suffix('.sha256').read_text().strip():raise ValueError('protocol digest mismatch')
    p=json.loads(raw)
    if runtime()!=p['runtime']:raise ValueError('runtime differs from freeze')
    for name,expected in p['source_sha256'].items():
        if file_sha256(ROOT/name)!=expected:raise ValueError('frozen source mismatch: '+name)
    if len(set(p['challenge_seeds']))!=len(p['challenge_seeds']) or len(set(p['tiger_seeds']))!=len(p['tiger_seeds']):raise ValueError('duplicate seeds')
    if set(p['challenge_seeds']+p['tiger_seeds'])&set(p['development_seeds']):raise ValueError('development overlap')
    return p,sha256(raw).hexdigest()


def score(trial,method):
    selected=trial['selections'][method]
    return trial['baseline_success'] if selected is None else selected['evaluation_success']


def summary(part,rows):
    if part=='challenge':
        result={}
        for scenario in sorted({r['scenario'] for r in rows}):
            batch=[r for r in rows if r['scenario']==scenario]
            effect=paired_summary([score(r,'sharp')-score(r,'old') for r in batch])
            result[scenario]={'old_success':paired_summary([score(r,'old') for r in batch]),
                'sharp_success':paired_summary([score(r,'sharp') for r in batch]),
                'control_success':paired_summary([score(r,'control') for r in batch]),
                'declared_sharp':paired_summary([score(r,'declared_sharp') for r in batch]),
                'sharp_minus_old':effect,
                'old_repairs':sum(r['selections']['old'] is not None for r in batch),
                'sharp_repairs':sum(r['selections']['sharp'] is not None for r in batch),
                'old_null_retains':sum(row['old_prediction']['decision']=='retain' for r in batch for row in r['rows'] if row['role']=='constructed'),
                'sharp_null_retains':sum(row['sharp_prediction']['decision']=='retain' for r in batch for row in r['rows'] if row['role']=='constructed'),
                'primary_gate':effect['mean']>=.20 and effect['one_sided_sign_p']<=.025 if scenario=='noisy20' else None}
        return result
    means={method:[r['mean_return'] for r in rows if r['method']==method] for method in tiger.METHODS}
    effect=paired_summary([a-b for a,b in zip(means['counter'],means['memoryless'],strict=True)])
    return {'methods':{m:paired_summary(v) for m,v in means.items()},'counter_minus_memoryless':effect,
            'counter_minus_gru':paired_summary([a-b for a,b in zip(means['counter'],means['gru'],strict=True)]),
            'primary_gate':effect['mean']>=2. and effect['one_sided_sign_p']<=.025}


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--protocol',type=Path,required=True)
    parser.add_argument('--part',choices=('challenge','tiger'),required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();p,digest=load_protocol(args.protocol)
    args.output.mkdir(parents=True,exist_ok=False)
    rows=[];files=[];timings=[]
    if args.part=='challenge':
        delta=p['global_delta']/(2*len(p['challenge_seeds'])*len(p['scenarios']))
        jobs=[(seed,scenario) for seed in p['challenge_seeds'] for scenario in p['scenarios']]
        for seed,scenario in jobs:
            started=perf_counter()
            row=challenge.run(scenario,seed=seed,proposal_n=p['proposal_n'],verify_n=p['scarce_n'] if scenario=='scarce' else p['verify_n'],evaluation_n=p['challenge_eval_n'],delta=delta)
            name=f'{seed}-{scenario}.json';path=args.output/name
            path.write_text(json.dumps(row,sort_keys=True,separators=(',',':'))+'\n')
            rows.append(row);files.append({'path':name,'sha256':file_sha256(path)})
            timings.append({'seed':seed,'scenario':scenario,'wall_seconds':perf_counter()-started})
            print(seed,scenario,score(row,'old'),score(row,'sharp'),flush=True)
    else:
        for seed in p['tiger_seeds']:
            for method in tiger.METHODS:
                print('TIGER',seed,method,flush=True)
                row=tiger.train(method,seed=seed,steps=p['tiger_steps'],evaluation_episodes=p['tiger_eval_n'])
                row['scientific_sha256']=object_sha256(scientific_projection(row),domain='AUDIT031-TIGER')
                name=f'{seed}-{method}.json';path=args.output/name
                path.write_text(json.dumps(row,sort_keys=True,separators=(',',':'))+'\n')
                rows.append(row);files.append({'path':name,'sha256':file_sha256(path)})
                print('RETURN',row['mean_return'],flush=True)
                import jax
                jax.clear_caches();gc.collect()
        references=[tiger.reference(method,seed=777001,episodes=p['tiger_eval_n']) for method in ('reactive','bayes','oracle')]
        (args.output/'references.json').write_text(json.dumps(references,indent=2)+'\n')
        files.append({'path':'references.json','sha256':file_sha256(args.output/'references.json')})
    result={'schema':'tsasa-audit031-experiment','part':args.part,'protocol_sha256':digest,
            'files':files,'summary':summary(args.part,rows),'run_count':len(rows)}
    result['sha256']=object_sha256(result,domain='AUDIT031-EXPERIMENT')
    (args.output/'experiment.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    (args.output/'timings.json').write_text(json.dumps(timings,indent=2)+'\n')
    print(json.dumps(result['summary'],sort_keys=True),flush=True)


if __name__=='__main__':main()
