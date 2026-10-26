"""Run or summarize a frozen construction protocol; never overwrite evidence."""
import argparse
from hashlib import sha256
import json
from math import comb
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter
import numpy as np
from scipy.stats import t
from research.construction import SCENARIOS, run_trial, verify_trial
from tsasa.canonical import file_sha256, object_sha256


def validate_protocol(p):
    seeds = p['seeds']
    if not seeds or len(set(seeds)) != len(seeds) or set(seeds) & set(p['development_seeds']):
        raise ValueError('nonempty distinct held-out seeds required')
    if any(not isinstance(s, int) or s < 0 for s in seeds):
        raise ValueError('invalid seed')
    if not p['scenarios'] or len(set(p['scenarios'])) != len(p['scenarios']) or not set(p['scenarios']) <= set(SCENARIOS):
        raise ValueError('invalid scenarios')
    if any(p[key] < 1 for key in ('proposal_n', 'verify_n', 'evaluation_n', 'scarce_n')) or not 0 < p['global_delta'] < 1:
        raise ValueError('invalid budgets')


def check_protocol(raw, expected):
    if sha256(raw).hexdigest() != expected.strip():
        raise ValueError('protocol hash mismatch')
    protocol = json.loads(raw)
    validate_protocol(protocol)
    return protocol


def paired_summary(values):
    values = [float(v) for v in values]
    avg = mean(values)
    sd = stdev(values) if len(values) > 1 else 0.
    margin = float(t.ppf(.975, len(values) - 1) * sd / np.sqrt(len(values))) if len(values) > 1 else 0.
    positive = sum(v > 0 for v in values)
    nonzero = sum(v != 0 for v in values)
    p = sum(comb(nonzero, k) for k in range(positive, nonzero + 1)) / 2 ** nonzero
    return {'n': len(values), 'mean': avg, 'seed_sd': sd, 'descriptive_t95': [avg-margin, avg+margin],
            'positive': positive, 'nonzero': nonzero, 'one_sided_sign_p': p}


def deployed(trial, role, probe):
    row = trial['selections'][role + '_' + probe]
    return trial['baseline_evaluation_success'] if row is None else row['evaluation_success']


def summarize(trials):
    output = {}
    for scenario in sorted({r['scenario'] for r in trials}):
        rows = [r for r in trials if r['scenario'] == scenario]
        constructed = [deployed(r, 'constructed', 'prediction') for r in rows]
        declared = [deployed(r, 'declared', 'prediction') for r in rows]
        control = [deployed(r, 'constructed', 'control') for r in rows]
        effect = paired_summary([a-b for a, b in zip(constructed, declared, strict=True)])
        output[scenario] = {'constructed_success': paired_summary(constructed),
                            'declared_success': paired_summary(declared), 'paired_effect': effect,
                            'control_success': paired_summary(control),
                            'constructed_prediction_repairs': sum(r['prediction_selected'] is not None for r in rows),
                            'constructed_control_repairs': sum(r['control_selected'] is not None for r in rows),
                            'selected_programs': sorted({r['prediction_selected']['program']['name'] for r in rows if r['prediction_selected']}),
                            'primary_gate_passed': (effect['mean'] >= .20 and effect['one_sided_sign_p'] <= .025)
                                if scenario in ('parity', 'xor') else None}
    return output


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--protocol', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--development', action='store_true')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('refusing to overwrite existing evidence: ' + str(args.output))
    raw = args.protocol.read_bytes()
    if args.development:
        p = json.loads(raw)
        validate_protocol(p)
    else:
        p = check_protocol(raw, args.protocol.with_suffix('.sha256').read_text())
        for path, expected in p['implementation_sha256'].items():
            if file_sha256(path) != expected:
                raise ValueError('implementation changed since freeze: ' + path)
    delta = p['global_delta'] / (len(p['seeds']) * len(p['scenarios']))
    trials, timings = [], []
    for seed in p['seeds']:
        for scenario in p['scenarios']:
            started = perf_counter()
            trial = run_trial(scenario, seed=seed, proposal_n=p['proposal_n'],
                              verify_n=p['scarce_n'] if scenario == 'scarce' else p['verify_n'],
                              evaluation_n=p['evaluation_n'], delta=delta)
            if not verify_trial(trial):
                raise RuntimeError('trial integrity failed')
            trials.append(trial)
            timings.append({'seed': seed, 'scenario': scenario, 'wall_seconds': perf_counter()-started})
            print(seed, scenario, None if trial['prediction_selected'] is None else trial['prediction_selected']['program']['name'], flush=True)
    result = {'schema': 'tsasa-construction-experiment-v1', 'status': 'development' if args.development else 'confirmatory',
              'protocol_sha256': sha256(raw).hexdigest(), 'protocol': p,
              'trials': trials, 'summary': summarize(trials)}
    result['sha256'] = object_sha256(result, domain='TSASA-CONSTRUCTION-EXPERIMENT-v1')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as handle:
        json.dump(result, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write('\n')
    with args.output.with_suffix('.timings.json').open('x') as handle:
        json.dump(timings, handle, indent=2)
        handle.write('\n')
    print('experiment_sha256:', result['sha256'], flush=True)


if __name__ == '__main__':
    main()
