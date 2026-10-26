"""Check research inventory and experiment semantics; optionally replay every trial."""
import argparse
import json
from pathlib import Path
from research.construction import run_trial, verify_trial
from research.run import summarize, check_protocol
from tsasa.canonical import file_sha256, object_sha256

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'research/manifest.json'


def verify_experiment(data, *, replay=False):
    failures = []
    try:
        if data.get('schema') != 'tsasa-construction-experiment-v1':
            failures.append('schema')
        unsigned = {k:v for k,v in data.items() if k != 'sha256'}
        if data.get('sha256') != object_sha256(unsigned, domain='TSASA-CONSTRUCTION-EXPERIMENT-v1'):
            failures.append('experiment_hash')
        p, trials = data['protocol'], data['trials']
        expected = [(seed, scenario) for seed in p['seeds'] for scenario in p['scenarios']]
        if [(r['seed'], r['scenario']) for r in trials] != expected:
            failures.append('run_inventory')
        delta = p['global_delta'] / len(expected)
        for r in trials:
            budget = {'proposal': p['proposal_n'], 'verification': p['scarce_n'] if r['scenario'] == 'scarce' else p['verify_n'], 'evaluation': p['evaluation_n']}
            if r['budgets'] != budget or r['delta'] != delta:
                failures.append('trial_protocol')
            if not verify_trial(r):
                failures.append('trial_hash')
            receipts = r['receipt_chain']['receipts']
            frozen = r['frozen']
            expected_payloads = [
                {'proposal_hash': r['public_hashes'][0], 'shortlist_hash': r['shortlist_hash'],
                 'heads_hash': object_sha256(frozen, domain='TSASA-CONSTRUCTION-HEADS-v1')},
                {'verification_hash': r['public_hashes'][1],
                 'rows_hash': object_sha256(r['rows'], domain='TSASA-CONSTRUCTION-ROWS-v1')},
                {'evaluation_hash': r['public_hashes'][2]}]
            expected_kinds = ['proposal-frozen-before-verification', 'independent-verification', 'independent-policy-evaluation']
            if ([entry['payload'] for entry in receipts] != expected_payloads
                    or [entry['kind'] for entry in receipts] != expected_kinds
                    or object_sha256(frozen['shortlist'], domain='TSASA-CONSTRUCTION-FROZEN-v1') != r['shortlist_hash']):
                failures.append('receipt_links')
            if replay:
                fresh = run_trial(r['scenario'], seed=r['seed'], proposal_n=budget['proposal'],
                                  verify_n=budget['verification'], evaluation_n=budget['evaluation'], delta=delta)
                if fresh['sha256'] != r['sha256']:
                    failures.append(f"replay:{r['seed']}:{r['scenario']}")
        # Compare canonical hashes: JSON lists and Python tuples serialize equally.
        if object_sha256(summarize(trials), domain='TSASA-SUMMARY-v1') != object_sha256(data['summary'], domain='TSASA-SUMMARY-v1'):
            failures.append('summary')
    except (ValueError, KeyError, TypeError, ZeroDivisionError) as error:
        failures.append('malformed:' + type(error).__name__)
    return sorted(set(failures))


def inventory():
    files = sorted(p for p in (ROOT / 'research').rglob('*') if p.is_file()
                   and '__pycache__' not in p.parts and p != MANIFEST)
    return [{'path': str(p.relative_to(ROOT)), 'sha256': file_sha256(p), 'bytes': p.stat().st_size} for p in files]


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--artifact', type=Path, default=ROOT / 'research/results/confirmatory.json')
    parser.add_argument('--replay', action='store_true')
    parser.add_argument('--write-manifest', action='store_true')
    parser.add_argument('--manifest', action='store_true')
    args = parser.parse_args()
    if args.write_manifest:
        entries = inventory()
        MANIFEST.write_text(json.dumps({'schema': 'tsasa-research-inventory-v1', 'base_commit': '2f961ef6a79a38578f23792bed169c0967818550',
                            'inherited_manifest_sha256': file_sha256(ROOT / 'release/manifest.json'), 'files': entries,
                            'sha256': object_sha256(entries, domain='TSASA-RESEARCH-INVENTORY-v1')}, indent=2, sort_keys=True)+'\n')
        print('research inventory written:', len(entries))
        return
    if args.manifest:
        manifest = json.loads(MANIFEST.read_text())
        entries = inventory()
        passed = (manifest['files'] == entries and manifest['sha256'] == object_sha256(entries, domain='TSASA-RESEARCH-INVENTORY-v1')
                  and manifest['inherited_manifest_sha256'] == file_sha256(ROOT / 'release/manifest.json'))
        print('research inventory:', 'PASS' if passed else 'FAIL')
        raise SystemExit(0 if passed else 1)
    data = json.loads(args.artifact.read_text())
    failures = verify_experiment(data, replay=args.replay)
    if data.get('status') == 'confirmatory':
        path = ROOT / 'research/confirmatory.json'
        raw = path.read_bytes()
        protocol = check_protocol(raw, path.with_suffix('.sha256').read_text())
        if protocol != data['protocol'] or file_sha256(path) != data['protocol_sha256']:
            failures.append('external_protocol_binding')
        for path, expected in protocol['implementation_sha256'].items():
            if file_sha256(ROOT / path) != expected:
                failures.append('implementation_binding')
    print(json.dumps({'verified': not failures, 'replayed': args.replay,
                      'trial_count': len(data.get('trials', [])), 'failures': failures}, indent=2))
    raise SystemExit(1 if failures else 0)


if __name__ == '__main__':
    main()
