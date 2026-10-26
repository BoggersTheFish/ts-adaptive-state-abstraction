"""Independent aggregate/gate audit, including a semantic forgery diagnostic."""
import copy
import json
from pathlib import Path
from statistics import mean, stdev
from tsasa.canonical import object_sha256, file_sha256, scientific_projection
from tsasa.verify import verify_artifact, verify_correction

ROOT = Path(__file__).resolve().parents[1]


def main():
    reports = {}
    for label, directory, protocol_file, matrix_key in (
        ('parent', 'sealed', 'evaluation.json', 'tmaze_policy_matrix'),
        ('correction', 'sealed-correction', 'correction_v0_2.json', 'policy_matrix')):
        result = json.loads((ROOT / 'artifacts' / directory / 'result.json').read_text())
        protocol_path = ROOT / 'protocol' / protocol_file
        protocol = json.loads(protocol_path.read_text())
        matrix = result[matrix_key]
        methods = {}
        for row in matrix['methods']:
            values = [float(run['evaluation']['success_rate']) for run in row['runs']]
            aggregate = row['aggregate']
            assert mean(values) == aggregate['mean_success_rate']
            assert stdev(values) == aggregate['seed_standard_deviation_success']
            assert [run['seed'] for run in row['runs']] == protocol['evaluation_seeds']
            methods[row['method']] = {'mean': mean(values), 'sd': stdev(values),
                                      'good_seeds': sum(v >= .9 for v in values), 'seeds': len(values)}
        ts = methods['ts-certified-persistent-cue-ppo']
        limits = protocol['primary_gates']
        gates = [ts['mean'] >= limits['ts_mean_success_at_least'],
                 ts['mean'] - methods['current-observation-ppo']['mean'] >= limits['ts_minus_current_success_at_least'],
                 methods['oracle-public-perfect-memory-ppo']['mean'] - ts['mean'] <= limits['ts_oracle_gap_at_most'],
                 methods['gru-ppo']['mean'] - ts['mean'] <= limits['ts_gru_gap_at_most'],
                 ts['good_seeds'] >= limits['ts_individual_seeds_at_or_above_0_90_at_least']]
        assert all(gates) == (label == 'correction')
        assert protocol == result['protocol']
        check = verify_correction(result, protocol_path) if label == 'correction' else verify_artifact(result, protocol_path)
        assert check['integrity_verified'] and check['claim_passed'] == (label == 'correction')
        domain = 'TSASA-TMAZE-CORRECTION-SCIENTIFIC-v1' if label == 'correction' else 'TSASA-TMAZE-SCIENTIFIC-v1'
        science = object_sha256(scientific_projection(matrix), domain=domain)
        assert science == matrix['scientific_sha256']
        reports[label] = {'verification': check, 'recomputed_policy_gates': gates, 'methods': methods,
                          'scientific_sha256': science, 'artifact_sha256': result['result_sha256'],
                          'protocol_file_sha256': file_sha256(protocol_path)}
        if label == 'parent':
            forged = copy.deepcopy(result)
            forged['primary_gates']['passed'] = True
            forged['result_sha256'] = object_sha256({k:v for k,v in forged.items() if k != 'result_sha256'}, domain='TSASA-SEALED-RESULT-v1')
            # Never written back. Proves integrity alone is not semantic validation.
            reports['semantic_forgery_diagnostic'] = verify_artifact(forged, protocol_path)
            assert reports['semantic_forgery_diagnostic']['verified'] is True
    print(json.dumps(reports, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
