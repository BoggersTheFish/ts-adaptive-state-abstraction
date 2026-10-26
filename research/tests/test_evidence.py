import copy
import unittest
from research import verify
from research.construction import run_trial
from research.run import summarize
from tsasa.canonical import object_sha256

class EvidenceTests(unittest.TestCase):
    def artifact(self):
        trial = run_trial('parity', seed=71, proposal_n=64, verify_n=64, evaluation_n=64)
        p = {'seeds': [71], 'scenarios': ['parity'], 'proposal_n': 64,
             'verify_n': 64, 'scarce_n': 64, 'evaluation_n': 64, 'global_delta': .01}
        data = {'schema': 'tsasa-construction-experiment-v1', 'status': 'development',
                'protocol': p, 'trials': [trial], 'summary': summarize([trial])}
        data['sha256'] = object_sha256(data, domain='TSASA-CONSTRUCTION-EXPERIMENT-v1')
        return data

    def test_valid_experiment_replays_exactly(self):
        self.assertEqual(verify.verify_experiment(self.artifact(), replay=True), [])

    def test_rehashed_forged_summary_fails_semantic_check(self):
        data = self.artifact()
        data['summary']['parity']['constructed_success']['mean'] = 1.1
        data['sha256'] = object_sha256({k:v for k,v in data.items() if k != 'sha256'}, domain='TSASA-CONSTRUCTION-EXPERIMENT-v1')
        self.assertIn('summary', verify.verify_experiment(data, replay=False))

    def test_rehashed_trial_with_stale_receipt_fails(self):
        data = self.artifact()
        trial = data['trials'][0]
        trial['rows'][0]['brier_loss'] += .01
        trial['sha256'] = object_sha256({k:v for k,v in trial.items() if k != 'sha256'}, domain='TSASA-CONSTRUCTION-TRIAL-v1')
        data['summary'] = summarize(data['trials'])
        data['sha256'] = object_sha256({k:v for k,v in data.items() if k != 'sha256'}, domain='TSASA-CONSTRUCTION-EXPERIMENT-v1')
        self.assertIn('receipt_links', verify.verify_experiment(data, replay=False))

    def test_missing_trial_fails_even_if_rehashed(self):
        data = self.artifact()
        data['trials'] = []
        data['sha256'] = object_sha256({k:v for k,v in data.items() if k != 'sha256'}, domain='TSASA-CONSTRUCTION-EXPERIMENT-v1')
        self.assertIn('run_inventory', verify.verify_experiment(data, replay=False))
