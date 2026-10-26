import unittest
from research import run

class ProtocolTests(unittest.TestCase):
    def test_duplicate_or_development_seeds_rejected(self):
        base = {'seeds': [30001, 30002], 'development_seeds': [20001, 20002],
                'scenarios': ['parity'], 'proposal_n': 512, 'verify_n': 512,
                'evaluation_n': 512, 'global_delta': .01, 'scarce_n': 64}
        run.validate_protocol(base)
        for seeds in ([30001, 30001], [20001], []):
            with self.assertRaises(ValueError):
                run.validate_protocol(dict(base, seeds=seeds))

    def test_protocol_hash_must_match_before_execution(self):
        with self.assertRaises(ValueError):
            run.check_protocol(b'{}', '0' * 64)

    def test_sign_test_and_uncertainty(self):
        s = run.paired_summary([.4] * 20)
        self.assertEqual(s['positive'], 20)
        self.assertAlmostEqual(s['one_sided_sign_p'], 2 ** -20)
        self.assertEqual(s['mean'], .4)
        self.assertEqual(s['seed_sd'], 0)
        self.assertEqual(run.paired_summary([0.] * 20)['one_sided_sign_p'], 1.)
