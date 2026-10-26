import copy
import unittest
import numpy as np
from research import construction as c
from tsasa.episode_cs import validate_prefix_code_lengths


class ConstructionTests(unittest.TestCase):
    def test_grammar_is_bounded_and_prefix_affordable(self):
        family = c.grammar()
        self.assertEqual(len(family), 300)
        self.assertEqual(len({p.name for p in family}), 300)
        self.assertGreater(validate_prefix_code_lengths([p.bits for p in family + c.baselines()]), 0)
        with self.assertRaises(ValueError):
            c.Program('unknown', 0)
        with self.assertRaises(ValueError):
            c.Program('initial', 3)

    def test_real_history_semantics_and_composition(self):
        h = np.zeros((2, 6, 3), dtype=np.int8)
        h[:, 0, 0] = [1, -1]
        h[:, 2, 0] = [-1, 1]
        h[:, 3, 0] = [1, 1]
        expected = {'initial': [1, 0], 'last': [1, 1], 'parity': [0, 0],
                    'count2': [1, 1], 'lag1': [0, 0], 'lag2': [1, 1]}
        for op, values in expected.items():
            np.testing.assert_array_equal(c.encode(c.Program(op, 0), h), values)
        p = c.Program('xor', children=(c.Program('initial', 0), c.Program('last', 0)))
        np.testing.assert_array_equal(c.encode(p, h), [0, 1])
        self.assertEqual(p.memory_bits, 2)
        np.testing.assert_array_equal(c.encode(c.Program('last', 0), np.zeros_like(h)), [0, 0])

    def test_frozen_head_handles_unseen_cells(self):
        h = np.zeros((2, 4, 3), dtype=np.int8)
        batch = c.Batch(h, np.array([0, 0]), np.array([1, 1]))
        head = c.fit(c.Program('initial', 0), batch)
        self.assertEqual(head.probabilities[1], (0.5, 0.5))
        self.assertGreater(head.probabilities[0][0], 0.5)

    def test_sample_streams_are_reproducible_and_distinct(self):
        a = c.sample('parity', n=100, seed=123, stream=0)
        b = c.sample('parity', n=100, seed=123, stream=1)
        self.assertEqual(a.digest, c.sample('parity', n=100, seed=123, stream=0).digest)
        self.assertNotEqual(a.digest, b.digest)
        self.assertEqual(a.history.shape, (100, 24, 3))
        with self.assertRaises(ValueError):
            c.sample('bad', n=1, seed=1, stream=0)

    def test_discovery_never_consumes_verification_data(self):
        proposal = c.sample('parity', n=512, seed=72, stream=0)
        selected, digest = c.discover(proposal, top_k=5)
        self.assertEqual(len(selected), 5)
        self.assertEqual((selected, digest), c.discover(proposal, top_k=5))
        self.assertTrue(any(h.program.op == 'parity' and h.program.feature == 0 for h in selected))

    def test_small_budget_abstains_and_evidence_detects_tampering(self):
        result = c.run_trial('parity', seed=73, proposal_n=256, verify_n=64,
                             evaluation_n=128, delta=0.01)
        self.assertIsNone(result['prediction_selected'])
        self.assertIsNone(result['control_selected'])
        self.assertTrue(c.verify_trial(result))
        mutated = copy.deepcopy(result)
        mutated['rows'][0]['brier_loss'] += 0.01
        self.assertFalse(c.verify_trial(mutated))
        self.assertTrue(all(r['prediction_decision']['decision'] == 'wait' for r in result['rows']))

    def test_terminal_symbol_and_bounded_counter_task(self):
        batch = c.sample('count2', n=256, seed=19, stream=0)
        self.assertTrue((batch.history[:, -1] == 0).all())
        target = c.encode(c.Program('count2', 0), batch.history)
        np.testing.assert_array_equal(batch.outcomes, batch.actions == target)

    def test_parity_certificate_improves_fresh_control(self):
        result = c.run_trial('parity', seed=75, proposal_n=512, verify_n=8192,
                             evaluation_n=1024, delta=.00005)
        self.assertEqual(result['prediction_selected']['program']['name'], 'parity:0')
        self.assertEqual(result['control_selected']['evaluation_success'], 1.)
        self.assertTrue(c.verify_trial(result))

    def test_null_never_repaired_on_deterministic_smoke_seed(self):
        result = c.run_trial('null', seed=74, proposal_n=256, verify_n=512,
                             evaluation_n=128, delta=0.01)
        self.assertIsNone(result['prediction_selected'])
        self.assertIsNone(result['control_selected'])


if __name__ == '__main__':
    unittest.main()
