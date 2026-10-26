import unittest
import numpy as np
from audit031 import challenge
from research.construction import encode,grammar

class ChallengeTests(unittest.TestCase):
    def test_generator_independent_streams_and_terminal_symbol(self):
        instance=challenge.instance(42001,'parity')
        a=challenge.sample(instance,128,0);b=challenge.sample(instance,128,1)
        self.assertNotEqual(a.digest,b.digest)
        self.assertEqual(a.digest,challenge.sample(instance,128,0).digest)
        self.assertTrue((a.history[:,-1]==0).all())

    def test_independent_streaming_interpreter_matches_all_programs(self):
        batch=challenge.sample(challenge.instance(42002,'xor'),16,0)
        for program in grammar():
            np.testing.assert_array_equal(challenge.reference_encode(program,batch.history),encode(program,batch.history))

    def test_regime_reversal_is_public_data_shift_not_encoder_input(self):
        spec=challenge.instance(42003,'regime')
        a=challenge.sample(spec,128,0)
        target=np.where(a.outcomes,a.actions,1-a.actions)
        self.assertEqual(a.history.ndim,3)
        self.assertTrue(np.isin(target,[0,1]).all())

    def test_sharp_and_old_views_are_separate_certified_selections(self):
        r=challenge.run('noisy20',seed=42004,proposal_n=256,verify_n=512,evaluation_n=128,delta=.00001)
        self.assertIn('old',r['selections']);self.assertIn('sharp',r['selections'])
        self.assertEqual(len(r['public_hashes']),3)
        self.assertTrue(challenge.verify_trial(r))

if __name__=='__main__':unittest.main()
