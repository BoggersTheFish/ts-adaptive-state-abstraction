import copy
import unittest
import numpy as np
from audit031 import bounds
from research.construction import Batch, Program, fit, run_trial
from research.run import summarize
from tsasa.canonical import object_sha256

class BoundsTests(unittest.TestCase):
    def test_frozen_head_bounds_cover_every_binary_outcome(self):
        batch = Batch(np.zeros((4,3,3),dtype=np.int8),np.array([0,1,0,1]),np.array([0,1,0,1]))
        base=fit(Program('current'),batch); candidate=fit(Program('initial',0),batch)
        lo,hi=bounds.brier_bounds(base,candidate)
        for action in (0,1):
            for probabilities in candidate.probabilities:
                for y in (0,1):
                    gain=(base.probabilities[0][action]-y)**2-(probabilities[action]-y)**2
                    self.assertLessEqual(lo,gain);self.assertGreaterEqual(hi,gain)
        self.assertLess(hi-lo,2.)

    def test_nonfinite_scores_and_duplicate_episode_ids_rejected(self):
        for values,ids in (([float('nan')],[1]),([float('inf')],[1]),([.2,.2],[1,1])):
            with self.assertRaises(ValueError):
                bounds.gate(values,score_bounds=(-1,1),delta=.01,bits=8,episode_ids=ids)

    def test_constant_score_is_handled_without_invalid_radius(self):
        d=bounds.gate([0.]*512,score_bounds=(0.,0.),delta=.01,bits=8,episode_ids=list(range(512)))
        self.assertEqual(d['decision'],'retain')

    def test_selecting_uncertified_row_is_rejected_even_after_rehash(self):
        trial=run_trial('null',seed=17,proposal_n=64,verify_n=64,evaluation_n=64)
        data={'trials':[trial]}
        self.assertEqual(bounds.selection_failures(data),[])
        fake=copy.deepcopy(trial['rows'][0]);fake['evaluation_success']=1.
        trial['selections']['constructed_prediction']=fake;trial['prediction_selected']=fake
        self.assertIn('selection',bounds.selection_failures(data))

    def test_small_known_score_range_reduces_conservative_abstention(self):
        scores=[.09]*32768;ids=list(range(len(scores)))
        loose=bounds.gate(scores,score_bounds=(-1.,1.),delta=.01/180,bits=8,episode_ids=ids)
        tight=bounds.gate(scores,score_bounds=(-.4,.22),delta=.01/180,bits=8,episode_ids=ids)
        self.assertEqual(loose['decision'],'wait');self.assertEqual(tight['decision'],'repair')

if __name__=='__main__':unittest.main()
