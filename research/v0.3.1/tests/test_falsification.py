import unittest
from tsasa.episode_cs import triage_repair
from audit031.bounds import gate

class FalsificationTests(unittest.TestCase):
    @unittest.expectedFailure
    def test_claim_without_regeneration_should_fail(self):
        # An explicit failing scientific assertion, not a product defect test:
        # repeated fair X repairs when X=+1, hence failure probability1/2.
        kwargs=dict(lower_bound=-1.,upper_bound=1.,delta=.01,code_length_bits=8,declared_probe_count=2,retain_tolerance=.02,repair_tolerance=.05,minimum_episodes=512)
        outcomes=[triage_repair([x]*32768,**kwargs).decision for x in (-1.,1.)]
        self.assertLessEqual(outcomes.count('repair')/2,.01)

    def test_guard_rejects_explicit_episode_reuse(self):
        with self.assertRaises(ValueError):
            gate([1.]*512,score_bounds=(-1,1),delta=.01,bits=8,episode_ids=['same']*512)

if __name__=='__main__':unittest.main()
