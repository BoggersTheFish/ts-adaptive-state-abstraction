import unittest
import jax
import numpy as np
from audit031 import tiger

class TigerTests(unittest.TestCase):
    def test_counter_consumes_public_observation_and_resets(self):
        self.assertEqual(tiger.update_counter(3,[0,1,0,0],False),4)
        self.assertEqual(tiger.update_counter(-4,[0,0,1,0],False),-4)
        self.assertEqual(tiger.update_counter(3,[1,0,0,0],True),0)

    def test_all_policy_inputs_have_equal_width(self):
        for method in ('memoryless','counter','gru','oracle'):
            env,params=tiger.build_env(method)
            obs,state=env.reset(jax.random.PRNGKey(3),params)
            self.assertEqual(obs.shape,(8,))
            self.assertTrue(np.isfinite(obs).all())
            self.assertEqual(int(params.max_steps_in_episode),64)

    def test_native_transition_accepts_traced_policy_action(self):
        env,params=tiger.build_env('counter')
        obs,state=env.reset(jax.random.PRNGKey(4),params)
        out=jax.jit(lambda key,state,action:env.step(key,state,action,params))(jax.random.PRNGKey(5),state,jax.numpy.array(0))
        self.assertEqual(out[0].shape,(8,))
        self.assertEqual(float(out[2]),-1.)

    def test_training_reward_scale_is_explicit_and_evaluation_raw(self):
        self.assertEqual(tiger.scale_training_reward(-100.,.01),-1.)
        self.assertEqual(tiger.scale_training_reward(-100.,1.),-100.)

    def test_oracle_reference_gets_native_safe_reward(self):
        result=tiger.reference('oracle',seed=41000,episodes=16)
        self.assertEqual(result['mean_return'],10.)

if __name__=='__main__':unittest.main()
