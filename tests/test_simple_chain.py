from __future__ import annotations

import unittest

from tsasa.simple_chain import run_simple_chain


class SimpleChainTests(unittest.TestCase):
    def test_clock_is_certified(self) -> None:
        result = run_simple_chain(seed=20260814, proposal_episodes=1024, verification_episodes=32768)
        self.assertEqual(result["decision"]["decision"], "repair")
        self.assertGreater(
            result["next_reward_brier_loss"]["current_observation"],
            result["next_reward_brier_loss"]["elapsed_clock"] + 0.08,
        )


if __name__ == "__main__":
    unittest.main()
