from __future__ import annotations

import unittest

from tsasa.ablations import confidence_ablation


class AblationTests(unittest.TestCase):
    def test_confidence_blocks_null_overfit(self) -> None:
        result = confidence_ablation(
            trials=20, proposal_episodes=64, verification_episodes=4096, seed=55
        )
        self.assertGreater(result["greedy_in_sample_false_repairs"], 0)
        self.assertEqual(result["anytime_certified_false_repairs"], 0)


if __name__ == "__main__":
    unittest.main()
