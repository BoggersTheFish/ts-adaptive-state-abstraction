from __future__ import annotations

import unittest

from tsasa.rocksample import run_rocksample_verifier


class RockSampleTests(unittest.TestCase):
    def test_public_history_memory_is_certified(self) -> None:
        result = run_rocksample_verifier(
            seed=12345, proposal_episodes=2048, verification_episodes=16384
        )
        self.assertTrue(result["map_agreement"])
        self.assertEqual(result["selected_program"]["name"], "last-rock-observation")


if __name__ == "__main__":
    unittest.main()
