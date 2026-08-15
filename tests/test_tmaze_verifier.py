from __future__ import annotations

import unittest

from tsasa.tmaze_verifier import run_standard_verifier


class TMazeVerifierTests(unittest.TestCase):
    def test_small_run_selects_persistent_cue(self) -> None:
        result = run_standard_verifier(
            seed=20260814,
            proposal_episodes=4096,
            verification_episodes=16384,
        )
        self.assertEqual(result["selected_program"]["name"], "persistent-initial-cue")
        self.assertEqual(result["selected_decision"]["decision"], "repair")


if __name__ == "__main__":
    unittest.main()
