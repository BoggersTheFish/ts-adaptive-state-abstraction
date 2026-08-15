from __future__ import annotations

import unittest

from tsasa.lifecycle import run_switching_lifecycle
from tsasa.receipts import verify_chain_dict


class LifecycleTests(unittest.TestCase):
    def test_repair_retire_restore(self) -> None:
        result = run_switching_lifecycle(seed=20260814)
        self.assertEqual(result["final_program"]["name"], "persistent-initial-cue")
        self.assertTrue(verify_chain_dict(result["receipt_chain"]))
        self.assertEqual(result["receipt_chain"]["count"], 4)


if __name__ == "__main__":
    unittest.main()
