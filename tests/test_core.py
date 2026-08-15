from __future__ import annotations

import copy
import unittest

from tsasa.episode_cs import triage_repair, validate_prefix_code_lengths
from tsasa.programs import tmaze_programs
from tsasa.receipts import ReceiptChain, verify_chain_dict


class CoreTests(unittest.TestCase):
    def test_tmaze_codebook_is_prefix_affordable(self) -> None:
        programs = tmaze_programs()
        slack = validate_prefix_code_lengths([item.code_length_bits for item in programs])
        self.assertGreaterEqual(slack, 0)

    def test_three_way_gate(self) -> None:
        common = dict(
            lower_bound=-1.0,
            upper_bound=1.0,
            delta=0.01,
            code_length_bits=3,
            declared_probe_count=1,
            retain_tolerance=0.02,
            repair_tolerance=0.05,
            minimum_episodes=64,
        )
        self.assertEqual(triage_repair([0.4] * 20_000, **common).decision, "repair")
        self.assertEqual(triage_repair([0.0] * 200_000, **common).decision, "retain")
        self.assertEqual(triage_repair([0.04] * 100, **common).decision, "wait")

    def test_receipts_fail_closed(self) -> None:
        chain = ReceiptChain()
        chain.append("proposal", {"candidate": "a"})
        chain.append("authorisation", {"decision": "repair"})
        serialized = chain.as_dict()
        self.assertTrue(verify_chain_dict(serialized))
        tampered = copy.deepcopy(serialized)
        tampered["receipts"][0]["payload"]["candidate"] = "b"
        self.assertFalse(verify_chain_dict(tampered))


if __name__ == "__main__":
    unittest.main()
