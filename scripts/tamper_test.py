#!/usr/bin/env python3
from __future__ import annotations

import copy
import json
from pathlib import Path

from tsasa.verify import verify_artifact, verify_correction


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parent = json.loads((ROOT / "artifacts/sealed/result.json").read_text())
    correction = json.loads((ROOT / "artifacts/sealed-correction/result.json").read_text())
    altered_parent = copy.deepcopy(parent)
    altered_parent["simple_chain"]["mean_episode_gain"] = 999.0
    if verify_artifact(altered_parent, ROOT / "protocol/evaluation.json")["integrity_verified"]:
        raise RuntimeError("tampered parent was accepted")
    altered_correction = copy.deepcopy(correction)
    altered_correction["policy_matrix"]["methods"][1]["aggregate"]["mean_success_rate"] = 0.0
    if verify_correction(altered_correction, ROOT / "protocol/correction_v0_2.json")["integrity_verified"]:
        raise RuntimeError("tampered correction was accepted")
    print("tamper_test: PASS")


if __name__ == "__main__":
    main()
