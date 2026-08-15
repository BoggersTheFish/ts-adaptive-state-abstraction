#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

from tsasa.sealed import run_sealed


def main() -> None:
    result = run_sealed("protocol/evaluation.json")
    target = Path("artifacts/sealed/result.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(target)
    print(result["result_sha256"])
    print("primary_gates_passed", result["primary_gates"]["passed"])


if __name__ == "__main__":
    main()
