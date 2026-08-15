#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

from tsasa.benchmark import run_tmaze_matrix


def main() -> None:
    result = run_tmaze_matrix(seeds=(11, 23, 47), status="development")
    target = Path("artifacts/development/tmaze-policy-matrix.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(target)
    print(result["result_sha256"])


if __name__ == "__main__":
    main()
