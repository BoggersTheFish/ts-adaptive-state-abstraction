from __future__ import annotations

import argparse

from .sealed import run_sealed


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="TS Adaptive State Abstraction")
    parser.add_argument("command", choices=("sealed",))
    parser.add_argument("--protocol", default="protocol/evaluation.json")
    args = parser.parse_args(argv)
    if args.command == "sealed":
        result = run_sealed(args.protocol)
        print(result["result_sha256"])
