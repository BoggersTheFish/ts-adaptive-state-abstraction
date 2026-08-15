#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from tsasa.canonical import file_sha256, object_sha256


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "release/manifest.json"
EXPLICIT = {
    "CLAIM.md",
    "CITATION.cff",
    "LICENSE",
    "README.md",
    "REPRODUCE.md",
    "RESULTS.md",
    "release/REPRODUCTION_REPORT.md",
    "pyproject.toml",
    "requirements-pobax-lock.txt",
    "external/pobax-a5e1d62.bundle",
    "output/pdf/TSASA_paper_v0.2.0.pdf",
}
TREE_RULES = {
    "protocol": {".json", ".md"},
    "src": {".py"},
    "tests": {".py"},
    "scripts": {".py"},
    "artifacts": {".json"},
    "figures": {".png", ".pdf"},
    "paper": {".md", ".tex"},
}


def eligible_paths() -> list[Path]:
    paths = [ROOT / relative for relative in sorted(EXPLICIT)]
    for directory, suffixes in TREE_RULES.items():
        paths.extend(
            path
            for path in (ROOT / directory).rglob("*")
            if path.is_file()
            and path.suffix in suffixes
            and "__pycache__" not in path.parts
        )
    unique = sorted(set(paths), key=lambda path: path.relative_to(ROOT).as_posix())
    missing = [path for path in unique if not path.is_file()]
    if missing:
        raise RuntimeError(f"release inputs missing: {missing}")
    return unique


def build_manifest() -> dict[str, object]:
    files = [
        {
            "path": path.relative_to(ROOT).as_posix(),
            "size": path.stat().st_size,
            "sha256": file_sha256(path),
        }
        for path in eligible_paths()
    ]
    return {
        "schema": "tsasa-release-manifest-v1",
        "release": "0.2.0",
        "pobax_commit": "a5e1d62d14e4efe783885b9d4f19cffa2a568eec",
        "failed_parent_result_sha256": "c5e0c4bf3aedb8a305db293009c4aed27e67296b35313fb8044c23f75ed84865",
        "passing_correction_result_sha256": "5874d873c562a0c051efb02c48e8189bfc577a7f009c38f1bd1612a20daed517",
        "passing_correction_scientific_sha256": "91268e5b847845d7698a182a9e9067afaa08d941387cb5d77cbb8ddf66e2c27d",
        "file_count": len(files),
        "inventory_sha256": object_sha256(files, domain="TSASA-RELEASE-INVENTORY-v1"),
        "files": files,
    }


def verify_manifest() -> dict[str, object]:
    failures = []
    try:
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    except Exception as error:
        return {"verified": False, "failures": [f"manifest_read:{error}"]}
    expected = build_manifest()
    if manifest.get("schema") != expected["schema"]:
        failures.append("schema")
    if manifest.get("file_count") != expected["file_count"]:
        failures.append("file_count")
    if manifest.get("inventory_sha256") != expected["inventory_sha256"]:
        failures.append("inventory_sha256")
    if manifest.get("files") != expected["files"]:
        failures.append("file_inventory")
    for key in (
        "pobax_commit",
        "failed_parent_result_sha256",
        "passing_correction_result_sha256",
        "passing_correction_scientific_sha256",
    ):
        if manifest.get(key) != expected[key]:
            failures.append(key)
    return {"verified": not failures, "failures": failures, "file_count": expected["file_count"]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        result = verify_manifest()
        print(json.dumps(result, indent=2, sort_keys=True))
        if not result["verified"]:
            raise SystemExit(1)
        return
    manifest = build_manifest()
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(MANIFEST.relative_to(ROOT))
    print(manifest["inventory_sha256"])


if __name__ == "__main__":
    main()
