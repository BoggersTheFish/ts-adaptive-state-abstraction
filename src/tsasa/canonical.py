"""Canonical serialization and domain-separated hashes."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path
from typing import Any


def canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def object_sha256(value: Any, *, domain: str) -> str:
    return sha256(domain.encode("ascii") + b"\0" + canonical_json(value)).hexdigest()


def file_sha256(path: str | Path) -> str:
    digest = sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


NONDETERMINISTIC_KEYS = {
    "created_utc",
    "wall_seconds",
    "total_wall_seconds",
    "result_sha256",
    "scientific_sha256",
}


def scientific_projection(value: Any) -> Any:
    """Drop runtime metadata while retaining every scientific outcome."""
    if isinstance(value, dict):
        return {
            key: scientific_projection(item)
            for key, item in value.items()
            if key not in NONDETERMINISTIC_KEYS
        }
    if isinstance(value, list):
        return [scientific_projection(item) for item in value]
    if isinstance(value, tuple):
        return [scientific_projection(item) for item in value]
    return value
