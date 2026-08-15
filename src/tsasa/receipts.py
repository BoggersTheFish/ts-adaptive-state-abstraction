"""Fail-closed, domain-separated quotient receipt chain."""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from typing import Any

from .canonical import canonical_json

DOMAIN = b"TSASA-QUOTIENT-RECEIPT-v1\0"
GENESIS_HASH = "0" * 64
CHAIN_SCHEMA = "tsasa-quotient-receipt-chain-v1"
RECEIPT_SCHEMA = "tsasa-quotient-receipt-v1"


def receipt_hash(unsigned: dict[str, Any]) -> str:
    return sha256(DOMAIN + canonical_json(unsigned)).hexdigest()


def verify_chain_dict(chain: dict[str, Any]) -> bool:
    if set(chain) != {"schema", "count", "head", "verified", "receipts"}:
        return False
    if chain.get("schema") != CHAIN_SCHEMA or chain.get("verified") is not True:
        return False
    receipts = chain.get("receipts")
    if not isinstance(receipts, list) or chain.get("count") != len(receipts):
        return False
    previous = GENESIS_HASH
    for sequence, receipt in enumerate(receipts):
        if not isinstance(receipt, dict):
            return False
        required = {"schema", "sequence", "kind", "previous_hash", "payload", "hash"}
        if set(receipt) != required:
            return False
        if receipt.get("schema") != RECEIPT_SCHEMA:
            return False
        if receipt.get("sequence") != sequence or receipt.get("previous_hash") != previous:
            return False
        unsigned = {key: receipt[key] for key in required if key != "hash"}
        if receipt.get("hash") != receipt_hash(unsigned):
            return False
        previous = str(receipt["hash"])
    return chain.get("head") == previous


@dataclass
class ReceiptChain:
    receipts: list[dict[str, Any]] = field(default_factory=list)

    @property
    def head(self) -> str:
        return GENESIS_HASH if not self.receipts else str(self.receipts[-1]["hash"])

    def append(self, kind: str, payload: dict[str, Any]) -> dict[str, Any]:
        unsigned = {
            "schema": RECEIPT_SCHEMA,
            "sequence": len(self.receipts),
            "kind": kind,
            "previous_hash": self.head,
            "payload": payload,
        }
        receipt = {**unsigned, "hash": receipt_hash(unsigned)}
        self.receipts.append(receipt)
        return receipt

    def as_dict(self) -> dict[str, Any]:
        candidate = {
            "schema": CHAIN_SCHEMA,
            "count": len(self.receipts),
            "head": self.head,
            "verified": True,
            "receipts": self.receipts,
        }
        if not verify_chain_dict(candidate):
            raise RuntimeError("internal receipt chain failed verification")
        return candidate
