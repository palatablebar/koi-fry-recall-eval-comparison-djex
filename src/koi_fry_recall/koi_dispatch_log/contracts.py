"""Data contracts for SHA-256 chained quarantine interception and release vouchers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class DispatchVoucherRecord:
    """Single immutable voucher entry stored in the hash-chained ledger."""

    seq: int
    voucher_id: str
    request_id: str
    config_hash: str
    decision: str
    reason_codes: tuple[str, ...]
    payload_hash: str
    prev_hash: str
    entry_hash: str
    created_at: str

    @classmethod
    def from_mapping(cls, raw: dict[str, Any]) -> "DispatchVoucherRecord":
        """Build DispatchVoucherRecord from database row mapping."""
        return cls(
            seq=int(raw["seq"]),
            voucher_id=str(raw["voucher_id"]),
            request_id=str(raw["request_id"]),
            config_hash=str(raw["config_hash"]),
            decision=str(raw["decision"]),
            reason_codes=tuple(str(c) for c in raw.get("reason_codes", ())),
            payload_hash=str(raw["payload_hash"]),
            prev_hash=str(raw["prev_hash"]),
            entry_hash=str(raw["entry_hash"]),
            created_at=str(raw["created_at"]),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize voucher link into JSON-ready mapping."""
        return {
            "seq": self.seq,
            "voucher_id": self.voucher_id,
            "request_id": self.request_id,
            "config_hash": self.config_hash,
            "decision": self.decision,
            "reason_codes": list(self.reason_codes),
            "payload_hash": self.payload_hash,
            "prev_hash": self.prev_hash,
            "entry_hash": self.entry_hash,
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class ChainVerificationResult:
    """Integrity audit report across the full SHA-256 dispatch ledger."""

    valid: bool
    total_links: int
    head_hash: str
    broken_seq: int | None
    failure_reason: str | None
    bound_config_hash: str
    cache_hit: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize chain verification status."""
        return {
            "valid": self.valid,
            "total_links": self.total_links,
            "head_hash": self.head_hash,
            "broken_seq": self.broken_seq,
            "failure_reason": self.failure_reason,
            "bound_config_hash": self.bound_config_hash,
            "cache_hit": self.cache_hit,
        }
