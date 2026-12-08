"""SHA-256 hash-chain dispatch ledger with config_hash cache binding and atomic JSON export."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any
from uuid import uuid4

from ..koi_wal_vault import (
    GENESIS_CHAIN_HASH,
    KoiWalVault,
    atomic_write_json,
    canonical_json,
)
from .contracts import ChainVerificationResult, DispatchVoucherRecord


VALID_DECISIONS = {"RELEASED", "BLOCKED", "OOD_REJECTED", "PARTIAL"}


class KoiDispatchLogService:
    """Records tamper-evident quarantine/release vouchers and verifies full chain integrity."""

    module_name = "koi_dispatch_log"

    def __init__(
        self,
        vault: KoiWalVault,
        config_hash: str = "bootstrap",
        version: int = 1,
    ) -> None:
        self._vault = vault
        self._config_hash = config_hash
        self._version = version
        self._summary_cache: dict[str, ChainVerificationResult] = {}
        self._voucher_cache: dict[str, list[DispatchVoucherRecord]] = {}
        self.cache_hits = 0
        self.cache_invalidations = 0

    @property
    def bound_config_hash(self) -> str:
        """Return currently bound policy configuration hash."""
        return self._config_hash

    def invalidate_config_cache(self, config_hash: str, version: int) -> int:
        """Invalidate cached chain summaries and voucher views when policy config_hash changes."""
        evicted = len(self._summary_cache) + len(self._voucher_cache)
        self._summary_cache.clear()
        self._voucher_cache.clear()
        self._config_hash = config_hash
        self._version = version
        self.cache_invalidations += 1
        return evicted

    def record_voucher(
        self,
        request_id: str,
        decision: str,
        reason_codes: list[str] | tuple[str, ...],
        payload: dict[str, Any],
        config_hash: str | None = None,
        voucher_id: str | None = None,
    ) -> DispatchVoucherRecord:
        """Append a signed SHA-256 voucher link and invalidate stale read caches."""
        norm_decision = str(decision).upper()
        if norm_decision not in VALID_DECISIONS:
            raise ValueError(f"Unsupported dispatch decision {decision!r}")
        active_hash = config_hash or self._config_hash
        vid = voucher_id or f"VCH-{uuid4().hex[:12].upper()}"
        payload_hash = hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()
        row = self._vault.append_dispatch_link(
            voucher_id=vid,
            request_id=request_id,
            config_hash=active_hash,
            decision=norm_decision,
            reason_codes=list(reason_codes),
            payload_hash=payload_hash,
        )
        # Invalidate in-memory read cache after new write
        self._summary_cache.clear()
        self._voucher_cache.clear()
        return DispatchVoucherRecord.from_mapping(row)

    def list_vouchers(self) -> list[DispatchVoucherRecord]:
        """Return all dispatch vouchers, utilizing config_hash-bound cache when warm."""
        cached = self._voucher_cache.get(self._config_hash)
        if cached is not None:
            return list(cached)
        rows = self._vault.list_dispatch_links()
        records = [DispatchVoucherRecord.from_mapping(r) for r in rows]
        self._voucher_cache[self._config_hash] = records
        return list(records)

    def verify_chain(self) -> ChainVerificationResult:
        """Walk the entire ledger from genesis and verify SHA-256 linkage and payload digests."""
        cached = self._summary_cache.get(self._config_hash)
        if cached is not None:
            self.cache_hits += 1
            return ChainVerificationResult(
                valid=cached.valid,
                total_links=cached.total_links,
                head_hash=cached.head_hash,
                broken_seq=cached.broken_seq,
                failure_reason=cached.failure_reason,
                bound_config_hash=cached.bound_config_hash,
                cache_hit=True,
            )

        rows = self._vault.list_dispatch_links()
        expected_prev = GENESIS_CHAIN_HASH
        head_hash = GENESIS_CHAIN_HASH

        for row in rows:
            seq = int(row["seq"])
            if str(row["prev_hash"]) != expected_prev:
                res = ChainVerificationResult(
                    valid=False,
                    total_links=len(rows),
                    head_hash=head_hash,
                    broken_seq=seq,
                    failure_reason=f"prev_hash mismatch at seq={seq}",
                    bound_config_hash=self._config_hash,
                    cache_hit=False,
                )
                self._summary_cache[self._config_hash] = res
                return res

            material = {
                "voucher_id": str(row["voucher_id"]),
                "request_id": str(row["request_id"]),
                "config_hash": str(row["config_hash"]),
                "decision": str(row["decision"]),
                "reason_codes": sorted(set(row["reason_codes"])),
                "payload_hash": str(row["payload_hash"]),
                "prev_hash": str(row["prev_hash"]),
            }
            recomputed = hashlib.sha256(canonical_json(material).encode("utf-8")).hexdigest()
            if recomputed != str(row["entry_hash"]):
                res = ChainVerificationResult(
                    valid=False,
                    total_links=len(rows),
                    head_hash=head_hash,
                    broken_seq=seq,
                    failure_reason=f"entry_hash tamper detected at seq={seq}",
                    bound_config_hash=self._config_hash,
                    cache_hit=False,
                )
                self._summary_cache[self._config_hash] = res
                return res

            expected_prev = str(row["entry_hash"])
            head_hash = expected_prev

        res = ChainVerificationResult(
            valid=True,
            total_links=len(rows),
            head_hash=head_hash,
            broken_seq=None,
            failure_reason=None,
            bound_config_hash=self._config_hash,
            cache_hit=False,
        )
        self._summary_cache[self._config_hash] = res
        return res

    def export_chain_atomic(self, target_path: str | Path) -> Path:
        """Atomically export the verified hash chain and vouchers to JSON using fsync + os.replace."""
        verification = self.verify_chain()
        vouchers = [v.to_dict() for v in self.list_vouchers()]
        bundle = {
            "bound_config_hash": self._config_hash,
            "bound_version": self._version,
            "verification": verification.to_dict(),
            "vouchers": vouchers,
        }
        return atomic_write_json(target_path, bundle)
