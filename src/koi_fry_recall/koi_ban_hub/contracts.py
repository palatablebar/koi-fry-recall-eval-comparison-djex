"""Data contracts and observer protocol for quarantine edition versioning and cache broadcast."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class CacheInvalidationObserver(Protocol):
    """Downstream module contract notified when active quarantine config_hash changes."""

    module_name: str

    def invalidate_config_cache(self, config_hash: str, version: int) -> int:
        """Clear cached state bound to prior config_hash and rebind to the new version."""
        ...


@dataclass(frozen=True)
class InvalidationReceipt:
    """Audit receipt returned by a downstream observer upon cache invalidation."""

    target_module: str
    version: int
    config_hash: str
    invalidated_entries: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize invalidation receipt."""
        return {
            "target_module": self.target_module,
            "version": self.version,
            "config_hash": self.config_hash,
            "invalidated_entries": self.invalidated_entries,
        }


@dataclass(frozen=True)
class BanEditionState:
    """Current active quarantine edition snapshot and edition history."""

    active_version: int
    edition_tag: str
    config_hash: str
    rules_count: int
    rules: tuple[dict[str, Any], ...]
    ips_config: dict[str, Any]
    history: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    recent_invalidations: tuple[dict[str, Any], ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        """Serialize active ban edition state."""
        return {
            "active_version": self.active_version,
            "edition_tag": self.edition_tag,
            "config_hash": self.config_hash,
            "rules_count": self.rules_count,
            "rules": list(self.rules),
            "ips_config": dict(self.ips_config),
            "history": list(self.history),
            "recent_invalidations": list(self.recent_invalidations),
        }


@dataclass(frozen=True)
class BanPublishOutcome:
    """Outcome of a quarantine rule publish or rollback transaction."""

    operation: str
    active_version: int
    edition_tag: str
    config_hash: str
    rolled_back_from: int | None
    invalidation_receipts: tuple[InvalidationReceipt, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize publish/rollback result and invalidation receipts."""
        return {
            "operation": self.operation,
            "active_version": self.active_version,
            "edition_tag": self.edition_tag,
            "config_hash": self.config_hash,
            "rolled_back_from": self.rolled_back_from,
            "invalidation_receipts": [r.to_dict() for r in self.invalidation_receipts],
        }
