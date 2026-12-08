"""Optimistic-locked quarantine ban edition manager and downstream cache invalidation broadcaster."""

from __future__ import annotations

from typing import Any, Iterable

from ..koi_wal_vault import (
    EditionNotFoundError,
    KoiWalVault,
    StaleEditionConflictError,
    StoredEdition,
)
from .contracts import (
    BanEditionState,
    BanPublishOutcome,
    CacheInvalidationObserver,
    InvalidationReceipt,
)


VALID_TIERS = {"QUARANTINE_BAN", "HEATWAVE_OXYGEN_STOP", "AIRPORT_CURFEW", "GRADE_PREF"}


class KoiBanHubService:
    """Publishes and rolls back quarantine/heatwave rules using SQLite WAL optimistic locking."""

    def __init__(
        self,
        vault: KoiWalVault,
        observers: Iterable[CacheInvalidationObserver] | None = None,
    ) -> None:
        self._vault = vault
        self._observers: list[CacheInvalidationObserver] = []
        for obs in observers or ():
            self.register_observer(obs)

    def register_observer(self, observer: CacheInvalidationObserver) -> None:
        """Attach a downstream cache observer notified on every committed edition change."""
        if observer not in self._observers:
            self._observers.append(observer)

    @property
    def observer_names(self) -> list[str]:
        """Return registered observer module names."""
        return [obs.module_name for obs in self._observers]

    @staticmethod
    def validate_rules_payload(rules: list[dict[str, Any]]) -> None:
        """Validate quarantine rules structure before entering BEGIN IMMEDIATE transaction."""
        if not isinstance(rules, list) or not rules:
            raise ValueError("rules must be a non-empty list of rule objects")
        seen_ids: set[str] = set()
        for idx, rule in enumerate(rules):
            if not isinstance(rule, dict):
                raise ValueError(f"Rule at index {idx} must be a JSON object")
            rule_id = str(rule.get("rule_id") or "").strip()
            tier = str(rule.get("tier") or "").upper()
            if not rule_id:
                raise ValueError(f"Rule at index {idx} is missing rule_id")
            if rule_id in seen_ids:
                raise ValueError(f"Duplicate rule_id in ruleset: {rule_id}")
            seen_ids.add(rule_id)
            if tier not in VALID_TIERS:
                raise ValueError(f"Unsupported tier {tier!r} on rule {rule_id}")

    def bootstrap_policy(
        self,
        edition_tag: str,
        rules: list[dict[str, Any]],
        ips_config: dict[str, Any],
        note: str = "Initial quarantine policy",
    ) -> StoredEdition:
        """Seed initial edition if empty and synchronize all registered observers."""
        self.validate_rules_payload(rules)
        edition = self._vault.seed_initial_edition(
            edition_tag=edition_tag,
            rules=rules,
            ips_config=ips_config,
            note=note,
        )
        self._sync_observers(edition, record_events=False)
        return edition

    def get_state(self) -> BanEditionState:
        """Return current active edition, full version history, and recent invalidation logs."""
        active = self._vault.get_active_edition()
        if active is None:
            raise RuntimeError("Quarantine ban hub has not been bootstrapped with an active edition")
        editions = self._vault.list_editions()
        history = tuple(
            {
                "version": ed.version,
                "edition_tag": ed.edition_tag,
                "config_hash": ed.config_hash,
                "rules_count": len(ed.rules),
                "note": ed.note,
                "created_at": ed.created_at,
                "rolled_back_from": ed.rolled_back_from,
            }
            for ed in editions
        )
        invalidations = tuple(self._vault.list_invalidations(limit=25))
        return BanEditionState(
            active_version=active.version,
            edition_tag=active.edition_tag,
            config_hash=active.config_hash,
            rules_count=len(active.rules),
            rules=tuple(active.rules),
            ips_config=dict(active.ips_config),
            history=history,
            recent_invalidations=invalidations,
        )

    def publish_edition(
        self,
        expected_version: int,
        edition_tag: str,
        rules: list[dict[str, Any]],
        ips_config: dict[str, Any] | None = None,
        note: str = "",
    ) -> BanPublishOutcome:
        """Atomically publish a new quarantine edition and broadcast cache invalidation."""
        self.validate_rules_payload(rules)
        current = self._vault.get_active_edition()
        effective_ips = ips_config if ips_config is not None else (dict(current.ips_config) if current else {})
        edition = self._vault.publish_edition(
            expected_version=int(expected_version),
            edition_tag=str(edition_tag).strip(),
            rules=rules,
            ips_config=effective_ips,
            note=note,
        )
        receipts = self._sync_observers(edition, record_events=True)
        return BanPublishOutcome(
            operation="publish",
            active_version=edition.version,
            edition_tag=edition.edition_tag,
            config_hash=edition.config_hash,
            rolled_back_from=edition.rolled_back_from,
            invalidation_receipts=receipts,
        )

    def rollback_edition(
        self,
        target_version: int,
        expected_version: int,
        note: str = "",
    ) -> BanPublishOutcome:
        """Atomically roll back to a prior edition under optimistic lock and invalidate caches."""
        edition = self._vault.rollback_to_version(
            target_version=int(target_version),
            expected_version=int(expected_version),
            note=note,
        )
        receipts = self._sync_observers(edition, record_events=True)
        return BanPublishOutcome(
            operation="rollback",
            active_version=edition.version,
            edition_tag=edition.edition_tag,
            config_hash=edition.config_hash,
            rolled_back_from=edition.rolled_back_from,
            invalidation_receipts=receipts,
        )

    def _sync_observers(self, edition: StoredEdition, record_events: bool) -> tuple[InvalidationReceipt, ...]:
        receipts: list[InvalidationReceipt] = []
        for obs in self._observers:
            if hasattr(obs, "update_rules"):
                obs.update_rules(edition.rules, edition.config_hash, edition.version, clear_cache=False)
            elif hasattr(obs, "update_profile"):
                obs.update_profile(edition.ips_config, edition.config_hash, edition.version, clear_cache=False)
            evicted = int(obs.invalidate_config_cache(edition.config_hash, edition.version))
            if record_events:
                self._vault.record_invalidation(
                    version=edition.version,
                    config_hash=edition.config_hash,
                    target_module=obs.module_name,
                    invalidated_entries=evicted,
                )
            receipts.append(
                InvalidationReceipt(
                    target_module=obs.module_name,
                    version=edition.version,
                    config_hash=edition.config_hash,
                    invalidated_entries=evicted,
                )
            )
        return tuple(receipts)


__all__ = [
    "EditionNotFoundError",
    "KoiBanHubService",
    "StaleEditionConflictError",
]
