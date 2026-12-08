"""SQLite WAL vault for quarantine edition locking, invalidation logs, and dispatch chain storage."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


GENESIS_CHAIN_HASH = "0" * 64


class VaultError(RuntimeError):
    """Base error for WAL vault persistence."""


class StaleEditionConflictError(VaultError):
    """Raised when an optimistic-lock expected_version does not match active_version."""

    def __init__(self, expected_version: int, active_version: int) -> None:
        super().__init__(
            f"Stale edition conflict: expected version {expected_version}, active version is {active_version}"
        )
        self.expected_version = expected_version
        self.active_version = active_version


class EditionNotFoundError(VaultError):
    """Raised when requesting a rollback to an unknown edition version."""


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def canonical_json(payload: Any) -> str:
    """Serialize any JSON-compatible value deterministically for hashing."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def compute_config_hash(rules: list[dict[str, Any]], ips_config: dict[str, Any] | None = None) -> str:
    """Compute a deterministic SHA-256 hash for quarantine rules and IPS parameters."""
    normalized_rules = sorted(
        rules,
        key=lambda item: (str(item.get("tier", "")), -int(item.get("sub_priority", 0)), str(item.get("rule_id", ""))),
    )
    digest_body = {
        "rules": normalized_rules,
        "ips_config": ips_config or {},
    }
    return hashlib.sha256(canonical_json(digest_body).encode("utf-8")).hexdigest()


def atomic_write_json(target_path: str | Path, payload: Any) -> Path:
    """Write JSON atomically using temporary file creation, flush, fsync, and os.replace."""
    dest = Path(target_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp", dir=str(dest.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, dest)
        return dest
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


@dataclass(frozen=True)
class StoredEdition:
    """Immutable snapshot of a stored quarantine ban policy edition."""

    version: int
    edition_tag: str
    config_hash: str
    rules: list[dict[str, Any]]
    ips_config: dict[str, Any]
    note: str
    created_at: str
    rolled_back_from: int | None = None


class KoiWalVault:
    """SQLite WAL storage backend enforcing BEGIN IMMEDIATE optimistic concurrency."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    @contextmanager
    def immediate_tx(self) -> Iterator[sqlite3.Connection]:
        """Acquire a SQLite BEGIN IMMEDIATE write lock and commit or roll back cleanly."""
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            yield conn
            conn.execute("COMMIT")
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self.immediate_tx() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ban_editions (
                    version INTEGER PRIMARY KEY,
                    edition_tag TEXT NOT NULL UNIQUE,
                    config_hash TEXT NOT NULL,
                    rules_json TEXT NOT NULL,
                    ips_config_json TEXT NOT NULL,
                    note TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    rolled_back_from INTEGER
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ban_active_pointer (
                    singleton_id INTEGER PRIMARY KEY CHECK (singleton_id = 1),
                    active_version INTEGER NOT NULL,
                    active_config_hash TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS invalidation_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    version INTEGER NOT NULL,
                    config_hash TEXT NOT NULL,
                    target_module TEXT NOT NULL,
                    invalidated_entries INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS dispatch_chain (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    voucher_id TEXT NOT NULL UNIQUE,
                    request_id TEXT NOT NULL,
                    config_hash TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    reason_codes_json TEXT NOT NULL,
                    payload_hash TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    entry_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )

    def seed_initial_edition(
        self,
        edition_tag: str,
        rules: list[dict[str, Any]],
        ips_config: dict[str, Any],
        note: str = "Bootstrap policy edition",
    ) -> StoredEdition:
        """Insert version 1 if no active edition exists yet; otherwise return the active edition."""
        with self.immediate_tx() as conn:
            ptr = conn.execute("SELECT active_version FROM ban_active_pointer WHERE singleton_id = 1").fetchone()
            if ptr is not None:
                row = conn.execute(
                    "SELECT * FROM ban_editions WHERE version = ?",
                    (int(ptr["active_version"]),),
                ).fetchone()
                return self._row_to_edition(row)
            cfg_hash = compute_config_hash(rules, ips_config)
            now = utc_now_iso()
            conn.execute(
                """
                INSERT INTO ban_editions (
                    version, edition_tag, config_hash, rules_json, ips_config_json, note, created_at, rolled_back_from
                ) VALUES (?, ?, ?, ?, ?, ?, ?, NULL)
                """,
                (1, edition_tag, cfg_hash, canonical_json(rules), canonical_json(ips_config), note, now),
            )
            conn.execute(
                """
                INSERT INTO ban_active_pointer (singleton_id, active_version, active_config_hash, updated_at)
                VALUES (1, 1, ?, ?)
                """,
                (cfg_hash, now),
            )
            row = conn.execute("SELECT * FROM ban_editions WHERE version = 1").fetchone()
            return self._row_to_edition(row)

    def get_active_edition(self) -> StoredEdition | None:
        """Fetch the currently active quarantine edition without acquiring a write lock."""
        conn = self._connect()
        try:
            ptr = conn.execute("SELECT active_version FROM ban_active_pointer WHERE singleton_id = 1").fetchone()
            if ptr is None:
                return None
            row = conn.execute(
                "SELECT * FROM ban_editions WHERE version = ?",
                (int(ptr["active_version"]),),
            ).fetchone()
            return self._row_to_edition(row) if row is not None else None
        finally:
            conn.close()

    def list_editions(self) -> list[StoredEdition]:
        """Return all persisted quarantine editions ordered by ascending version."""
        conn = self._connect()
        try:
            rows = conn.execute("SELECT * FROM ban_editions ORDER BY version ASC").fetchall()
            return [self._row_to_edition(row) for row in rows]
        finally:
            conn.close()

    def publish_edition(
        self,
        expected_version: int,
        edition_tag: str,
        rules: list[dict[str, Any]],
        ips_config: dict[str, Any],
        note: str = "",
        rolled_back_from: int | None = None,
    ) -> StoredEdition:
        """Publish a new monotonic edition inside BEGIN IMMEDIATE, rejecting stale expected_version."""
        with self.immediate_tx() as conn:
            ptr = conn.execute("SELECT active_version FROM ban_active_pointer WHERE singleton_id = 1").fetchone()
            active_ver = int(ptr["active_version"]) if ptr is not None else 0
            if expected_version != active_ver:
                raise StaleEditionConflictError(expected_version, active_ver)
            max_row = conn.execute("SELECT COALESCE(MAX(version), 0) AS max_ver FROM ban_editions").fetchone()
            next_version = int(max_row["max_ver"]) + 1
            cfg_hash = compute_config_hash(rules, ips_config)
            now = utc_now_iso()
            final_tag = edition_tag or f"edition-v{next_version}"
            existing_tag = conn.execute(
                "SELECT 1 FROM ban_editions WHERE edition_tag = ?",
                (final_tag,),
            ).fetchone()
            if existing_tag is not None:
                final_tag = f"{final_tag}-v{next_version}"
            conn.execute(
                """
                INSERT INTO ban_editions (
                    version, edition_tag, config_hash, rules_json, ips_config_json, note, created_at, rolled_back_from
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    next_version,
                    final_tag,
                    cfg_hash,
                    canonical_json(rules),
                    canonical_json(ips_config),
                    note,
                    now,
                    rolled_back_from,
                ),
            )
            conn.execute(
                """
                INSERT INTO ban_active_pointer (singleton_id, active_version, active_config_hash, updated_at)
                VALUES (1, ?, ?, ?)
                ON CONFLICT(singleton_id) DO UPDATE SET
                    active_version = excluded.active_version,
                    active_config_hash = excluded.active_config_hash,
                    updated_at = excluded.updated_at
                """,
                (next_version, cfg_hash, now),
            )
            row = conn.execute("SELECT * FROM ban_editions WHERE version = ?", (next_version,)).fetchone()
            return self._row_to_edition(row)

    def rollback_to_version(self, target_version: int, expected_version: int, note: str = "") -> StoredEdition:
        """Create a new monotonic edition restoring a historical target_version ruleset."""
        with self.immediate_tx() as conn:
            ptr = conn.execute("SELECT active_version FROM ban_active_pointer WHERE singleton_id = 1").fetchone()
            active_ver = int(ptr["active_version"]) if ptr is not None else 0
            if expected_version != active_ver:
                raise StaleEditionConflictError(expected_version, active_ver)
            target_row = conn.execute("SELECT * FROM ban_editions WHERE version = ?", (target_version,)).fetchone()
            if target_row is None:
                raise EditionNotFoundError(f"Quarantine edition version {target_version} does not exist")
            target_ed = self._row_to_edition(target_row)
            max_row = conn.execute("SELECT COALESCE(MAX(version), 0) AS max_ver FROM ban_editions").fetchone()
            next_version = int(max_row["max_ver"]) + 1
            now = utc_now_iso()
            rollback_tag = f"{target_ed.edition_tag}-rollback-v{next_version}"
            rollback_note = note or f"Rollback to v{target_version} ({target_ed.edition_tag})"
            conn.execute(
                """
                INSERT INTO ban_editions (
                    version, edition_tag, config_hash, rules_json, ips_config_json, note, created_at, rolled_back_from
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    next_version,
                    rollback_tag,
                    target_ed.config_hash,
                    canonical_json(target_ed.rules),
                    canonical_json(target_ed.ips_config),
                    rollback_note,
                    now,
                    target_version,
                ),
            )
            conn.execute(
                """
                UPDATE ban_active_pointer
                SET active_version = ?, active_config_hash = ?, updated_at = ?
                WHERE singleton_id = 1
                """,
                (next_version, target_ed.config_hash, now),
            )
            row = conn.execute("SELECT * FROM ban_editions WHERE version = ?", (next_version,)).fetchone()
            return self._row_to_edition(row)

    def record_invalidation(self, version: int, config_hash: str, target_module: str, invalidated_entries: int) -> None:
        """Persist a downstream module cache-invalidation audit row."""
        with self.immediate_tx() as conn:
            conn.execute(
                """
                INSERT INTO invalidation_events (version, config_hash, target_module, invalidated_entries, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (version, config_hash, target_module, invalidated_entries, utc_now_iso()),
            )

    def list_invalidations(self, limit: int = 50) -> list[dict[str, Any]]:
        """List recent cache invalidation audit records."""
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT * FROM invalidation_events ORDER BY event_id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(row) for row in rows]
        finally:
            conn.close()

    def append_dispatch_link(
        self,
        voucher_id: str,
        request_id: str,
        config_hash: str,
        decision: str,
        reason_codes: list[str],
        payload_hash: str,
    ) -> dict[str, Any]:
        """Append a SHA-256 hash-chained voucher link inside a BEGIN IMMEDIATE transaction."""
        with self.immediate_tx() as conn:
            last = conn.execute("SELECT entry_hash FROM dispatch_chain ORDER BY seq DESC LIMIT 1").fetchone()
            prev_hash = str(last["entry_hash"]) if last is not None else GENESIS_CHAIN_HASH
            normalized_reasons = sorted(set(reason_codes))
            created_at = utc_now_iso()
            link_material = {
                "voucher_id": voucher_id,
                "request_id": request_id,
                "config_hash": config_hash,
                "decision": decision,
                "reason_codes": normalized_reasons,
                "payload_hash": payload_hash,
                "prev_hash": prev_hash,
            }
            entry_hash = hashlib.sha256(canonical_json(link_material).encode("utf-8")).hexdigest()
            conn.execute(
                """
                INSERT INTO dispatch_chain (
                    voucher_id, request_id, config_hash, decision, reason_codes_json,
                    payload_hash, prev_hash, entry_hash, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    voucher_id,
                    request_id,
                    config_hash,
                    decision,
                    canonical_json(normalized_reasons),
                    payload_hash,
                    prev_hash,
                    entry_hash,
                    created_at,
                ),
            )
            row = conn.execute("SELECT * FROM dispatch_chain WHERE voucher_id = ?", (voucher_id,)).fetchone()
            return self._row_to_dispatch_link(row)

    def list_dispatch_links(self) -> list[dict[str, Any]]:
        """Read all dispatch voucher links in sequence order."""
        conn = self._connect()
        try:
            rows = conn.execute("SELECT * FROM dispatch_chain ORDER BY seq ASC").fetchall()
            return [self._row_to_dispatch_link(row) for row in rows]
        finally:
            conn.close()

    @staticmethod
    def _row_to_edition(row: sqlite3.Row) -> StoredEdition:
        return StoredEdition(
            version=int(row["version"]),
            edition_tag=str(row["edition_tag"]),
            config_hash=str(row["config_hash"]),
            rules=json.loads(str(row["rules_json"])),
            ips_config=json.loads(str(row["ips_config_json"])),
            note=str(row["note"]),
            created_at=str(row["created_at"]),
            rolled_back_from=int(row["rolled_back_from"]) if row["rolled_back_from"] is not None else None,
        )

    @staticmethod
    def _row_to_dispatch_link(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "seq": int(row["seq"]),
            "voucher_id": str(row["voucher_id"]),
            "request_id": str(row["request_id"]),
            "config_hash": str(row["config_hash"]),
            "decision": str(row["decision"]),
            "reason_codes": json.loads(str(row["reason_codes_json"])),
            "payload_hash": str(row["payload_hash"]),
            "prev_hash": str(row["prev_hash"]),
            "entry_hash": str(row["entry_hash"]),
            "created_at": str(row["created_at"]),
        }
