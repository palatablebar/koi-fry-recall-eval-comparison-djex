"""SQLite WAL persistence for paired-evaluation resumable checkpoints and versioned reports."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from ..koi_wal_vault import utc_now_iso


class PairedEvalStore:
    """Durable storage of per-query checkpoints and the immutable, supersession-aware report history."""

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
        """Acquire a BEGIN IMMEDIATE write lock, committing on success and rolling back on failure."""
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
                CREATE TABLE IF NOT EXISTS paired_eval_runs (
                    run_id TEXT PRIMARY KEY,
                    input_fingerprint TEXT NOT NULL,
                    annotation_fingerprint TEXT NOT NULL,
                    k INTEGER NOT NULL,
                    total_unique_queries INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    completed_at TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS paired_eval_checkpoints (
                    run_id TEXT NOT NULL,
                    query_id TEXT NOT NULL,
                    occurrence_index INTEGER NOT NULL,
                    outcome_json TEXT NOT NULL,
                    scored_at TEXT NOT NULL,
                    PRIMARY KEY (run_id, query_id, occurrence_index)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS paired_eval_reports (
                    report_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    annotation_fingerprint TEXT NOT NULL,
                    input_fingerprint TEXT NOT NULL,
                    report_json TEXT NOT NULL,
                    published_at TEXT NOT NULL,
                    superseded_at TEXT,
                    superseded_by TEXT,
                    supersession_reason TEXT
                )
                """
            )

    # ------------------------------------------------------------------ runs / checkpoints

    def ensure_run(
        self,
        run_id: str,
        input_fingerprint: str,
        annotation_fingerprint: str,
        k: int,
        total_unique_queries: int,
    ) -> None:
        """Create the run row on first use; subsequent calls are idempotent."""
        with self.immediate_tx() as conn:
            existing = conn.execute(
                "SELECT input_fingerprint FROM paired_eval_runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            if existing is None:
                conn.execute(
                    """
                    INSERT INTO paired_eval_runs (
                        run_id, input_fingerprint, annotation_fingerprint, k,
                        total_unique_queries, created_at, completed_at
                    ) VALUES (?, ?, ?, ?, ?, ?, NULL)
                    """,
                    (
                        run_id,
                        input_fingerprint,
                        annotation_fingerprint,
                        k,
                        total_unique_queries,
                        utc_now_iso(),
                    ),
                )

    def find_open_run(self, input_fingerprint: str) -> dict[str, Any] | None:
        """Return the most recent run matching this exact input payload that still has unprocessed queries."""
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT * FROM paired_eval_runs WHERE input_fingerprint = ? ORDER BY created_at DESC, rowid DESC",
                (input_fingerprint,),
            ).fetchall()
            for row in rows:
                saved_count = conn.execute(
                    "SELECT COUNT(*) AS n FROM paired_eval_checkpoints WHERE run_id = ?",
                    (row["run_id"],),
                ).fetchone()["n"]
                if int(saved_count) < int(row["total_unique_queries"]):
                    return dict(row)
            return None
        finally:
            conn.close()

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        """Fetch run metadata or ``None`` when the run is unknown."""
        conn = self._connect()
        try:
            row = conn.execute("SELECT * FROM paired_eval_runs WHERE run_id = ?", (run_id,)).fetchone()
            return dict(row) if row is not None else None
        finally:
            conn.close()

    def save_checkpoint(self, run_id: str, query_id: str, occurrence_index: int, outcome: dict[str, Any]) -> None:
        """Persist one scored input occurrence. The composite primary key blocks any re-scoring."""
        with self.immediate_tx() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO paired_eval_checkpoints (
                    run_id, query_id, occurrence_index, outcome_json, scored_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (run_id, query_id, occurrence_index, json.dumps(outcome, ensure_ascii=False), utc_now_iso()),
            )

    def load_checkpoints(self, run_id: str) -> dict[tuple[str, int], dict[str, Any]]:
        """Load every saved outcome keyed by (query_id, occurrence_index) for exact resume."""
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT query_id, occurrence_index, outcome_json FROM paired_eval_checkpoints WHERE run_id = ?",
                (run_id,),
            ).fetchall()
            return {
                (str(row["query_id"]), int(row["occurrence_index"])): json.loads(str(row["outcome_json"]))
                for row in rows
            }
        finally:
            conn.close()

    def mark_run_completed(self, run_id: str) -> None:
        """Stamp the run as fully processed once every unique query has a checkpoint."""
        with self.immediate_tx() as conn:
            conn.execute(
                "UPDATE paired_eval_runs SET completed_at = ? WHERE run_id = ?",
                (utc_now_iso(), run_id),
            )

    # ------------------------------------------------------------------ reports

    def insert_report(self, report: dict[str, Any]) -> None:
        """Persist a published report snapshot and supersede every prior active report atomically."""
        now = utc_now_iso()
        with self.immediate_tx() as conn:
            conn.execute(
                """
                UPDATE paired_eval_reports
                SET status = 'SUPERSEDED',
                    superseded_at = ?,
                    superseded_by = ?,
                    supersession_reason = ?
                WHERE status IN ('PROVISIONAL', 'FINAL')
                """,
                (now, report["report_id"], report["supersession_reason"]),
            )
            conn.execute(
                """
                INSERT INTO paired_eval_reports (
                    report_id, run_id, status, annotation_fingerprint, input_fingerprint,
                    report_json, published_at, superseded_at, superseded_by, supersession_reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL)
                """,
                (
                    report["report_id"],
                    report["run_id"],
                    report["status"],
                    report["annotation_fingerprint"],
                    report["input_fingerprint"],
                    json.dumps(report, ensure_ascii=False),
                    now,
                ),
            )

    def get_report_row(self, report_id: str) -> dict[str, Any] | None:
        """Fetch one report row: snapshot content plus current lifecycle metadata."""
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT * FROM paired_eval_reports WHERE report_id = ?",
                (report_id,),
            ).fetchone()
            if row is None:
                return None
            return self._row_to_report(row)
        finally:
            conn.close()

    def list_report_rows(self) -> list[dict[str, Any]]:
        """List every report (including superseded history), newest first and never deleted."""
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT * FROM paired_eval_reports ORDER BY published_at DESC, rowid DESC"
            ).fetchall()
            return [self._row_to_report(row) for row in rows]
        finally:
            conn.close()

    @staticmethod
    def _row_to_report(row: sqlite3.Row) -> dict[str, Any]:
        stored = json.loads(str(row["report_json"]))
        stored["status"] = str(row["status"])
        stored["superseded_at"] = row["superseded_at"]
        stored["superseded_by"] = row["superseded_by"]
        stored["supersession_reason"] = row["supersession_reason"]
        return stored
