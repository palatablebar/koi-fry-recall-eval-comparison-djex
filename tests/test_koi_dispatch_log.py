"""Unit tests for SHA-256 hash-chained dispatch voucher ledger and atomic JSON export."""

from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from koi_fry_recall.koi_dispatch_log import KoiDispatchLogService
from koi_fry_recall.koi_wal_vault import GENESIS_CHAIN_HASH, KoiWalVault


class TestKoiDispatchLog(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "dispatch.sqlite3"
        self.vault = KoiWalVault(self.db_path)
        self.ledger = KoiDispatchLogService(self.vault, config_hash="cfg-hash-v1", version=1)

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_hash_chain_links_from_genesis_and_verifies_cleanly(self) -> None:
        v1 = self.ledger.record_voucher("REQ-1", "RELEASED", ["DISPATCH_RELEASED"], {"boxes": 5})
        v2 = self.ledger.record_voucher("REQ-2", "BLOCKED", ["KHV_GILL_QUARANTINE_ZONE_BAN"], {"boxes": 0})
        v3 = self.ledger.record_voucher("REQ-3", "OOD_REJECTED", ["LOW_AQUACULTURE_DOMAIN_SIGNAL"], {"boxes": 0})

        self.assertEqual(v1.prev_hash, GENESIS_CHAIN_HASH)
        self.assertEqual(v2.prev_hash, v1.entry_hash)
        self.assertEqual(v3.prev_hash, v2.entry_hash)

        check = self.ledger.verify_chain()
        self.assertTrue(check.valid)
        self.assertEqual(check.total_links, 3)
        self.assertEqual(check.head_hash, v3.entry_hash)
        self.assertIsNone(check.broken_seq)

    def test_tampering_ledger_decision_is_detected_by_verify_chain(self) -> None:
        self.ledger.record_voucher("REQ-1", "RELEASED", ["DISPATCH_RELEASED"], {"boxes": 5})
        self.ledger.record_voucher("REQ-2", "BLOCKED", ["KHV_BAN"], {"boxes": 0})

        # Simulate out-of-band SQLite row tampering
        conn = sqlite3.connect(str(self.db_path))
        conn.execute("UPDATE dispatch_chain SET decision = 'RELEASED' WHERE seq = 2")
        conn.commit()
        conn.close()

        self.ledger.invalidate_config_cache("cfg-hash-v1", version=1)
        check = self.ledger.verify_chain()
        self.assertFalse(check.valid)
        self.assertEqual(check.broken_seq, 2)
        self.assertIn("tamper", check.failure_reason or "")

    def test_breaking_prev_hash_link_is_detected_by_verify_chain(self) -> None:
        self.ledger.record_voucher("REQ-1", "RELEASED", ["OK"], {"boxes": 4})
        self.ledger.record_voucher("REQ-2", "PARTIAL", ["PARTIAL"], {"boxes": 2})

        conn = sqlite3.connect(str(self.db_path))
        conn.execute("UPDATE dispatch_chain SET prev_hash = ? WHERE seq = 2", ("f" * 64,))
        conn.commit()
        conn.close()

        self.ledger.invalidate_config_cache("cfg-hash-v1", version=1)
        check = self.ledger.verify_chain()
        self.assertFalse(check.valid)
        self.assertEqual(check.broken_seq, 2)
        self.assertIn("prev_hash mismatch", check.failure_reason or "")

    def test_config_hash_cache_hits_and_invalidates_on_hash_switch(self) -> None:
        self.ledger.record_voucher("REQ-1", "RELEASED", ["OK"], {"boxes": 3})
        c1 = self.ledger.verify_chain()
        c2 = self.ledger.verify_chain()
        self.assertFalse(c1.cache_hit)
        self.assertTrue(c2.cache_hit)

        evicted = self.ledger.invalidate_config_cache("cfg-hash-v2", version=2)
        self.assertGreaterEqual(evicted, 1)
        c3 = self.ledger.verify_chain()
        self.assertFalse(c3.cache_hit)
        self.assertEqual(c3.bound_config_hash, "cfg-hash-v2")

    def test_atomic_json_export_writes_complete_verified_bundle_without_temp_leftovers(self) -> None:
        self.ledger.record_voucher("REQ-10", "RELEASED", ["OK"], {"boxes": 8})
        export_path = Path(self.tmp_dir.name) / "exports" / "chain.json"
        written = self.ledger.export_chain_atomic(export_path)
        self.assertEqual(written, export_path)
        self.assertTrue(export_path.is_file())

        # No stray .tmp files left behind in target directory
        leftovers = [p for p in export_path.parent.iterdir() if p.name.endswith(".tmp")]
        self.assertEqual(leftovers, [])

        payload = json.loads(export_path.read_text(encoding="utf-8"))
        self.assertTrue(payload["verification"]["valid"])
        self.assertEqual(len(payload["vouchers"]), 1)
        self.assertEqual(payload["vouchers"][0]["request_id"], "REQ-10")

    def test_invalid_decision_code_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            self.ledger.record_voucher("REQ-BAD", "UNKNOWN_DECISION", [], {})


if __name__ == "__main__":
    unittest.main()
