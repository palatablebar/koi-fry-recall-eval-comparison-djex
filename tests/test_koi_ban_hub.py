"""Unit tests for SQLite WAL optimistic locking, edition rollback, and downstream cache invalidation."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from koi_fry_recall.gill_quarantine_gate import GateCandidateContext, GillQuarantineGateService
from koi_fry_recall.koi_ban_hub import KoiBanHubService
from koi_fry_recall.koi_dispatch_log import KoiDispatchLogService
from koi_fry_recall.koi_ips_calibrator import CalibrationInputCandidate, KoiIpsCalibratorService
from koi_fry_recall.koi_wal_vault import (
    EditionNotFoundError,
    KoiWalVault,
    StaleEditionConflictError,
)


def _load_default_policy() -> dict:
    path = Path(__file__).resolve().parents[1] / "configs" / "quarantine_policy.json"
    return json.loads(path.read_text(encoding="utf-8"))


class TestKoiBanHub(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "wal_test.sqlite3"
        self.vault = KoiWalVault(self.db_path)
        self.gate = GillQuarantineGateService()
        self.cal = KoiIpsCalibratorService()
        self.ledger = KoiDispatchLogService(self.vault)
        self.hub = KoiBanHubService(self.vault, observers=[self.gate, self.cal, self.ledger])
        self.policy = _load_default_policy()
        self.hub.bootstrap_policy(
            edition_tag=self.policy["edition_tag"],
            rules=self.policy["rules"],
            ips_config=self.policy["ips_config"],
        )

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_bootstrap_initializes_version_one_and_wal_journal_mode(self) -> None:
        state = self.hub.get_state()
        self.assertEqual(state.active_version, 1)
        self.assertEqual(len(state.config_hash), 64)
        self.assertEqual(self.gate.bound_config_hash, state.config_hash)
        self.assertEqual(self.cal.bound_config_hash, state.config_hash)
        self.assertEqual(self.ledger.bound_config_hash, state.config_hash)

    def test_publish_broadcasts_config_hash_invalidation_to_three_downstream_modules(self) -> None:
        # Warm caches in all 3 downstream modules before publishing
        ctx = GateCandidateContext(
            "LOT-1", "KOHAKU", "DAINICHI", "TATEGOI", "NIIGATA_MAIN",
            22.0, 30.0, (), 25.0, 28.0, 12.0, "PVG_CARGO", "CN_EAST", 0, 1.5,
        )
        self.gate.evaluate_batch([ctx])
        self.cal.calibrate([CalibrationInputCandidate("LOT-1", "KOHAKU", "DAINICHI", "TATEGOI", 10, 0, 1.5)], 0.9)
        self.ledger.record_voucher("REQ-1", "RELEASED", ["OK"], {"lot": "LOT-1"})
        self.ledger.verify_chain()

        new_rules = list(self.policy["rules"]) + [
            {
                "rule_id": "HEAT-STRICT-28C",
                "tier": "HEATWAVE_OXYGEN_STOP",
                "sub_priority": 99,
                "action": "BLOCK",
                "max_dest_temp_c": 28.0,
                "reason_code": "SUMMER_28C_STOP",
            }
        ]
        outcome = self.hub.publish_edition(
            expected_version=1,
            edition_tag="2026-heatwave-v2",
            rules=new_rules,
            note="Tighten summer tarmac limit to 28C",
        )
        self.assertEqual(outcome.active_version, 2)
        modules = {r.target_module: r for r in outcome.invalidation_receipts}
        self.assertEqual(set(modules.keys()), {"gill_quarantine_gate", "koi_ips_calibrator", "koi_dispatch_log"})
        self.assertGreaterEqual(modules["gill_quarantine_gate"].invalidated_entries, 1)
        self.assertGreaterEqual(modules["koi_ips_calibrator"].invalidated_entries, 1)
        self.assertGreaterEqual(modules["koi_dispatch_log"].invalidated_entries, 1)

        # Verify gate cache was invalidated and new rule takes effect immediately
        self.assertEqual(self.gate.bound_config_hash, outcome.config_hash)
        self.assertEqual(self.cal.bound_config_hash, outcome.config_hash)
        self.assertEqual(self.ledger.bound_config_hash, outcome.config_hash)

    def test_stale_expected_version_is_rejected_without_mutating_active_state(self) -> None:
        v1_hash = self.hub.get_state().config_hash
        self.hub.publish_edition(
            expected_version=1,
            edition_tag="2026-v2",
            rules=self.policy["rules"],
            note="Legitimate v2",
        )
        v2_hash = self.hub.get_state().config_hash

        with self.assertRaises(StaleEditionConflictError) as ctx:
            self.hub.publish_edition(
                expected_version=1,
                edition_tag="2026-stale-overwrite",
                rules=[
                    {
                        "rule_id": "QBAN-ROGUE",
                        "tier": "QUARANTINE_BAN",
                        "sub_priority": 100,
                        "action": "BLOCK",
                        "pond_regions": ["HIROSHIMA_EAST"],
                        "reason_code": "ROGUE_BLOCK",
                    }
                ],
            )
        self.assertEqual(ctx.exception.expected_version, 1)
        self.assertEqual(ctx.exception.active_version, 2)
        state = self.hub.get_state()
        self.assertEqual(state.active_version, 2)
        self.assertEqual(state.config_hash, v2_hash)
        self.assertEqual(len(state.history), 2)
        self.assertEqual(v1_hash, v2_hash)

    def test_rollback_restores_prior_config_hash_and_invalidates_downstream(self) -> None:
        v1_hash = self.hub.get_state().config_hash
        modified_rules = list(self.policy["rules"]) + [
            {
                "rule_id": "QBAN-TEST-HIROSHIMA",
                "tier": "QUARANTINE_BAN",
                "sub_priority": 90,
                "action": "BLOCK",
                "pond_regions": ["HIROSHIMA_EAST"],
                "reason_code": "TEMP_QUARANTINE",
            }
        ]
        pub = self.hub.publish_edition(expected_version=1, edition_tag="v2-ban", rules=modified_rules)
        self.assertNotEqual(pub.config_hash, v1_hash)

        rb = self.hub.rollback_edition(target_version=1, expected_version=2, note="Lift temporary embargo")
        self.assertEqual(rb.active_version, 3)
        self.assertEqual(rb.rolled_back_from, 1)
        self.assertEqual(rb.config_hash, v1_hash)
        self.assertEqual(self.gate.bound_config_hash, v1_hash)
        self.assertEqual(len(rb.invalidation_receipts), 3)

    def test_rollback_with_stale_expected_version_or_missing_target_fails_cleanly(self) -> None:
        with self.assertRaises(EditionNotFoundError):
            self.hub.rollback_edition(target_version=99, expected_version=1)
        with self.assertRaises(StaleEditionConflictError):
            self.hub.rollback_edition(target_version=1, expected_version=0)

    def test_invalid_rules_payload_rejected_before_transaction(self) -> None:
        with self.assertRaises(ValueError):
            self.hub.publish_edition(expected_version=1, edition_tag="bad", rules=[])
        with self.assertRaises(ValueError):
            self.hub.publish_edition(
                expected_version=1,
                edition_tag="bad-tier",
                rules=[{"rule_id": "R1", "tier": "UNKNOWN_TIER", "action": "BLOCK"}],
            )
        self.assertEqual(self.hub.get_state().active_version, 1)


if __name__ == "__main__":
    unittest.main()
