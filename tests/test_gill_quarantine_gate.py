"""Unit tests for gill-disease quarantine, heatwave oxygen, and airport curfew arbitration."""

from __future__ import annotations

import json
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from koi_fry_recall.gill_quarantine_gate import (
    GateCandidateContext,
    GillQuarantineGateService,
)


def _load_default_rules() -> list[dict]:
    policy_path = Path(__file__).resolve().parents[1] / "configs" / "quarantine_policy.json"
    return json.loads(policy_path.read_text(encoding="utf-8"))["rules"]


def _make_ctx(**overrides) -> GateCandidateContext:
    base = {
        "lot_id": "LOT-KH-001",
        "strain": "KOHAKU",
        "bloodline": "DAINICHI",
        "grade": "TATEGOI",
        "pond_region": "NIIGATA_MAIN",
        "pond_temp_c": 22.5,
        "max_oxygen_hours": 30.0,
        "disease_flags": (),
        "dest_temp_c": 25.0,
        "oxygen_tolerance_hours": 28.0,
        "transit_hours": 12.0,
        "dest_airport": "PVG_CARGO",
        "dest_region": "CN_EAST",
        "layovers": 0,
        "base_logit": 1.2,
    }
    base.update(overrides)
    return GateCandidateContext(**base)


class TestGillQuarantineGate(unittest.TestCase):
    def setUp(self) -> None:
        self.rules = _load_default_rules()
        self.gate = GillQuarantineGateService(rules=self.rules, config_hash="hash-v1", version=1)

    def test_arbitration_is_invariant_to_arbitrary_rule_list_permutations(self) -> None:
        ctxs = [
            _make_ctx(lot_id="LOT-KHV", pond_region="NIIGATA_QUARANTINE_ZONE", disease_flags=("KHV_SUSPECT",), grade="TATEGOI"),
            _make_ctx(lot_id="LOT-HEAT", dest_temp_c=35.5, grade="TATEGOI", bloodline="DAINICHI"),
            _make_ctx(lot_id="LOT-CURFEW", dest_airport="NRT_NIGHT_CARGO", grade="SHOW_GRADE"),
            _make_ctx(lot_id="LOT-OK", dest_temp_c=24.0, grade="TATEGOI", bloodline="DAINICHI"),
        ]
        baseline = self.gate.evaluate_batch(ctxs)

        rng = random.Random(7109)
        for _ in range(8):
            shuffled = list(self.rules)
            rng.shuffle(shuffled)
            permuted_gate = GillQuarantineGateService(rules=shuffled, config_hash="hash-v1", version=1)
            out = permuted_gate.evaluate_batch(ctxs)
            self.assertEqual([d.to_dict() for d in out.decisions], [d.to_dict() for d in baseline.decisions])

    def test_tier_precedence_quarantine_overrides_heatwave_curfew_and_grade_pref(self) -> None:
        conflict_ctx = _make_ctx(
            lot_id="LOT-MULTI-CONFLICT",
            pond_region="NIIGATA_QUARANTINE_ZONE",
            disease_flags=("KHV_SUSPECT",),
            dest_temp_c=36.0,
            dest_airport="NRT_NIGHT_CARGO",
            grade="TATEGOI",
            bloodline="DAINICHI",
        )
        decision = self.gate.evaluate_candidate(conflict_ctx)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.winning_tier, "QUARANTINE_BAN")
        self.assertIn("GRADE-PREF-TATEGOI-01", decision.overridden_rule_ids)
        self.assertIn("HEAT-STOP-34C-01", decision.overridden_rule_ids)
        self.assertIn("AIR-CURFEW-NIGHT-01", decision.overridden_rule_ids)

    def test_heatwave_oxygen_margin_shortfall_blocks_shipment(self) -> None:
        # oxygen_tolerance=16h, transit=14.5h -> margin=1.5h < 3.0h threshold
        low_margin = _make_ctx(lot_id="LOT-OXY-LOW", oxygen_tolerance_hours=16.0, transit_hours=14.5)
        decision = self.gate.evaluate_candidate(low_margin)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.winning_tier, "HEATWAVE_OXYGEN_STOP")
        self.assertIn("HEATWAVE_OXYGEN_DEPLETION_STOP", decision.reason_codes)

    def test_moderate_heat_31c_mandates_ice_pack_without_blocking(self) -> None:
        warm_ctx = _make_ctx(lot_id="LOT-WARM", dest_temp_c=31.0, oxygen_tolerance_hours=28.0, transit_hours=10.0)
        decision = self.gate.evaluate_candidate(warm_ctx)
        self.assertTrue(decision.allowed)
        self.assertTrue(decision.ice_pack_required)
        self.assertIn("HEATWAVE_DOUBLE_OXYGEN_COOLING", decision.reason_codes)

    def test_airport_curfew_and_layover_limit_block_route(self) -> None:
        layover_ctx = _make_ctx(lot_id="LOT-LAYOVER", layovers=2)
        decision = self.gate.evaluate_candidate(layover_ctx)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.winning_tier, "AIRPORT_CURFEW")

    def test_grade_pref_boosts_allowed_tategoi_lot_logit(self) -> None:
        ok_ctx = _make_ctx(lot_id="LOT-TATEGOI", grade="TATEGOI", bloodline="DAINICHI", base_logit=1.0)
        decision = self.gate.evaluate_candidate(ok_ctx)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.adjusted_logit, 1.60, places=5)

    def test_config_hash_invalidation_clears_batch_decision_cache(self) -> None:
        ctxs = [_make_ctx(lot_id="LOT-CACHE")]
        first = self.gate.evaluate_batch(ctxs)
        second = self.gate.evaluate_batch(ctxs)
        self.assertFalse(first.cache_hit)
        self.assertTrue(second.cache_hit)

        evicted = self.gate.invalidate_config_cache("hash-v2", version=2)
        self.assertEqual(evicted, 1)
        self.assertEqual(self.gate.bound_config_hash, "hash-v2")
        third = self.gate.evaluate_batch(ctxs)
        self.assertFalse(third.cache_hit)


if __name__ == "__main__":
    unittest.main()
