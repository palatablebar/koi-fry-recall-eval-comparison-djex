"""Unit tests for IPS exposure debiasing, ±500 shifted LogSumExp/Softmax, and OOD rejection."""

from __future__ import annotations

import decimal
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from koi_fry_recall.koi_ips_calibrator import (
    CalibrationInputCandidate,
    KoiIpsCalibratorService,
    compute_ece,
    compute_free_energy,
    shifted_logsumexp,
    shifted_softmax,
)


def _decimal_reference_lse_and_softmax(logits: list[float], temperature: float) -> tuple[float, list[float]]:
    with decimal.localcontext() as ctx:
        ctx.prec = 60
        t_dec = decimal.Decimal(str(temperature))
        scaled = [decimal.Decimal(str(x)) / t_dec for x in logits]
        anchor = max(scaled)
        exps = [(s - anchor).exp() for s in scaled]
        sum_exp = sum(exps)
        lse = anchor + sum_exp.ln()
        probs = [float(e / sum_exp) for e in exps]
        return float(lse), probs


class TestKoiIpsCalibrator(unittest.TestCase):
    def setUp(self) -> None:
        self.cal = KoiIpsCalibratorService(config_hash="hash-v1", version=1)

    def test_extreme_positive_500_logits_stable_and_match_decimal_reference(self) -> None:
        logits = [500.0, 498.5, 490.0, -500.0, 0.0]
        lse = shifted_logsumexp(logits, temperature=1.0)
        probs = shifted_softmax(logits, temperature=1.0)
        ref_lse, ref_probs = _decimal_reference_lse_and_softmax(logits, 1.0)

        self.assertTrue(math.isfinite(lse))
        self.assertLess(abs(lse - ref_lse), 1e-6)
        self.assertAlmostEqual(sum(probs), 1.0, places=12)
        for p, rp in zip(probs, ref_probs):
            self.assertLess(abs(p - rp), 1e-6)

    def test_extreme_negative_500_logits_do_not_underflow_to_zero_sum(self) -> None:
        logits = [-500.0, -501.0, -502.5, -510.0]
        lse = shifted_logsumexp(logits, temperature=1.2)
        probs = shifted_softmax(logits, temperature=1.2)
        ref_lse, ref_probs = _decimal_reference_lse_and_softmax(logits, 1.2)

        self.assertTrue(math.isfinite(lse))
        self.assertLess(abs(lse - ref_lse), 1e-6)
        self.assertAlmostEqual(sum(probs), 1.0, places=12)
        for p, rp in zip(probs, ref_probs):
            self.assertLess(abs(p - rp), 1e-6)

    def test_ips_debiasing_elevates_underexposed_high_quality_tail_lot(self) -> None:
        head_mediocre = CalibrationInputCandidate(
            lot_id="LOT-HEAD",
            strain="KOHAKU",
            bloodline="MARUDO",
            grade="POND_GRADE",
            available_boxes=25,
            historical_exposure_pos=0,
            raw_logit=1.45,
            quality_signal=0.80,
        )
        tail_gem = CalibrationInputCandidate(
            lot_id="LOT-TAIL-GEM",
            strain="KOHAKU",
            bloodline="MOMOTARO",
            grade="TATEGOI",
            available_boxes=16,
            historical_exposure_pos=10,
            raw_logit=1.35,
            quality_signal=0.99,
        )
        res = self.cal.calibrate([head_mediocre, tail_gem], domain_signal_ratio=0.9)
        self.assertFalse(res.ood_rejected)
        self.assertEqual(res.candidates[0].lot_id, "LOT-TAIL-GEM")
        self.assertGreater(res.candidates[0].ips_weight, res.candidates[1].ips_weight)

    def test_ood_low_domain_signal_and_high_free_energy_triggers_rejection(self) -> None:
        weak_cands = [
            CalibrationInputCandidate("LOT-A", "KOHAKU", "MARUDO", "POND_GRADE", 10, 0, -2.5, 0.5),
            CalibrationInputCandidate("LOT-B", "TANCHO", "SHINODA", "POND_GRADE", 8, 1, -2.9, 0.5),
        ]
        res = self.cal.calibrate(weak_cands, domain_signal_ratio=0.0)
        self.assertTrue(res.ood_rejected)
        self.assertIn("LOW_AQUACULTURE_DOMAIN_SIGNAL", res.ood_reasons)
        self.assertIn("HIGH_HELMHOLTZ_FREE_ENERGY", res.ood_reasons)
        self.assertGreater(compute_free_energy([-2.5, -2.9], 1.15), -0.35)

    def test_empty_candidate_pool_triggers_ood_rejection(self) -> None:
        res = self.cal.calibrate([], domain_signal_ratio=1.0)
        self.assertTrue(res.ood_rejected)
        self.assertIn("EMPTY_CANDIDATE_POOL", res.ood_reasons)

    def test_temperature_fitting_reduces_expected_calibration_error(self) -> None:
        # Overconfident uncalibrated logits -> temperature > 1 reduces ECE
        samples = [[4.0, 0.2], [3.5, 0.5], [3.2, 0.6], [0.8, 1.5], [2.8, 1.2], [0.9, 1.4]]
        targets = [0, 0, 1, 1, 1, 1]
        raw_top_probs = [max(shifted_softmax(s, 1.0)) for s in samples]
        raw_hits = [1 if (shifted_softmax(s, 1.0).index(max(shifted_softmax(s, 1.0))) == t) else 0 for s, t in zip(samples, targets)]
        ece_before = compute_ece(raw_top_probs, raw_hits, num_bins=5)

        best_t = self.cal.fit_temperature(samples, targets)
        cal_probs = [max(shifted_softmax(s, best_t)) for s in samples]
        ece_after = compute_ece(cal_probs, raw_hits, num_bins=5)
        self.assertGreater(best_t, 1.0)
        self.assertLessEqual(ece_after, ece_before + 1e-9)

    def test_config_hash_invalidation_clears_calibration_cache(self) -> None:
        cands = [CalibrationInputCandidate("LOT-1", "KOHAKU", "DAINICHI", "TATEGOI", 10, 0, 2.2, 0.95)]
        r1 = self.cal.calibrate(cands, domain_signal_ratio=0.9)
        r2 = self.cal.calibrate(cands, domain_signal_ratio=0.9)
        self.assertFalse(r1.cache_hit)
        self.assertTrue(r2.cache_hit)

        evicted = self.cal.invalidate_config_cache("hash-v2", version=2)
        self.assertEqual(evicted, 1)
        r3 = self.cal.calibrate(cands, domain_signal_ratio=0.9)
        self.assertFalse(r3.cache_hit)
        self.assertEqual(r3.config_hash, "hash-v2")


if __name__ == "__main__":
    unittest.main()
