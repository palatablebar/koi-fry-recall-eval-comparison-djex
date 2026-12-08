"""Unit tests for koi fry wholesale query normalization and specification validation."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from koi_fry_recall.fry_query_intake import (
    FryQueryIntakeService,
    IntakeValidationError,
    KoiQueryInput,
)


class TestFryQueryIntake(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = FryQueryIntakeService()

    def test_nfkc_zero_width_stripping_and_strain_normalization(self) -> None:
        raw = {
            "request_id": "REQ-01",
            "query": "\ufeff红白\u200b　锦鲤\u200c鱼苗　大日　１２－１５ｃｍ",
            "length_spec": "１２－１５ｃｍ",
            "dest_temp_spec": "26.5℃",
            "oxygen_spec": "28h",
        }
        norm = self.svc.normalize(raw)
        self.assertIn("KOHAKU", norm.canonical_strains)
        self.assertIn("DAINICHI", norm.preferred_bloodlines)
        self.assertEqual(norm.min_length_cm, 12.0)
        self.assertEqual(norm.max_length_cm, 15.0)
        self.assertAlmostEqual(norm.dest_temp_c, 26.5, places=3)
        self.assertGreater(norm.domain_signal_ratio, 0.5)

    def test_millimeter_and_fahrenheit_and_minute_unit_conversion(self) -> None:
        raw = {
            "request_id": "REQ-02",
            "query": "昭和三色 伊佐 高背",
            "length_spec": "130-170mm",
            "dest_temp_spec": "86F",
            "oxygen_spec": "1800m",
        }
        norm = self.svc.normalize(raw)
        self.assertIn("SHOWA_SANSHOKU", norm.canonical_strains)
        self.assertIn("ISA", norm.preferred_bloodlines)
        self.assertAlmostEqual(norm.min_length_cm, 13.0, places=3)
        self.assertAlmostEqual(norm.max_length_cm, 17.0, places=3)
        self.assertAlmostEqual(norm.dest_temp_c, 30.0, places=3)
        self.assertAlmostEqual(norm.oxygen_tolerance_hours, 30.0, places=3)

    def test_single_length_expands_to_symmetric_tolerance_band(self) -> None:
        norm = self.svc.normalize(
            KoiQueryInput(request_id="REQ-03", query="白写 面迫", length_spec="20cm")
        )
        self.assertIn("SHIRO_UTSURI", norm.canonical_strains)
        self.assertAlmostEqual(norm.min_length_cm, 17.0, places=3)
        self.assertAlmostEqual(norm.max_length_cm, 23.0, places=3)

    def test_empty_query_raises_intake_validation_error(self) -> None:
        with self.assertRaises(IntakeValidationError) as ctx:
            self.svc.normalize({"request_id": "REQ-ERR", "query": "\ufeff\u200b   "})
        self.assertEqual(ctx.exception.code, "EMPTY_QUERY")

    def test_out_of_range_temperature_and_length_raise_validation_error(self) -> None:
        with self.assertRaises(IntakeValidationError):
            self.svc.normalize({"query": "红白", "dest_temp_spec": "85C"})
        with self.assertRaises(IntakeValidationError):
            self.svc.normalize({"query": "红白", "length_spec": "25-12cm"})

    def test_non_finite_transit_hours_and_invalid_box_count_rejected(self) -> None:
        with self.assertRaises(IntakeValidationError):
            self.svc.normalize({"query": "红白", "transit_hours": float("nan")})
        with self.assertRaises(IntakeValidationError):
            self.svc.normalize({"query": "红白", "requested_boxes": 0})

    def test_ood_non_aquaculture_query_yields_zero_domain_signal(self) -> None:
        norm = self.svc.normalize(
            {"request_id": "REQ-OOD", "query": "RTX 5090 mechanical keyboard SSD"}
        )
        self.assertEqual(norm.canonical_strains, ())
        self.assertAlmostEqual(norm.domain_signal_ratio, 0.0, places=4)
        self.assertAlmostEqual(sum(v * v for v in norm.pattern_query_vector), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
