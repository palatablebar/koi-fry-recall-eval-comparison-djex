"""Unit tests for Largest-Remainder pure-oxygen box quota conservation and capacity caps."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from koi_fry_recall.ox_bag_quota_mixer import (
    OxBagQuotaMixerService,
    QuotaSlotDemand,
)


class TestOxBagQuotaMixer(unittest.TestCase):
    def setUp(self) -> None:
        self.mixer = OxBagQuotaMixerService()

    def test_largest_remainder_exact_conservation_for_equal_three_way_split(self) -> None:
        # 10 boxes split across 3 equal slots -> 4, 3, 3 (sum strictly == 10, never 9 or 11)
        slots = [
            QuotaSlotDemand("LOT-A", "KOHAKU", "TATEGOI", weight=1.0, max_boxes=10),
            QuotaSlotDemand("LOT-B", "TAISHO_SANKE", "TATEGOI", weight=1.0, max_boxes=10),
            QuotaSlotDemand("LOT-C", "SHOWA_SANSHOKU", "SHOW_GRADE", weight=1.0, max_boxes=10),
        ]
        res = self.mixer.allocate(slots, total_boxes=10)
        self.assertTrue(res.conserved)
        self.assertEqual(res.allocated_total, 10)
        self.assertEqual(sum(item.allocated_boxes for item in res.items), 10)
        self.assertEqual(sorted(item.allocated_boxes for item in res.items), [3, 3, 4])

    def test_largest_remainder_assigns_extra_boxes_to_highest_fractional_remainders(self) -> None:
        # 7 boxes with weights 0.50, 0.30, 0.20 -> exact quotas: 3.5, 2.1, 1.4
        # floors: 3, 2, 1 (sum=6), remainder=1 goes to LOT-1 (0.5 remainder > 0.4 > 0.1)
        slots = [
            QuotaSlotDemand("LOT-1", "KOHAKU", "TATEGOI", weight=0.50, max_boxes=20),
            QuotaSlotDemand("LOT-2", "TAISHO_SANKE", "TATEGOI", weight=0.30, max_boxes=20),
            QuotaSlotDemand("LOT-3", "SHOWA_SANSHOKU", "TATEGOI", weight=0.20, max_boxes=20),
        ]
        res = self.mixer.allocate(slots, total_boxes=7)
        by_id = {item.slot_id: item.allocated_boxes for item in res.items}
        self.assertEqual(by_id["LOT-1"], 4)
        self.assertEqual(by_id["LOT-2"], 2)
        self.assertEqual(by_id["LOT-3"], 1)
        self.assertEqual(res.allocated_total, 7)

    def test_capacity_cap_redistributes_excess_boxes_while_preserving_sum(self) -> None:
        slots = [
            QuotaSlotDemand("LOT-CAP", "KOHAKU", "TATEGOI", weight=0.80, max_boxes=3),
            QuotaSlotDemand("LOT-B", "KOHAKU", "SHOW_GRADE", weight=0.12, max_boxes=10),
            QuotaSlotDemand("LOT-C", "SHIRO_UTSURI", "TATEGOI", weight=0.08, max_boxes=10),
        ]
        res = self.mixer.allocate(slots, total_boxes=11)
        by_id = {item.slot_id: item.allocated_boxes for item in res.items}
        self.assertEqual(by_id["LOT-CAP"], 3)
        self.assertEqual(res.allocated_total, 11)
        self.assertTrue(res.conserved)

    def test_demand_exceeding_total_stock_allocates_exact_available_capacity(self) -> None:
        slots = [
            QuotaSlotDemand("LOT-A", "KOHAKU", "TATEGOI", weight=0.6, max_boxes=2),
            QuotaSlotDemand("LOT-B", "SHOWA_SANSHOKU", "TATEGOI", weight=0.4, max_boxes=3),
        ]
        res = self.mixer.allocate(slots, total_boxes=12)
        self.assertEqual(res.target_allocatable_boxes, 5)
        self.assertEqual(res.allocated_total, 5)
        self.assertEqual(res.unfilled_boxes, 7)
        self.assertTrue(res.conserved)

    def test_hot_destination_reduces_fry_density_and_adds_ice_packs(self) -> None:
        slots = [QuotaSlotDemand("LOT-A", "KOHAKU", "TATEGOI", weight=1.0, max_boxes=5, min_length_cm=12.0, max_length_cm=14.0)]
        cool = self.mixer.allocate(slots, total_boxes=2, dest_temp_c=21.0).items[0]
        hot = self.mixer.allocate(slots, total_boxes=2, dest_temp_c=32.5).items[0]
        self.assertLess(hot.fry_per_box, cool.fry_per_box)
        self.assertGreater(hot.ice_packs_per_box, cool.ice_packs_per_box)

    def test_zero_total_boxes_or_zero_weights_handled_cleanly(self) -> None:
        slots = [
            QuotaSlotDemand("LOT-A", "KOHAKU", "TATEGOI", weight=0.0, max_boxes=5),
            QuotaSlotDemand("LOT-B", "TANCHO", "SHOW_GRADE", weight=0.0, max_boxes=5),
        ]
        zero_res = self.mixer.allocate(slots, total_boxes=0)
        self.assertEqual(zero_res.allocated_total, 0)
        self.assertTrue(zero_res.conserved)

        even_res = self.mixer.allocate(slots, total_boxes=5)
        self.assertEqual(even_res.allocated_total, 5)
        self.assertEqual(sorted(i.allocated_boxes for i in even_res.items), [2, 3])


if __name__ == "__main__":
    unittest.main()
