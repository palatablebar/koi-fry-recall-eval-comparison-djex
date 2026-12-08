"""Unit tests for parallel three-channel koi pond recall and scale-invariant fusion."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from koi_fry_recall.pond_multi_recall import (
    PondLotRecord,
    PondMultiRecallService,
    RecallQuerySpec,
)


def _load_seed_lots() -> list[PondLotRecord]:
    seed_path = Path(__file__).resolve().parents[1] / "configs" / "pond_stock_seed.json"
    data = json.loads(seed_path.read_text(encoding="utf-8"))
    return [PondLotRecord.from_mapping(item) for item in data["lots"]]


class TestPondMultiRecall(unittest.TestCase):
    def setUp(self) -> None:
        self.lots = _load_seed_lots()
        self.svc = PondMultiRecallService(lots=self.lots)
        self.lots_by_id = {lot.lot_id: lot for lot in self.lots}

    def test_parallel_three_channel_recall_returns_relevant_strain_first(self) -> None:
        q = RecallQuerySpec(
            request_id="Q-KH-1",
            tokens=("红白", "大日", "高背"),
            canonical_strains=("KOHAKU",),
            preferred_bloodlines=("DAINICHI",),
            min_length_cm=12.0,
            max_length_cm=15.0,
            pattern_query_vector=(0.94, 0.90, 0.08, 0.96, 0.87, 0.82, 0.77, 0.91),
            top_k=5,
        )
        res = self.svc.recall(q)
        self.assertEqual(set(res.channel_counts.keys()), {"bloodline_inverted", "pattern_vector", "pond_fulfillment"})
        self.assertGreater(len(res.candidates), 0)
        self.assertEqual(res.candidates[0].lot.strain, "KOHAKU")
        self.assertEqual(res.candidates[0].lot.lot_id, "LOT-KH-001")

    def test_scaling_single_channel_by_100x_preserves_rrf_zscore_and_hybrid_order(self) -> None:
        base_scores = {
            "bloodline_inverted": {
                "LOT-KH-001": 18.0,
                "LOT-KH-002": 14.5,
                "LOT-KH-012": 15.2,
                "LOT-TS-004": 6.4,
                "LOT-SW-006": 4.0,
            },
            "pattern_vector": {
                "LOT-KH-001": 0.91,
                "LOT-KH-002": 0.95,
                "LOT-KH-012": 0.97,
                "LOT-TS-004": 0.74,
                "LOT-SW-006": 0.62,
            },
            "pond_fulfillment": {
                "LOT-KH-001": 740.0,
                "LOT-KH-002": 820.0,
                "LOT-KH-012": 810.0,
                "LOT-TS-004": 680.0,
                "LOT-SW-006": 650.0,
            },
        }
        scaled_scores = {
            "bloodline_inverted": {k: v * 100.0 for k, v in base_scores["bloodline_inverted"].items()},
            "pattern_vector": dict(base_scores["pattern_vector"]),
            "pond_fulfillment": dict(base_scores["pond_fulfillment"]),
        }

        for mode in ("rrf", "zscore", "hybrid"):
            base_ranked = self.svc.fuse_channels(base_scores, lots_by_id=self.lots_by_id, mode=mode, top_k=5)
            scaled_ranked = self.svc.fuse_channels(scaled_scores, lots_by_id=self.lots_by_id, mode=mode, top_k=5)
            self.assertEqual([c.lot.lot_id for c in base_ranked], [c.lot.lot_id for c in scaled_ranked])
            for a, b in zip(base_ranked, scaled_ranked):
                self.assertAlmostEqual(a.fused_score, b.fused_score, places=9)

    def test_scaling_cosine_channel_by_100x_preserves_order(self) -> None:
        base_scores = {
            "bloodline_inverted": {"LOT-KH-001": 12.0, "LOT-KH-002": 11.0, "LOT-KH-012": 10.5},
            "pattern_vector": {"LOT-KH-001": 0.85, "LOT-KH-002": 0.92, "LOT-KH-012": 0.96},
            "pond_fulfillment": {"LOT-KH-001": 700.0, "LOT-KH-002": 750.0, "LOT-KH-012": 820.0},
        }
        rescaled = {
            "bloodline_inverted": dict(base_scores["bloodline_inverted"]),
            "pattern_vector": {k: v * 100.0 for k, v in base_scores["pattern_vector"].items()},
            "pond_fulfillment": dict(base_scores["pond_fulfillment"]),
        }
        base_ids = [c.lot.lot_id for c in self.svc.fuse_channels(base_scores, lots_by_id=self.lots_by_id, mode="hybrid")]
        rescaled_ids = [c.lot.lot_id for c in self.svc.fuse_channels(rescaled, lots_by_id=self.lots_by_id, mode="hybrid")]
        self.assertEqual(base_ids, rescaled_ids)

    def test_missing_lot_in_one_channel_gets_conservative_fallback_penalty(self) -> None:
        partial_scores = {
            "bloodline_inverted": {"LOT-KH-001": 15.0, "LOT-TS-004": 5.0},
            "pattern_vector": {"LOT-KH-001": 0.90, "LOT-KH-002": 0.90, "LOT-TS-004": 0.70},
            "pond_fulfillment": {"LOT-KH-001": 700.0, "LOT-KH-002": 700.0, "LOT-TS-004": 600.0},
        }
        ranked = self.svc.fuse_channels(partial_scores, lots_by_id=self.lots_by_id, mode="hybrid")
        by_id = {c.lot.lot_id: c for c in ranked}
        self.assertEqual(ranked[0].lot.lot_id, "LOT-KH-001")
        self.assertEqual(by_id["LOT-KH-002"].channel_details["bloodline_inverted"]["z"], -1.5)

    def test_empty_lots_returns_empty_result_safely(self) -> None:
        empty_svc = PondMultiRecallService(lots=[])
        q = RecallQuerySpec(
            request_id="Q-EMPTY",
            tokens=("红白",),
            canonical_strains=("KOHAKU",),
            preferred_bloodlines=(),
            min_length_cm=12.0,
            max_length_cm=15.0,
            pattern_query_vector=(0.5,) * 8,
        )
        res = empty_svc.recall(q)
        self.assertEqual(res.candidates, ())
        self.assertEqual(res.channel_counts["bloodline_inverted"], 0)

    def test_uniform_channel_scores_avoid_zero_variance_division_by_zero(self) -> None:
        uniform = {
            "bloodline_inverted": {"LOT-KH-001": 10.0, "LOT-KH-002": 10.0},
            "pattern_vector": {"LOT-KH-001": 0.8, "LOT-KH-002": 0.8},
            "pond_fulfillment": {"LOT-KH-001": 500.0, "LOT-KH-002": 500.0},
        }
        ranked = self.svc.fuse_channels(uniform, lots_by_id=self.lots_by_id, mode="zscore")
        self.assertEqual(len(ranked), 2)
        self.assertEqual(ranked[0].z_composite, 0.0)


if __name__ == "__main__":
    unittest.main()
