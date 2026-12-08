"""Unit tests for Recall@k, MRR, NDCG@k, empty relevant sets, and all-negative bucketing."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from koi_fry_recall.fry_recall_eval import (
    CaseBucketType,
    EvalCaseInput,
    FryRecallEvalService,
)


class TestFryRecallEval(unittest.TestCase):
    def setUp(self) -> None:
        self.eval_svc = FryRecallEvalService()

    def test_recall_mrr_and_ndcg_match_exact_hand_calculation(self) -> None:
        # relevant: A=3.0, B=1.0; preds: [X, A, B] at k=3
        # Recall@3 = 2/2 = 1.0; MRR = 1/2 = 0.5
        # DCG@3 = (2^3 - 1)/log2(3) + (2^1 - 1)/log2(4) = 7/log2(3) + 1/2
        # IDCG@3 = (2^3 - 1)/log2(2) + (2^1 - 1)/log2(3) = 7 + 1/log2(3)
        case = EvalCaseInput(
            query_id="Q-HAND",
            relevant={"A": 3.0, "B": 1.0},
            predicted_ids=("X", "A", "B"),
        )
        report = self.eval_svc.evaluate([case], k=3)
        expected_dcg = 7.0 / math.log2(3.0) + 1.0 / math.log2(4.0)
        expected_idcg = 7.0 / math.log2(2.0) + 1.0 / math.log2(3.0)
        self.assertEqual(report.status_code, "OK")
        self.assertAlmostEqual(report.recall_at_k, 1.0, places=6)
        self.assertAlmostEqual(report.mrr, 0.5, places=6)
        self.assertAlmostEqual(report.ndcg_at_k, expected_dcg / expected_idcg, places=6)

    def test_empty_relevant_set_is_bucketed_and_excluded_from_positive_denominator(self) -> None:
        cases = [
            {"query_id": "Q-POS", "relevant": {"LOT-1": 2.0}, "predicted_ids": ["LOT-1"]},
            {"query_id": "Q-EMPTY-ABSTAIN", "relevant": {}, "predicted_ids": []},
            {"query_id": "Q-EMPTY-FALSE-POS", "relevant": {}, "predicted_ids": ["LOT-2"]},
        ]
        report = self.eval_svc.evaluate(cases, k=3)
        self.assertEqual(report.denominator_cases, 1)
        self.assertEqual(report.bucket_counts[CaseBucketType.EMPTY_RELEVANT_SET.value], 2)
        self.assertAlmostEqual(report.recall_at_k, 1.0, places=6)
        self.assertAlmostEqual(report.empty_relevant_abstention_rate or 0.0, 0.5, places=6)

    def test_all_empty_relevant_sets_do_not_divide_by_zero(self) -> None:
        cases = [
            {"query_id": "Q-E1", "relevant": {}, "predicted_ids": []},
            {"query_id": "Q-E2", "relevant": {}, "predicted_ids": []},
        ]
        report = self.eval_svc.evaluate(cases, k=3)
        self.assertEqual(report.status_code, "ALL_EMPTY_RELEVANT_SETS")
        self.assertEqual(report.denominator_cases, 0)
        self.assertEqual(report.recall_at_k, 0.0)
        self.assertEqual(report.mrr, 0.0)
        self.assertEqual(report.ndcg_at_k, 0.0)
        self.assertAlmostEqual(report.empty_relevant_abstention_rate or 0.0, 1.0, places=6)

    def test_all_negative_bucket_explicitly_counted_and_flagged_on_collapse(self) -> None:
        cases = [
            {"query_id": "Q-NEG-1", "relevant": {"LOT-A": 2.0}, "predicted_ids": ["LOT-X", "LOT-Y"]},
            {"query_id": "Q-NEG-2", "relevant": {"LOT-B": 3.0}, "predicted_ids": ["LOT-Z"]},
        ]
        report = self.eval_svc.evaluate(cases, k=3)
        self.assertEqual(report.status_code, "ALL_NEGATIVE_COLLAPSE")
        self.assertEqual(report.bucket_counts[CaseBucketType.ALL_NEGATIVE_BUCKET.value], 2)
        self.assertAlmostEqual(report.all_negative_rate, 1.0, places=6)
        self.assertEqual(report.recall_at_k, 0.0)

    def test_empty_predictions_with_relevant_items_scores_zero_and_buckets_separately(self) -> None:
        cases = [
            {"query_id": "Q-NOPRED", "relevant": {"LOT-A": 2.0}, "predicted_ids": []},
        ]
        report = self.eval_svc.evaluate(cases, k=3)
        self.assertEqual(report.bucket_counts[CaseBucketType.EMPTY_PREDICTIONS.value], 1)
        self.assertEqual(report.denominator_cases, 1)
        self.assertEqual(report.recall_at_k, 0.0)
        self.assertEqual(report.mrr, 0.0)
        self.assertEqual(report.ndcg_at_k, 0.0)

    def test_duplicate_predictions_are_deduplicated_without_inflating_recall(self) -> None:
        case = EvalCaseInput(
            query_id="Q-DUP",
            relevant={"LOT-A": 2.0, "LOT-B": 2.0},
            predicted_ids=("LOT-A", "LOT-A", "LOT-A"),
        )
        outcome = self.eval_svc.evaluate_case(case, k=3)
        self.assertAlmostEqual(outcome.recall_at_k or 0.0, 0.5, places=6)
        self.assertEqual(outcome.hit_count, 1)

    def test_no_cases_and_invalid_k_handled_cleanly(self) -> None:
        empty_rep = self.eval_svc.evaluate([], k=5)
        self.assertEqual(empty_rep.status_code, "NO_CASES_PROVIDED")
        self.assertEqual(empty_rep.total_cases, 0)
        with self.assertRaises(ValueError):
            self.eval_svc.evaluate([], k=0)


if __name__ == "__main__":
    unittest.main()
