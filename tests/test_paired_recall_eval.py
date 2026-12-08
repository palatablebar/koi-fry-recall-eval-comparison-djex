"""Unit tests for old-vs-new paired ranking evaluation, report lifecycle, and checkpoint recovery."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from koi_fry_recall.paired_recall_eval import (
    CheckpointInputMismatchError,
    FinalizationBlockedError,
    PairedCaseInput,
    PairedEvalStore,
    PairedExclusionReason,
    PairedRecallEvalService,
    PairedReportNotFoundError,
    PairedReportStatus,
    PairPublishMode,
)


def _case(
    query_id: str,
    relevant: dict[str, float] | None = None,
    old: list[str] | None | tuple = ("LOT-OLD",),
    new: list[str] | None | tuple = ("LOT-NEW",),
    annotation_ready: bool = True,
) -> dict:
    return {
        "query_id": query_id,
        "relevant": relevant if relevant is not None else {"LOT-A": 2.0},
        "old_predictions": old,
        "new_predictions": new,
        "annotation_ready": annotation_ready,
    }


class TestPairedRecallEval(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.store = PairedEvalStore(Path(self.tmp_dir.name) / "paired.sqlite3")
        self.svc = PairedRecallEvalService(self.store)

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    # ---------------------------------------------------------- paired metrics

    def test_paired_metrics_compare_old_and_new_with_win_tie_loss_counts(self) -> None:
        cases = [
            # new wins recall: old misses, new hits
            _case("Q1", {"LOT-A": 2.0}, old=["LOT-X"], new=["LOT-A"]),
            # tie: identical rankings
            _case("Q2", {"LOT-A": 2.0}, old=["LOT-A"], new=["LOT-A"]),
            # old wins: old hits, new misses
            _case("Q3", {"LOT-A": 2.0}, old=["LOT-A"], new=["LOT-Y"]),
        ]
        report = self.svc.run_paired_evaluation(cases, k=3)
        recall = report["metrics"]["recall_at_k"]
        self.assertEqual(recall["new_better_count"], 1)
        self.assertEqual(recall["old_better_count"], 1)
        self.assertEqual(recall["tie_count"], 1)
        self.assertAlmostEqual(recall["old_mean"], 2.0 / 3.0, places=6)
        self.assertAlmostEqual(recall["new_mean"], 2.0 / 3.0, places=6)
        self.assertAlmostEqual(recall["mean_delta"], 0.0, places=6)
        self.assertEqual(report["scored_query_count"], 3)
        for case_row in report["cases"]:
            self.assertTrue(case_row["included_in_pair"])
            self.assertIsNotNone(case_row["old_outcome"])
            self.assertIsNotNone(case_row["new_outcome"])

    def test_empty_predictions_still_score_zero_but_missing_side_is_excluded(self) -> None:
        cases = [
            # Both sides present, new side empty -> included, new metrics zero
            _case("Q-EMPTY", {"LOT-A": 2.0}, old=["LOT-A"], new=[]),
            # Old side absent -> excluded from paired denominator entirely
            _case("Q-MISS", {"LOT-A": 2.0}, old=None, new=["LOT-A"]),
            # Both absent
            _case("Q-MISS-BOTH", {"LOT-A": 2.0}, old=None, new=None),
        ]
        report = self.svc.run_paired_evaluation(cases, k=3)
        self.assertEqual(report["scored_query_count"], 1)
        self.assertEqual(
            report["exclusion_counts"][PairedExclusionReason.MISSING_OLD_PREDICTIONS.value], 1
        )
        self.assertEqual(
            report["exclusion_counts"][PairedExclusionReason.MISSING_BOTH_PREDICTIONS.value], 1
        )
        empty_row = next(c for c in report["cases"] if c["query_id"] == "Q-EMPTY")
        self.assertTrue(empty_row["included_in_pair"])
        self.assertEqual(empty_row["new_outcome"]["bucket"], "EMPTY_PREDICTIONS")
        self.assertEqual(empty_row["new_outcome"]["recall_at_k"], 0.0)
        self.assertEqual(empty_row["delta_recall_at_k"], -1.0)
        miss_row = next(c for c in report["cases"] if c["query_id"] == "Q-MISS")
        self.assertFalse(miss_row["included_in_pair"])
        self.assertIsNone(miss_row["old_outcome"])
        self.assertIsNone(miss_row["new_outcome"])

    def test_alternative_prediction_key_names_are_accepted(self) -> None:
        cases = [
            {
                "query_id": "Q-ALIAS",
                "relevant": {"LOT-A": 2.0},
                "old_predicted_ids": ["LOT-X"],
                "new_predicted_ids": ["LOT-A"],
            }
        ]
        report = self.svc.run_paired_evaluation(cases, k=2)
        self.assertEqual(report["scored_query_count"], 1)
        self.assertEqual(report["metrics"]["recall_at_k"]["new_better_count"], 1)

    def test_empty_relevant_set_excluded_and_counted_separately(self) -> None:
        cases = [
            _case("Q-OK", {"LOT-A": 2.0}, old=["LOT-A"], new=["LOT-A"]),
            _case("Q-NO-REL", {}, old=[], new=[]),
        ]
        report = self.svc.run_paired_evaluation(cases, k=3)
        self.assertEqual(report["scored_query_count"], 1)
        self.assertEqual(
            report["exclusion_counts"][PairedExclusionReason.EMPTY_RELEVANT_SET.value], 1
        )

    # ---------------------------------------------------------- provisional / final

    def test_auto_mode_publishes_provisional_when_annotations_pending_and_final_when_complete(self) -> None:
        cases = [
            _case("Q1", annotation_ready=True),
            _case("Q-RARE", annotation_ready=False),
        ]
        provisional = self.svc.run_paired_evaluation(cases, k=3, publish_mode="AUTO")
        self.assertEqual(provisional["status"], PairedReportStatus.PROVISIONAL.value)
        self.assertEqual(provisional["pending_query_count"], 1)
        self.assertEqual(provisional["pending_query_ids"], ["Q-RARE"])

        completed = [dict(c, annotation_ready=True) for c in cases]
        final = self.svc.run_paired_evaluation(completed, k=3, publish_mode="AUTO")
        self.assertEqual(final["status"], PairedReportStatus.FINAL.value)
        self.assertEqual(final["pending_query_count"], 0)
        self.assertEqual(final["scored_query_count"], 2)

    def test_explicit_final_is_blocked_while_pending_but_provisional_allowed(self) -> None:
        cases = [_case("Q1"), _case("Q-RARE", annotation_ready=False)]
        provisional = self.svc.run_paired_evaluation(cases, publish_mode=PairPublishMode.PROVISIONAL)
        self.assertEqual(provisional["status"], PairedReportStatus.PROVISIONAL.value)

        with self.assertRaises(FinalizationBlockedError) as ctx:
            self.svc.run_paired_evaluation(cases, publish_mode=PairPublishMode.FINAL)
        self.assertEqual(ctx.exception.pending_query_ids, ["Q-RARE"])

        # The blocked FINAL attempt must not have inserted a report.
        self.assertEqual(len(self.svc.list_reports()), 1)

        completed = [dict(c, annotation_ready=True) for c in cases]
        final = self.svc.run_paired_evaluation(completed, publish_mode=PairPublishMode.FINAL)
        self.assertEqual(final["status"], PairedReportStatus.FINAL.value)

    # ---------------------------------------------------------- annotation revision / supersession

    def test_annotation_revision_supersedes_old_report_but_keeps_content_queryable(self) -> None:
        cases = [_case("Q1", {"LOT-A": 2.0}, old=["LOT-X"], new=["LOT-A"])]
        first = self.svc.run_paired_evaluation(cases, k=3)

        revised = [
            {**cases[0], "relevant": {"LOT-A": 2.0, "LOT-B": 3.0}, "new_predictions": ["LOT-A", "LOT-B"]}
        ]
        second = self.svc.run_paired_evaluation(revised, k=3)

        self.assertNotEqual(first["annotation_fingerprint"], second["annotation_fingerprint"])
        self.assertEqual(second["supersession_reason"], "ANNOTATION_REVISION")
        stale = self.svc.get_report(first["report_id"])
        self.assertEqual(stale["status"], PairedReportStatus.SUPERSEDED.value)
        self.assertEqual(stale["superseded_by"], second["report_id"])
        # Original snapshot content must remain available unchanged.
        self.assertEqual(len(stale["cases"]), 1)
        self.assertEqual(
            stale["cases"][0]["new_outcome"]["relevant_count"], 1
        )

    def test_reissue_with_unchanged_annotations_marks_report_reissue_reason(self) -> None:
        cases = [_case("Q1")]
        first = self.svc.run_paired_evaluation(cases, k=3)
        second = self.svc.run_paired_evaluation(cases, k=3)
        self.assertEqual(second["supersession_reason"], "REPORT_REISSUE")
        self.assertEqual(
            self.svc.get_report(first["report_id"])["supersession_reason"], "REPORT_REISSUE"
        )
        self.assertEqual(len(self.svc.list_reports()), 2)

    def test_get_unknown_report_raises_not_found(self) -> None:
        with self.assertRaises(PairedReportNotFoundError):
            self.svc.get_report("PR-DOES-NOT-EXIST")

    # ---------------------------------------------------------- checkpoint / resume

    def test_interrupted_run_resumes_and_never_scores_same_query_twice(self) -> None:
        cases = [_case(f"Q{i}") for i in range(5)]
        first = self.svc.run_paired_evaluation(cases, k=3, interrupt_after=2)
        self.assertEqual(first["scored_query_count"], 2)
        self.assertFalse(first["resumed_from_checkpoint"])

        checkpoints_after_first = self.store.load_checkpoints(first["run_id"])
        self.assertEqual(set(checkpoints_after_first.keys()), {("Q0", 0), ("Q1", 0)})

        second = self.svc.run_paired_evaluation(cases, k=3)
        self.assertEqual(second["run_id"], first["run_id"])
        self.assertTrue(second["resumed_from_checkpoint"])
        self.assertEqual(second["resumed_query_count"], 2)
        self.assertEqual(second["scored_query_count"], 5)

        # Each query has exactly one checkpoint row -> no duplicate scoring.
        final_checkpoints = self.store.load_checkpoints(second["run_id"])
        self.assertEqual(len(final_checkpoints), 5)

    def test_explicit_run_id_resumes_and_rejects_revised_payload(self) -> None:
        cases = [_case("Q1"), _case("Q2")]
        first = self.svc.run_paired_evaluation(cases, k=3, run_id="RUN-MANUAL-1", interrupt_after=1)
        second = self.svc.run_paired_evaluation(cases, k=3, run_id="RUN-MANUAL-1")
        self.assertEqual(second["run_id"], "RUN-MANUAL-1")
        self.assertEqual(second["scored_query_count"], 2)

        revised = [dict(c, new_predictions=["LOT-CHANGED"]) for c in cases]
        with self.assertRaises(CheckpointInputMismatchError):
            self.svc.run_paired_evaluation(revised, k=3, run_id="RUN-MANUAL-1")

    def test_duplicate_query_ids_are_skipped_and_only_scored_once(self) -> None:
        cases = [_case("Q1"), _case("Q1"), _case("Q2")]
        report = self.svc.run_paired_evaluation(cases, k=3)
        self.assertEqual(report["expected_query_count"], 2)
        self.assertEqual(report["duplicate_query_count"], 1)
        self.assertEqual(
            report["exclusion_counts"][PairedExclusionReason.DUPLICATE_QUERY_SKIPPED.value], 1
        )
        checkpoints = self.store.load_checkpoints(report["run_id"])
        self.assertEqual(len(checkpoints), 3)  # one row per input occurrence, dedupe outcome persisted
        # Re-running the same payload must not raise on duplicate checkpoints.
        again = self.svc.run_paired_evaluation(cases, k=3)
        self.assertEqual(again["duplicate_query_count"], 1)

    # ---------------------------------------------------------- input validation

    def test_invalid_k_and_bad_payload_structures_raise(self) -> None:
        with self.assertRaises(ValueError):
            self.svc.run_paired_evaluation([_case("Q1")], k=0)
        with self.assertRaises(ValueError):
            PairedCaseInput.from_mapping(
                {"query_id": "Q-BAD", "relevant": "not-a-dict", "old_predictions": [], "new_predictions": []}
            )
        with self.assertRaises(ValueError):
            PairedCaseInput.from_mapping(
                {"query_id": "Q-BAD", "relevant": {}, "old_predictions": "nope", "new_predictions": []}
            )

    def test_full_report_serialization_contains_lifecycle_and_coverage_fields(self) -> None:
        report = self.svc.run_paired_evaluation([_case("Q1"), _case("Q2", annotation_ready=False)], k=3)
        for key in (
            "report_id",
            "run_id",
            "status",
            "publish_mode",
            "k",
            "annotation_fingerprint",
            "input_fingerprint",
            "expected_query_count",
            "scored_query_count",
            "pending_query_count",
            "pending_query_ids",
            "excluded_query_count",
            "exclusion_counts",
            "metrics",
            "cases",
            "created_at",
            "published_at",
            "superseded_at",
            "resumed_from_checkpoint",
        ):
            self.assertIn(key, report)
        self.assertEqual(set(report["metrics"].keys()), {"recall_at_k", "mrr", "ndcg_at_k"})


if __name__ == "__main__":
    unittest.main()
