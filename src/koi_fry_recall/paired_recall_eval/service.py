"""Old-vs-new paired ranking evaluation with provisional/final publishing and resumable checkpoints."""

from __future__ import annotations

import hashlib
from typing import Any, Iterable
from uuid import uuid4

from ..fry_recall_eval import EvalCaseInput, FryRecallEvalService
from ..koi_wal_vault import canonical_json, utc_now_iso
from .contracts import (
    PAIRED_METRIC_NAMES,
    CheckpointInputMismatchError,
    FinalizationBlockedError,
    PairedCaseInput,
    PairedEvalReport,
    PairedExclusionReason,
    PairedMetricSummary,
    PairedQueryOutcome,
    PairedReportNotFoundError,
    PairedReportStatus,
    PairPublishMode,
)
from ..fry_recall_eval.contracts import CaseBucketType, EvalCaseOutcome
from .store import PairedEvalStore

METRIC_TIE_TOLERANCE = 1e-12


def _sha256_of(material: Any) -> str:
    return hashlib.sha256(canonical_json(material).encode("utf-8")).hexdigest()


def _reconstruct_base_outcome(raw: dict[str, Any]) -> EvalCaseOutcome:
    return EvalCaseOutcome(
        query_id=str(raw["query_id"]),
        bucket=CaseBucketType(str(raw["bucket"])),
        recall_at_k=raw["recall_at_k"],
        mrr=raw["mrr"],
        ndcg_at_k=raw["ndcg_at_k"],
        hit_count=int(raw["hit_count"]),
        relevant_count=int(raw["relevant_count"]),
        predicted_count=int(raw["predicted_count"]),
        abstention_correct=raw["abstention_correct"],
    )


def _reconstruct_paired_outcome(raw: dict[str, Any]) -> PairedQueryOutcome:
    reason_raw = raw.get("exclusion_reason")
    return PairedQueryOutcome(
        query_id=str(raw["query_id"]),
        included_in_pair=bool(raw["included_in_pair"]),
        annotation_ready=bool(raw["annotation_ready"]),
        exclusion_reason=PairedExclusionReason(reason_raw) if reason_raw is not None else None,
        old_outcome=(
            _reconstruct_base_outcome(raw["old_outcome"]) if raw.get("old_outcome") is not None else None
        ),
        new_outcome=(
            _reconstruct_base_outcome(raw["new_outcome"]) if raw.get("new_outcome") is not None else None
        ),
        delta_recall_at_k=raw.get("delta_recall_at_k"),
        delta_mrr=raw.get("delta_mrr"),
        delta_ndcg_at_k=raw.get("delta_ndcg_at_k"),
    )


class PairedRecallEvalService:
    """Computes paired old-vs-new ranking metrics, manages provisional/final reports, and resumes from disk."""

    def __init__(self, store: PairedEvalStore) -> None:
        self._store = store
        self._base_eval = FryRecallEvalService()

    # ------------------------------------------------------------------ public API

    def run_paired_evaluation(
        self,
        raw_cases: Iterable[dict[str, Any] | PairedCaseInput],
        k: int = 3,
        publish_mode: str | PairPublishMode = PairPublishMode.AUTO,
        run_id: str | None = None,
        note: str = "",
        interrupt_after: int | None = None,
    ) -> dict[str, Any]:
        """Run (or resume) a paired evaluation run and publish the resulting report.

        ``interrupt_after`` limits how many *new* queries are scored in this invocation;
        the saved checkpoint lets a follow-up invocation resume without re-scoring.
        """
        if k <= 0:
            raise ValueError(f"Evaluation cutoff k must be positive, got {k}")
        mode = self._parse_publish_mode(publish_mode)

        parsed_cases = [
            item if isinstance(item, PairedCaseInput) else PairedCaseInput.from_mapping(item)
            for item in raw_cases
        ]
        unique_cases = self._dedupe_cases(parsed_cases)

        input_fingerprint = _sha256_of([case.canonical_material() for case in unique_cases])
        annotation_fingerprint = _sha256_of([case.fingerprint_material() for case in unique_cases])

        run_id, resumed_query_count = self._resolve_run(
            run_id=run_id,
            input_fingerprint=input_fingerprint,
            annotation_fingerprint=annotation_fingerprint,
            k=k,
            total_unique=len(unique_cases),
        )

        saved = self._store.load_checkpoints(run_id)
        outcomes: list[PairedQueryOutcome] = []
        newly_scored = 0
        interrupted = False
        all_slots = self._occurrence_slots(parsed_cases)

        # Iterate every input occurrence in original order; the checkpoint slot is the
        # stable (query_id, occurrence_index) pair, so resumes and duplicate ids are exact.
        for case, slot in zip(parsed_cases, all_slots):
            if slot in saved:
                outcomes.append(_reconstruct_paired_outcome(saved[slot]))
                continue
            if interrupt_after is not None and newly_scored >= interrupt_after:
                interrupted = True
                break
            # Occurrence 0 is the first (scored) appearance; later occurrences are duplicates.
            if slot[1] > 0:
                outcome = self._build_duplicate_outcome(case.query_id)
            else:
                outcome = self._score_case(case, k=k)
            self._store.save_checkpoint(run_id, slot[0], slot[1], outcome.to_dict())
            saved[slot] = outcome.to_dict()
            outcomes.append(outcome)
            newly_scored += 1

        total_occurrences = len(parsed_cases)
        if not interrupted and len(saved) >= total_occurrences:
            self._store.mark_run_completed(run_id)

        # Both parsed_cases and the saved checkpoints follow the same occurrence sequence,
        # so reconstruct every input position in original order (covers resumed runs).
        outcomes = [
            _reconstruct_paired_outcome(saved[slot]) for slot in all_slots if slot in saved
        ]

        pending_ids = [c.query_id for c in unique_cases if not c.annotation_ready]
        report = self._build_report(
            run_id=run_id,
            mode=mode,
            k=k,
            annotation_fingerprint=annotation_fingerprint,
            input_fingerprint=input_fingerprint,
            unique_cases=unique_cases,
            outcomes=outcomes,
            pending_ids=pending_ids,
            note=note,
            resumed_from_checkpoint=resumed_query_count > 0,
            resumed_query_count=resumed_query_count,
        )

        supersession_reason = self._determine_supersession_reason(annotation_fingerprint)
        report_dict = report.to_dict()
        report_dict["supersession_reason"] = supersession_reason
        self._store.insert_report(report_dict)
        stored = self._store.get_report_row(report.report_id)
        # The row's own supersession columns describe how LATER reports retire it (null at
        # publication); the reason this report retired its predecessors lives on their rows.
        stored["supersession_reason"] = supersession_reason
        return stored  # type: ignore[return-value]

    def get_report(self, report_id: str) -> dict[str, Any]:
        """Return one report snapshot; superseded content remains fully queryable."""
        row = self._store.get_report_row(report_id)
        if row is None:
            raise PairedReportNotFoundError(f"Paired report {report_id!r} does not exist")
        return row

    def list_reports(self) -> list[dict[str, Any]]:
        """List every report including superseded history, newest first."""
        return self._store.list_report_rows()

    # ------------------------------------------------------------------ internals

    @staticmethod
    def _parse_publish_mode(publish_mode: str | PairPublishMode) -> PairPublishMode:
        if isinstance(publish_mode, PairPublishMode):
            return publish_mode
        try:
            return PairPublishMode(str(publish_mode).upper())
        except ValueError as exc:
            raise ValueError(
                f"Unsupported publish_mode {publish_mode!r}; choose AUTO, PROVISIONAL, or FINAL"
            ) from exc

    @staticmethod
    def _dedupe_cases(cases: list[PairedCaseInput]) -> list[PairedCaseInput]:
        """Return first-occurrence cases in input order; later occurrences are tracked via slots."""
        seen: set[str] = set()
        unique: list[PairedCaseInput] = []
        for case in cases:
            if case.query_id not in seen:
                seen.add(case.query_id)
                unique.append(case)
        return unique

    @staticmethod
    def _occurrence_slots(cases: list[PairedCaseInput]) -> list[tuple[str, int]]:
        """Assign each input occurrence its stable (query_id, occurrence_index) checkpoint slot."""
        seen_counts: dict[str, int] = {}
        slots: list[tuple[str, int]] = []
        for case in cases:
            occurrence = seen_counts.get(case.query_id, 0)
            seen_counts[case.query_id] = occurrence + 1
            slots.append((case.query_id, occurrence))
        return slots

    def _resolve_run(
        self,
        run_id: str | None,
        input_fingerprint: str,
        annotation_fingerprint: str,
        k: int,
        total_unique: int,
    ) -> tuple[str, int]:
        if run_id is not None:
            existing = self._store.get_run(run_id)
            if existing is not None and str(existing["input_fingerprint"]) != input_fingerprint:
                raise CheckpointInputMismatchError(
                    f"Run {run_id!r} was saved with a different input payload fingerprint; "
                    "start a new run instead of resuming with revised data"
                )
            self._store.ensure_run(run_id, input_fingerprint, annotation_fingerprint, k, total_unique)
            return run_id, len(self._store.load_checkpoints(run_id))

        open_run = self._store.find_open_run(input_fingerprint)
        if open_run is not None:
            rid = str(open_run["run_id"])
            checkpoint_count = len(self._store.load_checkpoints(rid))
            return rid, checkpoint_count

        new_run_id = f"RUN-{_sha256_of(input_fingerprint)[:16].upper()}"
        self._store.ensure_run(new_run_id, input_fingerprint, annotation_fingerprint, k, total_unique)
        return new_run_id, 0

    def _score_case(self, case: PairedCaseInput, k: int) -> PairedQueryOutcome:
        # Pending annotation takes precedence: the query is not yet eligible for any metric.
        if not case.annotation_ready:
            return self._build_excluded_outcome(case, PairedExclusionReason.PENDING_ANNOTATION)

        if not case.relevant:
            return self._build_excluded_outcome(case, PairedExclusionReason.EMPTY_RELEVANT_SET)

        if case.old_predicted_ids is None and case.new_predicted_ids is None:
            return self._build_excluded_outcome(case, PairedExclusionReason.MISSING_BOTH_PREDICTIONS)
        if case.old_predicted_ids is None:
            return self._build_excluded_outcome(case, PairedExclusionReason.MISSING_OLD_PREDICTIONS)
        if case.new_predicted_ids is None:
            return self._build_excluded_outcome(case, PairedExclusionReason.MISSING_NEW_PREDICTIONS)

        # Both sides exist. Empty tuples are legitimate (empty) predictions and still score zero.
        old_outcome = self._base_eval.evaluate_case(
            EvalCaseInput(
                query_id=case.query_id,
                relevant=case.relevant,
                predicted_ids=case.old_predicted_ids,
                description=case.description,
            ),
            k=k,
        )
        new_outcome = self._base_eval.evaluate_case(
            EvalCaseInput(
                query_id=case.query_id,
                relevant=case.relevant,
                predicted_ids=case.new_predicted_ids,
                description=case.description,
            ),
            k=k,
        )
        return PairedQueryOutcome(
            query_id=case.query_id,
            included_in_pair=True,
            annotation_ready=True,
            exclusion_reason=None,
            old_outcome=old_outcome,
            new_outcome=new_outcome,
            delta_recall_at_k=(new_outcome.recall_at_k or 0.0) - (old_outcome.recall_at_k or 0.0),
            delta_mrr=(new_outcome.mrr or 0.0) - (old_outcome.mrr or 0.0),
            delta_ndcg_at_k=(new_outcome.ndcg_at_k or 0.0) - (old_outcome.ndcg_at_k or 0.0),
        )

    @staticmethod
    def _build_excluded_outcome(
        case: PairedCaseInput, reason: PairedExclusionReason
    ) -> PairedQueryOutcome:
        return PairedQueryOutcome(
            query_id=case.query_id,
            included_in_pair=False,
            annotation_ready=case.annotation_ready,
            exclusion_reason=reason,
            old_outcome=None,
            new_outcome=None,
        )

    @staticmethod
    def _build_duplicate_outcome(query_id: str) -> PairedQueryOutcome:
        return PairedQueryOutcome(
            query_id=query_id,
            included_in_pair=False,
            annotation_ready=True,
            exclusion_reason=PairedExclusionReason.DUPLICATE_QUERY_SKIPPED,
            old_outcome=None,
            new_outcome=None,
        )

    def _build_report(
        self,
        run_id: str,
        mode: PairPublishMode,
        k: int,
        annotation_fingerprint: str,
        input_fingerprint: str,
        unique_cases: list[PairedCaseInput],
        outcomes: list[PairedQueryOutcome],
        pending_ids: list[str],
        note: str,
        resumed_from_checkpoint: bool,
        resumed_query_count: int,
    ) -> PairedEvalReport:
        included = [o for o in outcomes if o.included_in_pair]
        excluded = [o for o in outcomes if not o.included_in_pair]
        exclusion_counts = {reason.value: 0 for reason in PairedExclusionReason}
        for outcome in excluded:
            if outcome.exclusion_reason is not None:
                exclusion_counts[outcome.exclusion_reason.value] += 1

        metrics: dict[str, PairedMetricSummary] = {}
        for metric in PAIRED_METRIC_NAMES:
            metrics[metric] = self._summarize_metric(metric, included)

        if mode is PairPublishMode.FINAL:
            status = PairedReportStatus.FINAL
        elif mode is PairPublishMode.PROVISIONAL:
            status = PairedReportStatus.PROVISIONAL
        else:
            status = PairedReportStatus.FINAL if not pending_ids else PairedReportStatus.PROVISIONAL

        if status is PairedReportStatus.FINAL and pending_ids:
            raise FinalizationBlockedError(pending_ids)

        report_id = f"PR-{_sha256_of((run_id, annotation_fingerprint, k, mode.value))[:12].upper()}-{uuid4().hex[:8].upper()}"
        now = utc_now_iso()
        return PairedEvalReport(
            report_id=report_id,
            run_id=run_id,
            status=status,
            publish_mode=mode,
            k=k,
            annotation_fingerprint=annotation_fingerprint,
            input_fingerprint=input_fingerprint,
            expected_query_count=len(unique_cases),
            scored_query_count=len(included),
            pending_query_count=len(pending_ids),
            pending_query_ids=tuple(pending_ids),
            excluded_query_count=len(excluded),
            exclusion_counts=exclusion_counts,
            duplicate_query_count=exclusion_counts[PairedExclusionReason.DUPLICATE_QUERY_SKIPPED.value],
            metrics=metrics,
            cases=tuple(outcomes),
            created_at=now,
            published_at=now,
            note=note,
            resumed_from_checkpoint=resumed_from_checkpoint,
            resumed_query_count=resumed_query_count,
        )

    @staticmethod
    def _summarize_metric(metric: str, included: list[PairedQueryOutcome]) -> PairedMetricSummary:
        delta_attr = f"delta_{metric}"
        old_values: list[float] = []
        new_values: list[float] = []
        deltas: list[float] = []
        new_better = old_better = ties = 0
        for outcome in included:
            old_value = float(getattr(outcome.old_outcome, metric) or 0.0)
            new_value = float(getattr(outcome.new_outcome, metric) or 0.0)
            delta = float(getattr(outcome, delta_attr) or 0.0)
            old_values.append(old_value)
            new_values.append(new_value)
            deltas.append(delta)
            if delta > METRIC_TIE_TOLERANCE:
                new_better += 1
            elif delta < -METRIC_TIE_TOLERANCE:
                old_better += 1
            else:
                ties += 1
        denom = len(included)
        if denom == 0:
            return PairedMetricSummary(
                metric=metric,
                old_mean=0.0,
                new_mean=0.0,
                mean_delta=0.0,
                new_better_count=0,
                old_better_count=0,
                tie_count=0,
            )
        return PairedMetricSummary(
            metric=metric,
            old_mean=sum(old_values) / denom,
            new_mean=sum(new_values) / denom,
            mean_delta=sum(deltas) / denom,
            new_better_count=new_better,
            old_better_count=old_better,
            tie_count=ties,
        )

    def _determine_supersession_reason(self, annotation_fingerprint: str) -> str:
        prior = self._store.list_report_rows()
        if not prior:
            return "INITIAL_PUBLICATION"
        previous_fingerprints = {str(row.get("annotation_fingerprint")) for row in prior}
        if annotation_fingerprint in previous_fingerprints:
            return "REPORT_REISSUE"
        return "ANNOTATION_REVISION"
