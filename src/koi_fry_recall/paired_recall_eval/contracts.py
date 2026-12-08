"""Data contracts for old-vs-new ranking paired offline evaluation reports."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from ..fry_recall_eval.contracts import EvalCaseOutcome


class PairedReportStatus(str, Enum):
    """Lifecycle of a paired report. Superseded reports stay readable and are never deleted."""

    PROVISIONAL = "PROVISIONAL"
    FINAL = "FINAL"
    SUPERSEDED = "SUPERSEDED"


class PairPublishMode(str, Enum):
    """Controls whether a run may publish a provisional report before late annotations arrive."""

    AUTO = "AUTO"
    PROVISIONAL = "PROVISIONAL"
    FINAL = "FINAL"


class PairedExclusionReason(str, Enum):
    """Why a query cannot enter the paired-metric denominator."""

    MISSING_OLD_PREDICTIONS = "MISSING_OLD_PREDICTIONS"
    MISSING_NEW_PREDICTIONS = "MISSING_NEW_PREDICTIONS"
    MISSING_BOTH_PREDICTIONS = "MISSING_BOTH_PREDICTIONS"
    EMPTY_RELEVANT_SET = "EMPTY_RELEVANT_SET"
    PENDING_ANNOTATION = "PENDING_ANNOTATION"
    DUPLICATE_QUERY_SKIPPED = "DUPLICATE_QUERY_SKIPPED"


PAIRED_METRIC_NAMES: tuple[str, ...] = ("recall_at_k", "mrr", "ndcg_at_k")


@dataclass(frozen=True)
class PairedCaseInput:
    """One query carrying both the legacy and the candidate ranking predictions.

    ``None`` on either prediction side means the side is absent from the source data
    (the query must be excluded from paired metrics). An empty tuple means the ranker
    ran and returned nothing: the query stays scorable and receives zero metrics.
    """

    query_id: str
    relevant: dict[str, float]
    old_predicted_ids: tuple[str, ...] | None
    new_predicted_ids: tuple[str, ...] | None
    annotation_ready: bool = True
    description: str = ""

    @classmethod
    def from_mapping(cls, raw: dict[str, Any]) -> "PairedCaseInput":
        """Construct from a JSON case record, tolerating both prediction key naming styles."""
        if not isinstance(raw, dict):
            raise ValueError("Paired eval case must be a JSON object")
        query_id = str(raw.get("query_id") or "Q-UNKNOWN")

        rel_raw = raw.get("relevant") or {}
        if not isinstance(rel_raw, dict):
            raise ValueError(f"Case {query_id!r} 'relevant' must be an object mapping lot_id -> grade")
        relevant = {str(k): float(v) for k, v in rel_raw.items() if float(v) > 0.0}

        old_preds = cls._extract_side(raw, ("old_predictions", "old_predicted_ids", "old"), query_id, "old")
        new_preds = cls._extract_side(raw, ("new_predictions", "new_predicted_ids", "new"), query_id, "new")

        annotation_ready = raw.get("annotation_ready", True)
        return cls(
            query_id=query_id,
            relevant=relevant,
            old_predicted_ids=old_preds,
            new_predicted_ids=new_preds,
            annotation_ready=bool(annotation_ready),
            description=str(raw.get("description", "")),
        )

    @staticmethod
    def _extract_side(
        raw: dict[str, Any],
        keys: tuple[str, ...],
        query_id: str,
        side: str,
    ) -> tuple[str, ...] | None:
        present = next((key for key in keys if key in raw and raw[key] is not None), None)
        if present is None:
            return None
        value = raw[present]
        if not isinstance(value, (list, tuple)):
            raise ValueError(f"Case {query_id!r} {side} predictions must be an array or null")
        return tuple(str(pid) for pid in value)

    def fingerprint_material(self) -> dict[str, Any]:
        """Canonical annotation material used to detect revised or newly completed ground-truth data."""
        return {
            "query_id": self.query_id,
            "relevant": dict(sorted(self.relevant.items())),
            "annotation_ready": self.annotation_ready,
        }

    def canonical_material(self) -> dict[str, Any]:
        """Full deterministic material used to validate a resumed checkpoint."""
        return {
            "query_id": self.query_id,
            "relevant": dict(sorted(self.relevant.items())),
            "old_predicted_ids": None if self.old_predicted_ids is None else list(self.old_predicted_ids),
            "new_predicted_ids": None if self.new_predicted_ids is None else list(self.new_predicted_ids),
            "annotation_ready": self.annotation_ready,
            "description": self.description,
        }


@dataclass(frozen=True)
class PairedQueryOutcome:
    """Per-query paired breakdown. Excluded queries carry no metric deltas."""

    query_id: str
    included_in_pair: bool
    annotation_ready: bool
    exclusion_reason: PairedExclusionReason | None
    old_outcome: EvalCaseOutcome | None
    new_outcome: EvalCaseOutcome | None
    delta_recall_at_k: float | None = None
    delta_mrr: float | None = None
    delta_ndcg_at_k: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize the paired per-query outcome."""
        return {
            "query_id": self.query_id,
            "included_in_pair": self.included_in_pair,
            "annotation_ready": self.annotation_ready,
            "exclusion_reason": self.exclusion_reason.value if self.exclusion_reason is not None else None,
            "old_outcome": self.old_outcome.to_dict() if self.old_outcome is not None else None,
            "new_outcome": self.new_outcome.to_dict() if self.new_outcome is not None else None,
            "delta_recall_at_k": (
                round(self.delta_recall_at_k, 6) if self.delta_recall_at_k is not None else None
            ),
            "delta_mrr": round(self.delta_mrr, 6) if self.delta_mrr is not None else None,
            "delta_ndcg_at_k": (
                round(self.delta_ndcg_at_k, 6) if self.delta_ndcg_at_k is not None else None
            ),
        }


@dataclass(frozen=True)
class PairedMetricSummary:
    """Aggregate paired comparison for one metric, including win/tie/loss counts."""

    metric: str
    old_mean: float
    new_mean: float
    mean_delta: float
    new_better_count: int
    old_better_count: int
    tie_count: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize one metric's paired summary."""
        return {
            "metric": self.metric,
            "old_mean": round(self.old_mean, 6),
            "new_mean": round(self.new_mean, 6),
            "mean_delta": round(self.mean_delta, 6),
            "new_better_count": self.new_better_count,
            "old_better_count": self.old_better_count,
            "tie_count": self.tie_count,
        }


@dataclass(frozen=True)
class PairedEvalReport:
    """Published old-vs-new paired report with coverage, provenance, and lifecycle fields."""

    report_id: str
    run_id: str
    status: PairedReportStatus
    publish_mode: PairPublishMode
    k: int
    annotation_fingerprint: str
    input_fingerprint: str
    expected_query_count: int
    scored_query_count: int
    pending_query_count: int
    pending_query_ids: tuple[str, ...]
    excluded_query_count: int
    exclusion_counts: dict[str, int]
    duplicate_query_count: int
    metrics: dict[str, PairedMetricSummary]
    cases: tuple[PairedQueryOutcome, ...]
    created_at: str
    published_at: str
    superseded_at: str | None = None
    superseded_by: str | None = None
    supersession_reason: str | None = None
    note: str = ""
    resumed_from_checkpoint: bool = False
    resumed_query_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize the full paired report, including superseded lifecycle metadata."""
        return {
            "report_id": self.report_id,
            "run_id": self.run_id,
            "status": self.status.value,
            "publish_mode": self.publish_mode.value,
            "k": self.k,
            "annotation_fingerprint": self.annotation_fingerprint,
            "input_fingerprint": self.input_fingerprint,
            "expected_query_count": self.expected_query_count,
            "scored_query_count": self.scored_query_count,
            "pending_query_count": self.pending_query_count,
            "pending_query_ids": list(self.pending_query_ids),
            "excluded_query_count": self.excluded_query_count,
            "exclusion_counts": dict(self.exclusion_counts),
            "duplicate_query_count": self.duplicate_query_count,
            "metrics": {name: self.metrics[name].to_dict() for name in PAIRED_METRIC_NAMES},
            "cases": [case.to_dict() for case in self.cases],
            "created_at": self.created_at,
            "published_at": self.published_at,
            "superseded_at": self.superseded_at,
            "superseded_by": self.superseded_by,
            "supersession_reason": self.supersession_reason,
            "note": self.note,
            "resumed_from_checkpoint": self.resumed_from_checkpoint,
            "resumed_query_count": self.resumed_query_count,
        }


class FinalizationBlockedError(RuntimeError):
    """Raised when a FINAL report is requested but rare-pattern annotations are still pending."""

    def __init__(self, pending_query_ids: list[str]) -> None:
        super().__init__(
            f"Cannot publish FINAL paired report: {len(pending_query_ids)} query annotation(s) still pending"
        )
        self.pending_query_ids = list(pending_query_ids)


class PairedReportNotFoundError(LookupError):
    """Raised when a requested paired report id does not exist in the report store."""


class CheckpointInputMismatchError(ValueError):
    """Raised when a resumed run payload does not match the fingerprint saved in the checkpoint."""
