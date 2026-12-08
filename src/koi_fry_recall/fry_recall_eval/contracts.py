"""Data contracts and bucket enumerations for koi fry recall evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class CaseBucketType(str, Enum):
    """Explicit evaluation bucket preventing empty-relevant division by zero or masked zero-hit failure."""

    EVALUATED_POSITIVE = "EVALUATED_POSITIVE"
    EMPTY_RELEVANT_SET = "EMPTY_RELEVANT_SET"
    EMPTY_PREDICTIONS = "EMPTY_PREDICTIONS"
    ALL_NEGATIVE_BUCKET = "ALL_NEGATIVE_BUCKET"


@dataclass(frozen=True)
class EvalCaseInput:
    """Single evaluation query with graded ground-truth relevance and predicted lot IDs."""

    query_id: str
    relevant: dict[str, float]
    predicted_ids: tuple[str, ...]
    description: str = ""

    @classmethod
    def from_mapping(cls, raw: dict[str, Any]) -> "EvalCaseInput":
        """Construct EvalCaseInput from JSON case record."""
        rel_raw = raw.get("relevant") or {}
        if not isinstance(rel_raw, dict):
            raise ValueError("Case 'relevant' must be an object mapping lot_id -> relevance grade")
        preds_raw = raw.get("predicted_ids") or ()
        if not isinstance(preds_raw, (list, tuple)):
            raise ValueError("Case 'predicted_ids' must be an array")
        relevant = {str(k): float(v) for k, v in rel_raw.items() if float(v) > 0.0}
        return cls(
            query_id=str(raw.get("query_id") or "Q-UNKNOWN"),
            relevant=relevant,
            predicted_ids=tuple(str(pid) for pid in preds_raw),
            description=str(raw.get("description", "")),
        )


@dataclass(frozen=True)
class EvalCaseOutcome:
    """Per-query metric breakdown and explicit bucket classification."""

    query_id: str
    bucket: CaseBucketType
    recall_at_k: float | None
    mrr: float | None
    ndcg_at_k: float | None
    hit_count: int
    relevant_count: int
    predicted_count: int
    abstention_correct: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize per-query metric outcome."""
        return {
            "query_id": self.query_id,
            "bucket": self.bucket.value,
            "recall_at_k": round(self.recall_at_k, 6) if self.recall_at_k is not None else None,
            "mrr": round(self.mrr, 6) if self.mrr is not None else None,
            "ndcg_at_k": round(self.ndcg_at_k, 6) if self.ndcg_at_k is not None else None,
            "hit_count": self.hit_count,
            "relevant_count": self.relevant_count,
            "predicted_count": self.predicted_count,
            "abstention_correct": self.abstention_correct,
        }


@dataclass(frozen=True)
class RecallEvalReport:
    """Aggregated offline recall metrics with explicit denominator and bucket counts."""

    k: int
    total_cases: int
    denominator_cases: int
    recall_at_k: float
    mrr: float
    ndcg_at_k: float
    bucket_counts: dict[str, int]
    all_negative_rate: float
    empty_relevant_abstention_rate: float | None
    status_code: str
    cases: tuple[EvalCaseOutcome, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        """Serialize aggregated evaluation report."""
        return {
            "k": self.k,
            "total_cases": self.total_cases,
            "denominator_cases": self.denominator_cases,
            "recall_at_k": round(self.recall_at_k, 6),
            "mrr": round(self.mrr, 6),
            "ndcg_at_k": round(self.ndcg_at_k, 6),
            "bucket_counts": dict(self.bucket_counts),
            "all_negative_rate": round(self.all_negative_rate, 6),
            "empty_relevant_abstention_rate": (
                round(self.empty_relevant_abstention_rate, 6)
                if self.empty_relevant_abstention_rate is not None
                else None
            ),
            "status_code": self.status_code,
            "cases": [c.to_dict() for c in self.cases],
        }
