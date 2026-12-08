"""Offline recall evaluation (Recall@k, MRR, NDCG@k) with empty-set and all-negative bucketing."""

from .contracts import (
    CaseBucketType,
    EvalCaseInput,
    EvalCaseOutcome,
    RecallEvalReport,
)
from .service import FryRecallEvalService

__all__ = [
    "CaseBucketType",
    "EvalCaseInput",
    "EvalCaseOutcome",
    "FryRecallEvalService",
    "RecallEvalReport",
]
