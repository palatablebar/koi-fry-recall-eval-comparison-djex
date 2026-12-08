"""Paired old-vs-new ranking offline evaluation with provisional/final reports and resumable checkpoints."""

from .contracts import (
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
from .service import PairedRecallEvalService
from .store import PairedEvalStore

__all__ = [
    "CheckpointInputMismatchError",
    "FinalizationBlockedError",
    "PairedCaseInput",
    "PairedEvalReport",
    "PairedEvalStore",
    "PairedExclusionReason",
    "PairedMetricSummary",
    "PairedQueryOutcome",
    "PairedRecallEvalService",
    "PairedReportNotFoundError",
    "PairedReportStatus",
    "PairPublishMode",
]
