"""Recall@k, MRR, and NDCG@k evaluator with safe handling of empty relevant sets and all-negative buckets."""

from __future__ import annotations

import math
from typing import Any, Iterable

from .contracts import (
    CaseBucketType,
    EvalCaseInput,
    EvalCaseOutcome,
    RecallEvalReport,
)


def _dedupe_preserve_order(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _dcg_at_k(gains: list[float]) -> float:
    score = 0.0
    for idx, gain in enumerate(gains):
        if gain > 0.0:
            score += ((2.0 ** gain) - 1.0) / math.log2(idx + 2.0)
    return score


class FryRecallEvalService:
    """Computes Recall@k, MRR, and NDCG@k while separating empty relevant sets from all-negative failures."""

    def evaluate_case(self, case: EvalCaseInput, k: int) -> EvalCaseOutcome:
        """Score one query case and classify it into an explicit evaluation bucket."""
        if k <= 0:
            raise ValueError(f"Evaluation cutoff k must be positive, got {k}")

        preds = _dedupe_preserve_order(case.predicted_ids)
        top_k_preds = preds[:k]
        relevant = case.relevant

        # Bucket 1: No relevant ground-truth lots exist (e.g. embargoed or zero-stock season)
        if not relevant:
            return EvalCaseOutcome(
                query_id=case.query_id,
                bucket=CaseBucketType.EMPTY_RELEVANT_SET,
                recall_at_k=None,
                mrr=None,
                ndcg_at_k=None,
                hit_count=0,
                relevant_count=0,
                predicted_count=len(preds),
                abstention_correct=(len(preds) == 0),
            )

        # Bucket 2: Relevant lots exist, but the recall pipeline returned empty predictions
        if not preds:
            return EvalCaseOutcome(
                query_id=case.query_id,
                bucket=CaseBucketType.EMPTY_PREDICTIONS,
                recall_at_k=0.0,
                mrr=0.0,
                ndcg_at_k=0.0,
                hit_count=0,
                relevant_count=len(relevant),
                predicted_count=0,
                abstention_correct=None,
            )

        # Compute hits inside top-k and full MRR across deduplicated predictions
        hits_k = [pid for pid in top_k_preds if pid in relevant]
        recall_k = len(hits_k) / len(relevant)

        mrr = 0.0
        for rank_idx, pid in enumerate(preds, start=1):
            if pid in relevant:
                mrr = 1.0 / rank_idx
                break

        dcg = _dcg_at_k([relevant.get(pid, 0.0) for pid in top_k_preds])
        ideal_gains = sorted(relevant.values(), reverse=True)[:k]
        idcg = _dcg_at_k(ideal_gains)
        ndcg_k = (dcg / idcg) if idcg > 0.0 else 0.0

        # Bucket 3 vs 4: All-negative bucket when predictions miss every relevant item
        has_any_hit = any(pid in relevant for pid in preds)
        bucket = CaseBucketType.EVALUATED_POSITIVE if has_any_hit else CaseBucketType.ALL_NEGATIVE_BUCKET

        return EvalCaseOutcome(
            query_id=case.query_id,
            bucket=bucket,
            recall_at_k=recall_k,
            mrr=mrr,
            ndcg_at_k=ndcg_k,
            hit_count=len(hits_k),
            relevant_count=len(relevant),
            predicted_count=len(preds),
            abstention_correct=None,
        )

    def evaluate(self, raw_cases: Iterable[EvalCaseInput | dict[str, Any]], k: int = 3) -> RecallEvalReport:
        """Aggregate metrics across all cases with zero-division immunity."""
        if k <= 0:
            raise ValueError(f"Evaluation cutoff k must be positive, got {k}")

        parsed_cases = [
            item if isinstance(item, EvalCaseInput) else EvalCaseInput.from_mapping(item)
            for item in raw_cases
        ]

        outcomes = [self.evaluate_case(case, k=k) for case in parsed_cases]
        bucket_counts = {bucket.value: 0 for bucket in CaseBucketType}
        for outcome in outcomes:
            bucket_counts[outcome.bucket.value] += 1

        scorable = [o for o in outcomes if o.bucket != CaseBucketType.EMPTY_RELEVANT_SET]
        empty_rel = [o for o in outcomes if o.bucket == CaseBucketType.EMPTY_RELEVANT_SET]

        if not parsed_cases:
            status_code = "NO_CASES_PROVIDED"
        elif not scorable:
            status_code = "ALL_EMPTY_RELEVANT_SETS"
        elif bucket_counts[CaseBucketType.ALL_NEGATIVE_BUCKET.value] == len(scorable):
            status_code = "ALL_NEGATIVE_COLLAPSE"
        else:
            status_code = "OK"

        denom = len(scorable)
        if denom > 0:
            avg_recall = sum(o.recall_at_k or 0.0 for o in scorable) / denom
            avg_mrr = sum(o.mrr or 0.0 for o in scorable) / denom
            avg_ndcg = sum(o.ndcg_at_k or 0.0 for o in scorable) / denom
            all_neg_rate = bucket_counts[CaseBucketType.ALL_NEGATIVE_BUCKET.value] / denom
        else:
            avg_recall = 0.0
            avg_mrr = 0.0
            avg_ndcg = 0.0
            all_neg_rate = 0.0

        if empty_rel:
            abstention_ok = sum(1 for o in empty_rel if o.abstention_correct)
            abstention_rate: float | None = abstention_ok / len(empty_rel)
        else:
            abstention_rate = None

        return RecallEvalReport(
            k=k,
            total_cases=len(outcomes),
            denominator_cases=denom,
            recall_at_k=avg_recall,
            mrr=avg_mrr,
            ndcg_at_k=avg_ndcg,
            bucket_counts=bucket_counts,
            all_negative_rate=all_neg_rate,
            empty_relevant_abstention_rate=abstention_rate,
            status_code=status_code,
            cases=tuple(outcomes),
        )
