"""Parallel three-channel retrieval (inverted bloodline, cosine pattern, pond fulfillment) and Z-score/RRF fusion."""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from typing import Iterable

from .contracts import (
    ChannelCandidateScore,
    FusedPondCandidate,
    MultiRecallResult,
    PondLotRecord,
    RecallQuerySpec,
)


DEFAULT_CHANNEL_WEIGHTS: dict[str, float] = {
    "bloodline_inverted": 0.42,
    "pattern_vector": 0.34,
    "pond_fulfillment": 0.24,
}


def _length_overlap_ratio(q_min: float, q_max: float, lot_min: float, lot_max: float) -> float:
    inter = max(0.0, min(q_max, lot_max) - max(q_min, lot_min))
    union = max(q_max, lot_max) - min(q_min, lot_min)
    if union <= 1e-9:
        return 1.0 if abs(q_min - lot_min) <= 1.0 else 0.0
    return inter / union


def _cosine_similarity(vec_a: tuple[float, ...], vec_b: tuple[float, ...]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a <= 1e-12 or norm_b <= 1e-12:
        return 0.0
    return max(-1.0, min(1.0, dot / (norm_a * norm_b)))


def _compute_channel_z_scores(raw_scores: dict[str, float]) -> dict[str, float]:
    """Scale-invariant Welford Z-score normalization per channel.

    Multiplying all positive scores in a channel by any constant c > 0 yields
    identical standardized values because (c*x - c*mu) / (c*sigma) == (x - mu) / sigma.
    """
    if not raw_scores:
        return {}
    n = 0
    mean = 0.0
    m2 = 0.0
    for val in raw_scores.values():
        n += 1
        delta = val - mean
        mean += delta / n
        delta2 = val - mean
        m2 += delta * delta2
    if n < 2:
        return {lot_id: 0.0 for lot_id in raw_scores}
    variance = m2 / n
    std = math.sqrt(max(0.0, variance))
    if std <= 1e-12:
        return {lot_id: 0.0 for lot_id in raw_scores}
    return {
        lot_id: max(-6.0, min(6.0, (score - mean) / std))
        for lot_id, score in raw_scores.items()
    }


class PondMultiRecallService:
    """Executes three heterogeneous pond recall channels and fuses them via Z-Score and RRF."""

    def __init__(
        self,
        lots: Iterable[PondLotRecord] | None = None,
        channel_weights: dict[str, float] | None = None,
        rrf_k: int = 12,
    ) -> None:
        self._lots: list[PondLotRecord] = list(lots or ())
        self._weights = dict(channel_weights or DEFAULT_CHANNEL_WEIGHTS)
        self._rrf_k = max(1, int(rrf_k))

    def load_lots(self, lots: Iterable[PondLotRecord]) -> None:
        """Replace indexed pond lots."""
        self._lots = list(lots)

    def _score_bloodline_inverted(self, query: RecallQuerySpec) -> dict[str, float]:
        """Channel A: strain, bloodline, tag overlap, and length specification inverted score."""
        scores: dict[str, float] = {}
        q_tokens = set(query.tokens)
        q_strains = set(query.canonical_strains)
        q_blood = set(query.preferred_bloodlines)

        for lot in self._lots:
            raw = 0.0
            if not q_strains or lot.strain in q_strains:
                raw += 12.0 if lot.strain in q_strains else 2.5
            if lot.bloodline in q_blood:
                raw += 8.5
            tag_hits = sum(1 for tag in lot.tags if tag in q_tokens or any(tag in tok for tok in q_tokens))
            raw += 3.2 * tag_hits
            overlap = _length_overlap_ratio(
                query.min_length_cm, query.max_length_cm, lot.min_length_cm, lot.max_length_cm
            )
            raw += 6.0 * overlap
            if raw > 0.0:
                scores[lot.lot_id] = raw
        return scores

    def _score_pattern_vector(self, query: RecallQuerySpec) -> dict[str, float]:
        """Channel B: dense 8D conformation and coloration cosine similarity in [-1, 1]."""
        scores: dict[str, float] = {}
        for lot in self._lots:
            cos = _cosine_similarity(query.pattern_query_vector, lot.pattern_vector)
            scores[lot.lot_id] = cos
        return scores

    def _score_pond_fulfillment(self, query: RecallQuerySpec) -> dict[str, float]:
        """Channel C: historical live-arrival velocity and oxygen readiness (0..1000 scale)."""
        scores: dict[str, float] = {}
        for lot in self._lots:
            strain_bonus = 1.25 if (not query.canonical_strains or lot.strain in query.canonical_strains) else 0.65
            raw = (
                (lot.live_arrival_rate * 480.0)
                + (lot.breeder_reliability * 310.0)
                + (math.log1p(max(0, lot.monthly_box_volume)) * 35.0)
            ) * strain_bonus
            scores[lot.lot_id] = raw
        return scores

    def fuse_channels(
        self,
        channel_raw_scores: dict[str, dict[str, float]],
        lots_by_id: dict[str, PondLotRecord] | None = None,
        mode: str = "hybrid",
        weights: dict[str, float] | None = None,
        top_k: int = 10,
    ) -> list[FusedPondCandidate]:
        """Fuse heterogeneous channel score maps into a scale-invariant ranked candidate list."""
        active_weights = weights or self._weights
        weight_sum = sum(active_weights.get(ch, 0.0) for ch in channel_raw_scores) or 1.0
        lot_lookup = lots_by_id or {lot.lot_id: lot for lot in self._lots}

        channel_entries: dict[str, dict[str, ChannelCandidateScore]] = {}
        all_lot_ids: set[str] = set()

        for channel_name, raw_map in channel_raw_scores.items():
            all_lot_ids.update(raw_map.keys())
            z_map = _compute_channel_z_scores(raw_map)
            ordered = sorted(raw_map.items(), key=lambda kv: (-kv[1], kv[0]))
            per_lot: dict[str, ChannelCandidateScore] = {}
            for rank_idx, (lot_id, raw_val) in enumerate(ordered, start=1):
                per_lot[lot_id] = ChannelCandidateScore(
                    channel=channel_name,
                    lot_id=lot_id,
                    raw_score=float(raw_val),
                    rank=rank_idx,
                    z_score=z_map.get(lot_id, 0.0),
                )
            channel_entries[channel_name] = per_lot

        fused_list: list[FusedPondCandidate] = []
        norm_mode = mode.lower()
        for lot_id in sorted(all_lot_ids):
            lot = lot_lookup.get(lot_id)
            if lot is None:
                continue
            rrf_acc = 0.0
            z_acc = 0.0
            details: dict[str, dict[str, float | int]] = {}
            for ch_name, per_lot in channel_entries.items():
                w = active_weights.get(ch_name, 0.0) / weight_sum
                entry = per_lot.get(lot_id)
                if entry is not None:
                    rrf_part = w / (self._rrf_k + entry.rank)
                    z_part = w * entry.z_score
                    rrf_acc += rrf_part
                    z_acc += z_part
                    details[ch_name] = {
                        "raw": round(entry.raw_score, 6),
                        "rank": entry.rank,
                        "z": round(entry.z_score, 6),
                    }
                else:
                    # Unmatched in this channel receives conservative tail rank & floor Z
                    fallback_rank = len(per_lot) + 5
                    rrf_acc += w / (self._rrf_k + fallback_rank)
                    z_acc += w * (-1.5)
                    details[ch_name] = {"raw": 0.0, "rank": fallback_rank, "z": -1.5}

            rrf_scaled = rrf_acc * (self._rrf_k + 1)
            z_prob = 1.0 / (1.0 + math.exp(-max(-12.0, min(12.0, z_acc))))
            if norm_mode == "rrf":
                fused = rrf_scaled
            elif norm_mode == "zscore":
                fused = z_acc
            else:
                fused = 0.58 * rrf_scaled + 0.42 * z_prob

            fused_logit = 2.6 * z_acc + 3.2 * (rrf_scaled - 0.5)
            fused_list.append(
                FusedPondCandidate(
                    lot=lot,
                    fused_score=fused,
                    fused_logit=fused_logit,
                    rrf_score=rrf_scaled,
                    z_composite=z_acc,
                    channel_details=details,
                )
            )

        fused_list.sort(key=lambda item: (-round(item.fused_score, 12), -round(item.rrf_score, 12), item.lot.lot_id))
        return fused_list[: max(1, top_k)]

    def recall(self, query: RecallQuerySpec, pool_limit: int | None = None) -> MultiRecallResult:
        """Execute all three recall channels concurrently and fuse results."""
        if not self._lots:
            return MultiRecallResult(
                request_id=query.request_id,
                fusion_mode=query.fusion_mode,
                candidates=(),
                channel_counts={"bloodline_inverted": 0, "pattern_vector": 0, "pond_fulfillment": 0},
            )

        with ThreadPoolExecutor(max_workers=3, thread_name_prefix="koi_recall") as pool:
            fut_inv = pool.submit(self._score_bloodline_inverted, query)
            fut_vec = pool.submit(self._score_pattern_vector, query)
            fut_ful = pool.submit(self._score_pond_fulfillment, query)
            raw_inv = fut_inv.result()
            raw_vec = fut_vec.result()
            raw_ful = fut_ful.result()

        channel_scores = {
            "bloodline_inverted": raw_inv,
            "pattern_vector": raw_vec,
            "pond_fulfillment": raw_ful,
        }
        limit = pool_limit if pool_limit is not None else max(query.top_k * 2, len(self._lots))
        fused = self.fuse_channels(
            channel_scores,
            mode=query.fusion_mode,
            top_k=limit,
        )
        return MultiRecallResult(
            request_id=query.request_id,
            fusion_mode=query.fusion_mode,
            candidates=tuple(fused),
            channel_counts={k: len(v) for k, v in channel_scores.items()},
        )
