"""IPS exposure debiasing, extreme-logit stable LogSumExp/Softmax, and OOD free-energy gating."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Iterable, Sequence

from .contracts import (
    CalibratedLotCandidate,
    CalibrationInputCandidate,
    CalibrationResult,
    IpsCalibrationProfile,
)


def shifted_logsumexp(logits: Sequence[float], temperature: float = 1.0) -> float:
    """Compute log(sum(exp(x_i / T))) via max-shift to prevent ±500 overflow/underflow."""
    if not logits:
        raise ValueError("shifted_logsumexp requires at least one logit")
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"Temperature must be finite and positive, got {temperature}")
    scaled = [float(x) / temperature for x in logits]
    if any(not math.isfinite(x) for x in scaled):
        raise ValueError("All logits must be finite numbers")
    anchor = max(scaled)
    acc = sum(math.exp(x - anchor) for x in scaled)
    return anchor + math.log(acc)


def shifted_softmax(logits: Sequence[float], temperature: float = 1.0) -> list[float]:
    """Compute numerically stable temperature-scaled Softmax probabilities over arbitrary ±500 logits."""
    if not logits:
        return []
    lse = shifted_logsumexp(logits, temperature=temperature)
    probs = [math.exp((float(x) / temperature) - lse) for x in logits]
    total = sum(probs)
    if total <= 0.0 or not math.isfinite(total):
        uniform = 1.0 / len(logits)
        return [uniform for _ in logits]
    return [p / total for p in probs]


def compute_free_energy(logits: Sequence[float], temperature: float = 1.0) -> float:
    """Compute Helmholtz free energy E = -T * LogSumExp(logits / T)."""
    if not logits:
        return math.inf
    return -temperature * shifted_logsumexp(logits, temperature=temperature)


def compute_ece(probs: Sequence[float], labels: Sequence[int], num_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over probability predictions and binary labels."""
    if len(probs) != len(labels):
        raise ValueError("probs and labels must have equal length")
    if not probs:
        return 0.0
    bins: list[list[tuple[float, int]]] = [[] for _ in range(max(1, num_bins))]
    for p, y in zip(probs, labels):
        clamped = max(0.0, min(1.0, float(p)))
        idx = min(len(bins) - 1, int(clamped * len(bins)))
        bins[idx].append((clamped, int(y)))
    total = len(probs)
    ece = 0.0
    for bucket in bins:
        if not bucket:
            continue
        avg_conf = sum(p for p, _ in bucket) / len(bucket)
        avg_acc = sum(y for _, y in bucket) / len(bucket)
        ece += (len(bucket) / total) * abs(avg_acc - avg_conf)
    return ece


class KoiIpsCalibratorService:
    """Debiases position exposure with capped IPS, calibrates logits, and rejects OOD inputs."""

    module_name = "koi_ips_calibrator"

    def __init__(
        self,
        profile: IpsCalibrationProfile | dict[str, Any] | None = None,
        config_hash: str = "bootstrap",
        version: int = 1,
    ) -> None:
        self._profile = (
            profile if isinstance(profile, IpsCalibrationProfile) else IpsCalibrationProfile.from_mapping(profile)
        )
        self._config_hash = config_hash
        self._version = version
        self._calibration_cache: dict[str, CalibrationResult] = {}
        self.cache_hits = 0
        self.cache_invalidations = 0

    @property
    def profile(self) -> IpsCalibrationProfile:
        """Return active calibration parameters."""
        return self._profile

    @property
    def bound_config_hash(self) -> str:
        """Return currently bound configuration hash."""
        return self._config_hash

    def update_profile(
        self,
        profile: IpsCalibrationProfile | dict[str, Any] | None,
        config_hash: str,
        version: int,
        clear_cache: bool = True,
    ) -> None:
        """Install updated calibration profile and optionally flush cached outputs."""
        self._profile = (
            profile if isinstance(profile, IpsCalibrationProfile) else IpsCalibrationProfile.from_mapping(profile)
        )
        self._config_hash = config_hash
        self._version = version
        if clear_cache:
            self._calibration_cache.clear()

    def invalidate_config_cache(self, config_hash: str, version: int) -> int:
        """Invalidate cached calibration records when koi_ban_hub publishes/rolls back."""
        evicted = len(self._calibration_cache)
        self._calibration_cache.clear()
        self._config_hash = config_hash
        self._version = version
        self.cache_invalidations += 1
        return evicted

    def compute_ips_weight(self, exposure_pos: int) -> tuple[float, float]:
        """Compute (propensity, capped_ips_weight) for a historical display position."""
        pos = max(0, int(exposure_pos))
        raw_propensity = 1.0 / ((pos + 1.0) ** self._profile.propensity_eta)
        propensity = max(self._profile.min_propensity, min(1.0, raw_propensity))
        ips_weight = min(self._profile.ips_weight_cap, 1.0 / propensity)
        return propensity, ips_weight

    def fit_temperature(
        self,
        logits_samples: Sequence[Sequence[float]],
        positive_indices: Sequence[int],
        candidates_grid: Sequence[float] | None = None,
    ) -> float:
        """Select optimal scalar temperature minimizing negative log-likelihood on validation samples."""
        if not logits_samples or len(logits_samples) != len(positive_indices):
            return self._profile.temperature
        grid = candidates_grid or [0.5, 0.75, 0.9, 1.0, 1.15, 1.35, 1.6, 2.0, 2.5]
        best_temp = self._profile.temperature
        best_nll = math.inf
        for temp in grid:
            if temp <= 0.0:
                continue
            nll = 0.0
            for sample_logits, target_idx in zip(logits_samples, positive_indices):
                probs = shifted_softmax(sample_logits, temperature=temp)
                p_target = max(1e-15, probs[target_idx])
                nll -= math.log(p_target)
            if nll < best_nll:
                best_nll = nll
                best_temp = temp
        return best_temp

    def _cache_key(self, candidates: Sequence[CalibrationInputCandidate], domain_signal_ratio: float) -> str:
        items = [
            (c.lot_id, c.historical_exposure_pos, round(c.raw_logit, 6), round(c.quality_signal, 5))
            for c in candidates
        ]
        body = json.dumps(
            {
                "config_hash": self._config_hash,
                "version": self._version,
                "domain_signal_ratio": round(domain_signal_ratio, 4),
                "items": items,
            },
            sort_keys=True,
        )
        return hashlib.sha256(body.encode("utf-8")).hexdigest()

    def calibrate(
        self,
        candidates: Iterable[CalibrationInputCandidate],
        domain_signal_ratio: float = 1.0,
    ) -> CalibrationResult:
        """Apply IPS debiasing, shifted temperature softmax, and free-energy OOD gating."""
        cand_list = list(candidates)
        key = self._cache_key(cand_list, domain_signal_ratio)
        cached = self._calibration_cache.get(key)
        if cached is not None and cached.config_hash == self._config_hash:
            self.cache_hits += 1
            return CalibrationResult(
                config_hash=cached.config_hash,
                version=cached.version,
                ood_rejected=cached.ood_rejected,
                ood_reasons=cached.ood_reasons,
                free_energy=cached.free_energy,
                domain_signal_ratio=cached.domain_signal_ratio,
                max_probability=cached.max_probability,
                candidates=cached.candidates,
                cache_hit=True,
            )

        if not cand_list:
            empty_res = CalibrationResult(
                config_hash=self._config_hash,
                version=self._version,
                ood_rejected=True,
                ood_reasons=("EMPTY_CANDIDATE_POOL",),
                free_energy=math.inf,
                domain_signal_ratio=round(domain_signal_ratio, 4),
                max_probability=0.0,
                candidates=(),
                cache_hit=False,
            )
            self._calibration_cache[key] = empty_res
            return empty_res

        debiased_logits: list[float] = []
        ips_pairs: list[tuple[float, float]] = []
        for cand in cand_list:
            prop, ips_w = self.compute_ips_weight(cand.historical_exposure_pos)
            ips_pairs.append((prop, ips_w))
            # Quality-gated IPS debiasing prevents low-quality tail items from over-boosting
            lift = self._profile.ips_alpha * math.log(ips_w) * max(0.0, min(1.2, cand.quality_signal))
            debiased_logits.append(cand.raw_logit + lift)

        probs = shifted_softmax(debiased_logits, temperature=self._profile.temperature)
        free_energy = compute_free_energy(debiased_logits, temperature=self._profile.temperature)
        max_prob = max(probs) if probs else 0.0

        ood_reasons: list[str] = []
        if domain_signal_ratio < self._profile.min_domain_signal:
            ood_reasons.append("LOW_AQUACULTURE_DOMAIN_SIGNAL")
        if free_energy > self._profile.max_free_energy:
            ood_reasons.append("HIGH_HELMHOLTZ_FREE_ENERGY")
        if max_prob < self._profile.min_top_confidence and len(cand_list) <= 6:
            ood_reasons.append("INSUFFICIENT_CALIBRATED_CONFIDENCE")

        # Require either weak domain signal OR high free energy to reject, avoiding false positives on broad valid queries
        ood_rejected = ("LOW_AQUACULTURE_DOMAIN_SIGNAL" in ood_reasons) or (
            "HIGH_HELMHOLTZ_FREE_ENERGY" in ood_reasons
        )

        calibrated: list[CalibratedLotCandidate] = []
        for cand, (prop, ips_w), deb_logit, prob in zip(cand_list, ips_pairs, debiased_logits, probs):
            calibrated.append(
                CalibratedLotCandidate(
                    lot_id=cand.lot_id,
                    strain=cand.strain,
                    bloodline=cand.bloodline,
                    grade=cand.grade,
                    available_boxes=cand.available_boxes,
                    historical_exposure_pos=cand.historical_exposure_pos,
                    propensity=prop,
                    ips_weight=ips_w,
                    raw_logit=cand.raw_logit,
                    debiased_logit=deb_logit,
                    calibrated_prob=prob,
                )
            )
        calibrated.sort(key=lambda item: (-round(item.calibrated_prob, 12), -round(item.debiased_logit, 12), item.lot_id))

        result = CalibrationResult(
            config_hash=self._config_hash,
            version=self._version,
            ood_rejected=ood_rejected,
            ood_reasons=tuple(ood_reasons),
            free_energy=round(free_energy, 6),
            domain_signal_ratio=round(domain_signal_ratio, 4),
            max_probability=round(max_prob, 6),
            candidates=tuple(calibrated),
            cache_hit=False,
        )
        self._calibration_cache[key] = result
        return result
