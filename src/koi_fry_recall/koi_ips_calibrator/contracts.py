"""Data contracts for IPS position debiasing, logit calibration, and OOD gating."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class IpsCalibrationProfile:
    """Configuration governing IPS propensity curve, temperature scaling, and OOD thresholds."""

    temperature: float = 1.15
    propensity_eta: float = 0.72
    min_propensity: float = 0.12
    ips_weight_cap: float = 6.5
    ips_alpha: float = 0.45
    max_free_energy: float = -0.35
    min_domain_signal: float = 0.28
    min_top_confidence: float = 0.16

    @classmethod
    def from_mapping(cls, raw: dict[str, Any] | None) -> "IpsCalibrationProfile":
        """Construct a validated IpsCalibrationProfile from dictionary configuration."""
        cfg = raw or {}
        temp = float(cfg.get("temperature", 1.15))
        if temp <= 0.0:
            raise ValueError(f"Calibration temperature must be positive, got {temp}")
        return cls(
            temperature=temp,
            propensity_eta=float(cfg.get("propensity_eta", 0.72)),
            min_propensity=max(1e-4, float(cfg.get("min_propensity", 0.12))),
            ips_weight_cap=max(1.0, float(cfg.get("ips_weight_cap", 6.5))),
            ips_alpha=float(cfg.get("ips_alpha", 0.45)),
            max_free_energy=float(cfg.get("max_free_energy", -0.35)),
            min_domain_signal=float(cfg.get("min_domain_signal", 0.28)),
            min_top_confidence=float(cfg.get("min_top_confidence", 0.16)),
        )


@dataclass(frozen=True)
class CalibrationInputCandidate:
    """Post-gate candidate entering IPS debiasing and softmax probability calibration."""

    lot_id: str
    strain: str
    bloodline: str
    grade: str
    available_boxes: int
    historical_exposure_pos: int
    raw_logit: float
    quality_signal: float = 0.95


@dataclass(frozen=True)
class CalibratedLotCandidate:
    """Calibrated candidate with propensity weight, debiased logit, and softmax probability."""

    lot_id: str
    strain: str
    bloodline: str
    grade: str
    available_boxes: int
    historical_exposure_pos: int
    propensity: float
    ips_weight: float
    raw_logit: float
    debiased_logit: float
    calibrated_prob: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize calibrated candidate for downstream quota mixing and API responses."""
        return {
            "lot_id": self.lot_id,
            "strain": self.strain,
            "bloodline": self.bloodline,
            "grade": self.grade,
            "available_boxes": self.available_boxes,
            "historical_exposure_pos": self.historical_exposure_pos,
            "propensity": round(self.propensity, 6),
            "ips_weight": round(self.ips_weight, 6),
            "raw_logit": round(self.raw_logit, 6),
            "debiased_logit": round(self.debiased_logit, 6),
            "calibrated_prob": round(self.calibrated_prob, 6),
        }


@dataclass(frozen=True)
class CalibrationResult:
    """Full output of IPS debiasing, shifted softmax calibration, and OOD free-energy gate."""

    config_hash: str
    version: int
    ood_rejected: bool
    ood_reasons: tuple[str, ...]
    free_energy: float
    domain_signal_ratio: float
    max_probability: float
    candidates: tuple[CalibratedLotCandidate, ...] = field(default_factory=tuple)
    cache_hit: bool = False
