"""Data contracts for three-channel koi pond recall and heterogeneous score fusion."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class PondLotRecord:
    """Breeder pond fry inventory lot indexed across inverted, vector, and fulfillment channels."""

    lot_id: str
    strain: str
    bloodline: str
    grade: str
    pond_id: str
    pond_region: str
    min_length_cm: float
    max_length_cm: float
    available_boxes: int
    pond_temp_c: float
    max_oxygen_hours: float
    disease_flags: tuple[str, ...]
    historical_exposure_pos: int
    live_arrival_rate: float
    monthly_box_volume: int
    breeder_reliability: float
    pattern_vector: tuple[float, ...]
    tags: tuple[str, ...] = ()

    @classmethod
    def from_mapping(cls, raw: dict[str, Any]) -> "PondLotRecord":
        """Build PondLotRecord from a configuration dictionary."""
        return cls(
            lot_id=str(raw["lot_id"]),
            strain=str(raw["strain"]).upper(),
            bloodline=str(raw["bloodline"]).upper(),
            grade=str(raw["grade"]).upper(),
            pond_id=str(raw["pond_id"]),
            pond_region=str(raw["pond_region"]).upper(),
            min_length_cm=float(raw["min_length_cm"]),
            max_length_cm=float(raw["max_length_cm"]),
            available_boxes=int(raw["available_boxes"]),
            pond_temp_c=float(raw["pond_temp_c"]),
            max_oxygen_hours=float(raw["max_oxygen_hours"]),
            disease_flags=tuple(str(f).upper() for f in raw.get("disease_flags", ())),
            historical_exposure_pos=int(raw.get("historical_exposure_pos", 0)),
            live_arrival_rate=float(raw.get("live_arrival_rate", 0.95)),
            monthly_box_volume=int(raw.get("monthly_box_volume", 100)),
            breeder_reliability=float(raw.get("breeder_reliability", 0.9)),
            pattern_vector=tuple(float(v) for v in raw.get("pattern_vector", ())),
            tags=tuple(str(t).lower() for t in raw.get("tags", ())),
        )


@dataclass(frozen=True)
class RecallQuerySpec:
    """Query specification consumed by the three parallel recall channels."""

    request_id: str
    tokens: tuple[str, ...]
    canonical_strains: tuple[str, ...]
    preferred_bloodlines: tuple[str, ...]
    min_length_cm: float
    max_length_cm: float
    pattern_query_vector: tuple[float, ...]
    top_k: int = 10
    fusion_mode: str = "hybrid"


@dataclass(frozen=True)
class ChannelCandidateScore:
    """Per-channel raw score, rank, and Z-score for one pond lot."""

    channel: str
    lot_id: str
    raw_score: float
    rank: int
    z_score: float


@dataclass(frozen=True)
class FusedPondCandidate:
    """Merged multi-channel candidate carrying raw channel diagnostics and fused logit."""

    lot: PondLotRecord
    fused_score: float
    fused_logit: float
    rrf_score: float
    z_composite: float
    channel_details: dict[str, dict[str, float | int]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert candidate summary into JSON-compatible representation."""
        return {
            "lot_id": self.lot.lot_id,
            "strain": self.lot.strain,
            "bloodline": self.lot.bloodline,
            "grade": self.lot.grade,
            "pond_id": self.lot.pond_id,
            "pond_region": self.lot.pond_region,
            "available_boxes": self.lot.available_boxes,
            "historical_exposure_pos": self.lot.historical_exposure_pos,
            "fused_score": round(self.fused_score, 6),
            "fused_logit": round(self.fused_logit, 6),
            "rrf_score": round(self.rrf_score, 6),
            "z_composite": round(self.z_composite, 6),
            "channels": self.channel_details,
        }


@dataclass(frozen=True)
class MultiRecallResult:
    """Output bundle from parallel 3-channel recall and fusion."""

    request_id: str
    fusion_mode: str
    candidates: tuple[FusedPondCandidate, ...]
    channel_counts: dict[str, int]
