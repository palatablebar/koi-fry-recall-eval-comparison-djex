"""Data contracts and tier priority hierarchy for gill-disease quarantine and oxygen gating."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


TIER_PRIORITY_MAP: dict[str, int] = {
    "QUARANTINE_BAN": 400,
    "HEATWAVE_OXYGEN_STOP": 300,
    "AIRPORT_CURFEW": 200,
    "GRADE_PREF": 100,
}

ACTION_SEVERITY_MAP: dict[str, int] = {
    "BLOCK": 30,
    "ICE_PACK_MANDATE": 20,
    "ALLOW": 10,
    "BOOST": 5,
}


@dataclass(frozen=True)
class QuarantineRule:
    """Typed arbitration rule operating under explicit tier priority."""

    rule_id: str
    tier: str
    sub_priority: int
    action: str
    reason_code: str
    pond_regions: tuple[str, ...] = ()
    dest_regions: tuple[str, ...] = ()
    disease_flags: tuple[str, ...] = ()
    max_dest_temp_c: float | None = None
    max_pond_temp_c: float | None = None
    min_oxygen_margin_hours: float | None = None
    restricted_airports: tuple[str, ...] = ()
    max_layovers: int | None = None
    preferred_grades: tuple[str, ...] = ()
    preferred_bloodlines: tuple[str, ...] = ()
    score_delta: float = 0.0
    description: str = ""

    @property
    def tier_rank(self) -> int:
        """Return numeric priority tier; unknown tiers fall below GRADE_PREF."""
        return TIER_PRIORITY_MAP.get(self.tier, 0)

    @property
    def action_severity(self) -> int:
        """Return deterministic severity rank for tie-breaking inside the same tier."""
        return ACTION_SEVERITY_MAP.get(self.action, 0)

    @classmethod
    def from_mapping(cls, raw: dict[str, Any]) -> "QuarantineRule":
        """Build a normalized QuarantineRule from dictionary config."""
        tier = str(raw.get("tier", "GRADE_PREF")).upper()
        if tier not in TIER_PRIORITY_MAP:
            raise ValueError(f"Unsupported quarantine gate tier: {tier}")
        return cls(
            rule_id=str(raw["rule_id"]),
            tier=tier,
            sub_priority=int(raw.get("sub_priority", 0)),
            action=str(raw.get("action", "BLOCK")).upper(),
            reason_code=str(raw.get("reason_code", raw["rule_id"])).upper(),
            pond_regions=tuple(str(x).upper() for x in raw.get("pond_regions", ())),
            dest_regions=tuple(str(x).upper() for x in raw.get("dest_regions", ())),
            disease_flags=tuple(str(x).upper() for x in raw.get("disease_flags", ())),
            max_dest_temp_c=float(raw["max_dest_temp_c"]) if raw.get("max_dest_temp_c") is not None else None,
            max_pond_temp_c=float(raw["max_pond_temp_c"]) if raw.get("max_pond_temp_c") is not None else None,
            min_oxygen_margin_hours=(
                float(raw["min_oxygen_margin_hours"]) if raw.get("min_oxygen_margin_hours") is not None else None
            ),
            restricted_airports=tuple(str(x).upper() for x in raw.get("restricted_airports", ())),
            max_layovers=int(raw["max_layovers"]) if raw.get("max_layovers") is not None else None,
            preferred_grades=tuple(str(x).upper() for x in raw.get("preferred_grades", ())),
            preferred_bloodlines=tuple(str(x).upper() for x in raw.get("preferred_bloodlines", ())),
            score_delta=float(raw.get("score_delta", 0.0)),
            description=str(raw.get("description", "")),
        )


@dataclass(frozen=True)
class GateCandidateContext:
    """Lot + shipment environmental attributes evaluated by the quarantine gate."""

    lot_id: str
    strain: str
    bloodline: str
    grade: str
    pond_region: str
    pond_temp_c: float
    max_oxygen_hours: float
    disease_flags: tuple[str, ...]
    dest_temp_c: float
    oxygen_tolerance_hours: float
    transit_hours: float
    dest_airport: str
    dest_region: str
    layovers: int
    base_logit: float = 0.0


@dataclass(frozen=True)
class GateDecisionRecord:
    """Per-candidate arbitration verdict and conflict override trace."""

    lot_id: str
    allowed: bool
    action: str
    winning_rule_id: str | None
    winning_tier: str | None
    reason_codes: tuple[str, ...]
    overridden_rule_ids: tuple[str, ...]
    matched_rule_ids: tuple[str, ...]
    adjusted_logit: float
    ice_pack_required: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize gate verdict for API/CLI output."""
        return {
            "lot_id": self.lot_id,
            "allowed": self.allowed,
            "action": self.action,
            "winning_rule_id": self.winning_rule_id,
            "winning_tier": self.winning_tier,
            "reason_codes": list(self.reason_codes),
            "overridden_rule_ids": list(self.overridden_rule_ids),
            "matched_rule_ids": list(self.matched_rule_ids),
            "adjusted_logit": round(self.adjusted_logit, 6),
            "ice_pack_required": self.ice_pack_required,
        }


@dataclass(frozen=True)
class GateEvaluationResult:
    """Batch arbitration result across candidate pond lots."""

    config_hash: str
    version: int
    decisions: tuple[GateDecisionRecord, ...]
    allowed_lot_ids: tuple[str, ...]
    blocked_lot_ids: tuple[str, ...]
    conflict_count: int
    cache_hit: bool = False
    matched_summary: dict[str, int] = field(default_factory=dict)
