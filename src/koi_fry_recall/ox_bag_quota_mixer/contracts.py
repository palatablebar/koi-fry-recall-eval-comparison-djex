"""Data contracts for oxygen-bag box quota allocation and conservation accounting."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class QuotaSlotDemand:
    """Eligible strain/lot slot entering oxygen shipping box quota allocation."""

    slot_id: str
    strain: str
    grade: str
    weight: float
    max_boxes: int
    min_length_cm: float = 12.0
    max_length_cm: float = 15.0
    ice_pack_required: bool = False

    @classmethod
    def from_mapping(cls, raw: dict[str, Any]) -> "QuotaSlotDemand":
        """Build QuotaSlotDemand from dictionary input."""
        weight = float(raw.get("weight", 0.0))
        max_boxes = int(raw.get("max_boxes", 0))
        if weight < 0.0:
            raise ValueError(f"Slot weight must be non-negative, got {weight}")
        if max_boxes < 0:
            raise ValueError(f"Slot max_boxes must be non-negative, got {max_boxes}")
        return cls(
            slot_id=str(raw["slot_id"]),
            strain=str(raw.get("strain", "KOHAKU")).upper(),
            grade=str(raw.get("grade", "TATEGOI")).upper(),
            weight=weight,
            max_boxes=max_boxes,
            min_length_cm=float(raw.get("min_length_cm", 12.0)),
            max_length_cm=float(raw.get("max_length_cm", 15.0)),
            ice_pack_required=bool(raw.get("ice_pack_required", False)),
        )


@dataclass(frozen=True)
class QuotaAllocationItem:
    """Allocated oxygen-bag shipping boxes and packing density for one slot."""

    slot_id: str
    strain: str
    grade: str
    normalized_share: float
    exact_quota: float
    allocated_boxes: int
    remainder: float
    fry_per_box: int
    estimated_fry_total: int
    ice_packs_per_box: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize allocation item into JSON-friendly mapping."""
        return {
            "slot_id": self.slot_id,
            "strain": self.strain,
            "grade": self.grade,
            "normalized_share": round(self.normalized_share, 6),
            "exact_quota": round(self.exact_quota, 6),
            "allocated_boxes": self.allocated_boxes,
            "remainder": round(self.remainder, 6),
            "fry_per_box": self.fry_per_box,
            "estimated_fry_total": self.estimated_fry_total,
            "ice_packs_per_box": self.ice_packs_per_box,
        }


@dataclass(frozen=True)
class QuotaAllocationResult:
    """Conserved box quota allocation manifest across strain/lot slots."""

    requested_boxes: int
    target_allocatable_boxes: int
    allocated_total: int
    unfilled_boxes: int
    conserved: bool
    items: tuple[QuotaAllocationItem, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        """Serialize complete quota manifest."""
        return {
            "requested_boxes": self.requested_boxes,
            "target_allocatable_boxes": self.target_allocatable_boxes,
            "allocated_total": self.allocated_total,
            "unfilled_boxes": self.unfilled_boxes,
            "conserved": self.conserved,
            "items": [item.to_dict() for item in self.items],
        }
