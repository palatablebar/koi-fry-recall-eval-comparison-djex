"""Data contracts and validation errors for koi fry wholesale query intake."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class IntakeValidationError(ValueError):
    """Raised when wholesale fry retrieval input fails schema or physical bounds checks."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class KoiQueryInput:
    """Raw wholesale buyer request payload prior to normalization."""

    request_id: str
    query: str
    strain_hint: str = ""
    length_spec: str = "12-15cm"
    dest_temp_spec: str = "25C"
    oxygen_spec: str = "24h"
    transit_hours: float = 12.0
    dest_airport: str = "PVG_CARGO"
    dest_region: str = "CN_EAST"
    layovers: int = 0
    requested_boxes: int = 6
    top_k: int = 5
    preferred_bloodlines: tuple[str, ...] = ()

    @classmethod
    def from_mapping(cls, raw: dict[str, Any]) -> "KoiQueryInput":
        """Construct KoiQueryInput from an untrusted dictionary payload."""
        if not isinstance(raw, dict):
            raise IntakeValidationError("INVALID_PAYLOAD_TYPE", "Request payload must be a JSON object")
        req_id = str(raw.get("request_id") or "REQ-ADHOC-001").strip()
        query_text = str(raw.get("query") or "").strip()
        if not query_text:
            raise IntakeValidationError("EMPTY_QUERY", "Query text must not be empty")
        try:
            transit = float(raw.get("transit_hours", 12.0))
            layovers = int(raw.get("layovers", 0))
            boxes = int(raw.get("requested_boxes", 6))
            top_k = int(raw.get("top_k", 5))
        except (TypeError, ValueError) as exc:
            raise IntakeValidationError("INVALID_NUMERIC_FIELD", f"Invalid numeric parameter: {exc}") from exc

        bloodlines_raw = raw.get("preferred_bloodlines") or ()
        if not isinstance(bloodlines_raw, (list, tuple)):
            raise IntakeValidationError("INVALID_BLOODLINES", "preferred_bloodlines must be an array")
        return cls(
            request_id=req_id,
            query=query_text,
            strain_hint=str(raw.get("strain_hint") or ""),
            length_spec=str(raw.get("length_spec") or "12-15cm"),
            dest_temp_spec=str(raw.get("dest_temp_spec") or "25C"),
            oxygen_spec=str(raw.get("oxygen_spec") or "24h"),
            transit_hours=transit,
            dest_airport=str(raw.get("dest_airport") or "PVG_CARGO"),
            dest_region=str(raw.get("dest_region") or "CN_EAST"),
            layovers=layovers,
            requested_boxes=boxes,
            top_k=top_k,
            preferred_bloodlines=tuple(str(b) for b in bloodlines_raw),
        )


@dataclass(frozen=True)
class NormalizedFryQuery:
    """Canonicalized wholesale retrieval specification for downstream recall and gating."""

    request_id: str
    cleaned_query: str
    tokens: tuple[str, ...]
    canonical_strains: tuple[str, ...]
    preferred_bloodlines: tuple[str, ...]
    min_length_cm: float
    max_length_cm: float
    dest_temp_c: float
    oxygen_tolerance_hours: float
    transit_hours: float
    dest_airport: str
    dest_region: str
    layovers: int
    requested_boxes: int
    top_k: int
    domain_signal_ratio: float
    pattern_query_vector: tuple[float, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        """Serialize normalized query into JSON-friendly dictionary."""
        return {
            "request_id": self.request_id,
            "cleaned_query": self.cleaned_query,
            "tokens": list(self.tokens),
            "canonical_strains": list(self.canonical_strains),
            "preferred_bloodlines": list(self.preferred_bloodlines),
            "min_length_cm": round(self.min_length_cm, 3),
            "max_length_cm": round(self.max_length_cm, 3),
            "dest_temp_c": round(self.dest_temp_c, 3),
            "oxygen_tolerance_hours": round(self.oxygen_tolerance_hours, 3),
            "transit_hours": round(self.transit_hours, 3),
            "dest_airport": self.dest_airport,
            "dest_region": self.dest_region,
            "layovers": self.layovers,
            "requested_boxes": self.requested_boxes,
            "top_k": self.top_k,
            "domain_signal_ratio": round(self.domain_signal_ratio, 4),
            "pattern_query_vector": [round(v, 5) for v in self.pattern_query_vector],
        }
