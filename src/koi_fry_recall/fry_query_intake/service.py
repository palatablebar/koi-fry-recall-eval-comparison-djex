"""Normalization service for ornamental koi fry strains, sizes, temperatures, and oxygen endurance."""

from __future__ import annotations

import math
import re
import unicodedata
from typing import Any

from .contracts import IntakeValidationError, KoiQueryInput, NormalizedFryQuery


ZERO_WIDTH_RE = re.compile(r"[\ufeff\u200b\u200c\u200d\u2060]")
SPACE_RE = re.compile(r"\s+")
TOKEN_RE = re.compile(r"[a-z0-9_]+|[\u4e00-\u9fa5]+")
RANGE_LEN_RE = re.compile(
    r"^\s*(\d+(?:\.\d+)?)\s*(?:-|~|到|至)\s*(\d+(?:\.\d+)?)\s*(mm|cm|m)?\s*$",
    re.IGNORECASE,
)
SINGLE_LEN_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(mm|cm|m)?\s*$", re.IGNORECASE)
TEMP_RE = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*(?:°\s*)?([cf℃℉])?\s*$", re.IGNORECASE)
OXYGEN_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(h|hr|hrs|hour|hours|小时|m|min|mins|分钟)?\s*$", re.IGNORECASE)

STRAIN_ALIASES: dict[str, str] = {
    "红白": "KOHAKU",
    "红白锦鲤": "KOHAKU",
    "二段红白": "KOHAKU",
    "三段红白": "KOHAKU",
    "kohaku": "KOHAKU",
    "大正": "TAISHO_SANKE",
    "大正三色": "TAISHO_SANKE",
    "sanke": "TAISHO_SANKE",
    "taisho": "TAISHO_SANKE",
    "taisho_sanke": "TAISHO_SANKE",
    "昭和": "SHOWA_SANSHOKU",
    "昭和三色": "SHOWA_SANSHOKU",
    "showa": "SHOWA_SANSHOKU",
    "showa_sanshoku": "SHOWA_SANSHOKU",
    "白写": "SHIRO_UTSURI",
    "白写り": "SHIRO_UTSURI",
    "shiro": "SHIRO_UTSURI",
    "utsuri": "SHIRO_UTSURI",
    "shiro_utsuri": "SHIRO_UTSURI",
    "黄金": "YAMABUKI_OGON",
    "山吹黄金": "YAMABUKI_OGON",
    "ogon": "YAMABUKI_OGON",
    "yamabuki": "YAMABUKI_OGON",
    "秋翠": "SHUSUI",
    "shusui": "SHUSUI",
    "丹顶": "TANCHO",
    "tancho": "TANCHO",
}

BLOODLINE_ALIASES: dict[str, str] = {
    "大日": "DAINICHI",
    "dainichi": "DAINICHI",
    "阪井": "SAKAI",
    "sakai": "SAKAI",
    "桃太郎": "MOMOTARO",
    "momotaro": "MOMOTARO",
    "伊佐": "ISA",
    "isa": "ISA",
    "面迫": "OMOSAKO",
    "omosako": "OMOSAKO",
    "丸堂": "MARUDO",
    "marudo": "MARUDO",
    "篠田": "SHINODA",
    "shinoda": "SHINODA",
}

AQUACULTURE_VOCAB: set[str] = {
    "锦鲤", "鱼苗", "苗", "纯氧", "打包", "充氧", "空运", "配箱", "混合配箱",
    "高背", "体态", "红绯", "墨质", "白地", "肩墨", "元黑", "丸点", "金属鳞",
    "赛级", "通货苗", "耐温", "急件", "鱼池", "冷链", "koi", "fry", "tategoi",
    "show", "grade", "oxygen", "box", "pond", "cm", "mm",
} | set(STRAIN_ALIASES.keys()) | set(BLOODLINE_ALIASES.keys())

STRAIN_VECTOR_PROFILES: dict[str, tuple[float, ...]] = {
    "KOHAKU": (0.94, 0.90, 0.08, 0.96, 0.87, 0.82, 0.77, 0.91),
    "TAISHO_SANKE": (0.86, 0.84, 0.80, 0.92, 0.87, 0.82, 0.77, 0.87),
    "SHOWA_SANSHOKU": (0.85, 0.83, 0.93, 0.87, 0.89, 0.86, 0.82, 0.90),
    "SHIRO_UTSURI": (0.15, 0.12, 0.96, 0.97, 0.85, 0.82, 0.77, 0.88),
    "YAMABUKI_OGON": (0.40, 0.90, 0.02, 0.30, 0.88, 0.84, 0.81, 0.83),
    "SHUSUI": (0.76, 0.68, 0.25, 0.74, 0.83, 0.80, 0.75, 0.82),
    "TANCHO": (0.94, 0.45, 0.05, 0.98, 0.82, 0.79, 0.74, 0.86),
}


def strip_and_nfkc(text: str) -> str:
    """Normalize fullwidth characters, remove invisible control markers, and collapse spaces."""
    cleaned = ZERO_WIDTH_RE.sub("", text)
    cleaned = unicodedata.normalize("NFKC", cleaned)
    return SPACE_RE.sub(" ", cleaned).strip()


def _unit_to_cm(value: float, unit: str | None) -> float:
    u = (unit or "cm").lower()
    if u == "mm":
        return value / 10.0
    if u == "m":
        return value * 100.0
    return value


def parse_length_spec(spec: str) -> tuple[float, float]:
    """Parse fry body length range or single target into (min_cm, max_cm)."""
    cleaned = strip_and_nfkc(spec)
    m_range = RANGE_LEN_RE.match(cleaned)
    if m_range:
        low_raw, high_raw, unit = float(m_range.group(1)), float(m_range.group(2)), m_range.group(3)
        low_cm = _unit_to_cm(low_raw, unit)
        high_cm = _unit_to_cm(high_raw, unit)
    else:
        m_single = SINGLE_LEN_RE.match(cleaned)
        if not m_single:
            raise IntakeValidationError("INVALID_LENGTH_SPEC", f"Unrecognized fry length specification: {spec!r}")
        center_cm = _unit_to_cm(float(m_single.group(1)), m_single.group(2))
        low_cm = max(1.0, center_cm * 0.85)
        high_cm = center_cm * 1.15

    if not (math.isfinite(low_cm) and math.isfinite(high_cm)) or low_cm <= 0.0 or high_cm > 120.0 or low_cm > high_cm:
        raise IntakeValidationError("OUT_OF_RANGE_LENGTH", f"Fry body length out of bounds: [{low_cm}, {high_cm}] cm")
    return round(low_cm, 3), round(high_cm, 3)


def parse_temp_spec(spec: str) -> float:
    """Parse destination tarmac temperature into degrees Celsius."""
    cleaned = strip_and_nfkc(spec)
    match = TEMP_RE.match(cleaned)
    if not match:
        raise IntakeValidationError("INVALID_TEMP_SPEC", f"Unrecognized temperature specification: {spec!r}")
    val = float(match.group(1))
    unit = (match.group(2) or "C").upper()
    celsius = (val - 32.0) * (5.0 / 9.0) if unit in {"F", "℉"} else val
    if not math.isfinite(celsius) or celsius < -30.0 or celsius > 60.0:
        raise IntakeValidationError("OUT_OF_RANGE_TEMP", f"Destination temperature out of bounds: {celsius}C")
    return round(celsius, 3)


def parse_oxygen_spec(spec: str) -> float:
    """Parse pure-oxygen bag endurance into hours."""
    cleaned = strip_and_nfkc(spec)
    match = OXYGEN_RE.match(cleaned)
    if not match:
        raise IntakeValidationError("INVALID_OXYGEN_SPEC", f"Unrecognized oxygen endurance specification: {spec!r}")
    val = float(match.group(1))
    unit = (match.group(2) or "h").lower()
    hours = val / 60.0 if unit in {"m", "min", "mins", "分钟"} else val
    if not math.isfinite(hours) or hours < 1.0 or hours > 72.0:
        raise IntakeValidationError("OUT_OF_RANGE_OXYGEN", f"Oxygen tolerance hours out of bounds: {hours}h")
    return round(hours, 3)


def _l2_normalize(vec: list[float]) -> tuple[float, ...]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 1e-12:
        return tuple(0.0 for _ in vec)
    return tuple(v / norm for v in vec)


class FryQueryIntakeService:
    """Normalizes buyer requests into typed, bounded queries for multi-channel recall."""

    def normalize(self, raw_payload: dict[str, Any] | KoiQueryInput) -> NormalizedFryQuery:
        """Validate and canonicalize a raw buyer query or KoiQueryInput instance."""
        req = raw_payload if isinstance(raw_payload, KoiQueryInput) else KoiQueryInput.from_mapping(raw_payload)
        if not math.isfinite(req.transit_hours) or req.transit_hours <= 0.0 or req.transit_hours > 72.0:
            raise IntakeValidationError("INVALID_TRANSIT_HOURS", f"transit_hours must be in (0, 72]: {req.transit_hours}")
        if req.layovers < 0 or req.layovers > 8:
            raise IntakeValidationError("INVALID_LAYOVERS", f"layovers must be in [0, 8]: {req.layovers}")
        if req.requested_boxes <= 0 or req.requested_boxes > 500:
            raise IntakeValidationError("INVALID_BOX_COUNT", f"requested_boxes must be in [1, 500]: {req.requested_boxes}")
        if req.top_k <= 0 or req.top_k > 100:
            raise IntakeValidationError("INVALID_TOP_K", f"top_k must be in [1, 100]: {req.top_k}")

        cleaned_query = strip_and_nfkc(req.query)
        cleaned_hint = strip_and_nfkc(req.strain_hint)
        if not cleaned_query:
            raise IntakeValidationError("EMPTY_QUERY", "Normalized query must not be empty")

        min_len, max_len = parse_length_spec(req.length_spec)
        dest_temp_c = parse_temp_spec(req.dest_temp_spec)
        oxygen_hours = parse_oxygen_spec(req.oxygen_spec)

        raw_tokens = TOKEN_RE.findall(f"{cleaned_query} {cleaned_hint}".lower())
        tokens: list[str] = []
        seen_tok: set[str] = set()
        for tok in raw_tokens:
            if tok not in seen_tok:
                seen_tok.add(tok)
                tokens.append(tok)

        strains: list[str] = []
        bloodlines: list[str] = [strip_and_nfkc(b).upper() for b in req.preferred_bloodlines if strip_and_nfkc(b)]
        domain_hits = 0

        for tok in tokens:
            if tok in STRAIN_ALIASES:
                canon = STRAIN_ALIASES[tok]
                if canon not in strains:
                    strains.append(canon)
                domain_hits += 1
            elif tok in BLOODLINE_ALIASES:
                canon_b = BLOODLINE_ALIASES[tok]
                if canon_b not in bloodlines:
                    bloodlines.append(canon_b)
                domain_hits += 1
            elif tok in AQUACULTURE_VOCAB:
                domain_hits += 1
            else:
                # Substring check for compound Chinese aquaculture words like "红白锦鲤" or "昭和三色"
                matched_compound = False
                for alias, canon in STRAIN_ALIASES.items():
                    if len(alias) >= 2 and alias in tok:
                        if canon not in strains:
                            strains.append(canon)
                        matched_compound = True
                for b_alias, b_canon in BLOODLINE_ALIASES.items():
                    if len(b_alias) >= 2 and b_alias in tok:
                        if b_canon not in bloodlines:
                            bloodlines.append(b_canon)
                        matched_compound = True
                if not matched_compound:
                    for vocab in ("锦鲤", "鱼苗", "纯氧", "打包", "配箱", "高背", "体态", "红白", "大正", "昭和", "白写"):
                        if vocab in tok:
                            matched_compound = True
                            break
                if matched_compound:
                    domain_hits += 1

        domain_signal_ratio = domain_hits / max(len(tokens), 1)
        vec = self._build_pattern_vector(strains, tokens, min_len, max_len)

        return NormalizedFryQuery(
            request_id=req.request_id,
            cleaned_query=cleaned_query,
            tokens=tuple(tokens),
            canonical_strains=tuple(strains),
            preferred_bloodlines=tuple(dict.fromkeys(bloodlines)),
            min_length_cm=min_len,
            max_length_cm=max_len,
            dest_temp_c=dest_temp_c,
            oxygen_tolerance_hours=oxygen_hours,
            transit_hours=round(req.transit_hours, 3),
            dest_airport=strip_and_nfkc(req.dest_airport).upper(),
            dest_region=strip_and_nfkc(req.dest_region).upper(),
            layovers=req.layovers,
            requested_boxes=req.requested_boxes,
            top_k=req.top_k,
            domain_signal_ratio=round(domain_signal_ratio, 4),
            pattern_query_vector=vec,
        )

    @staticmethod
    def _build_pattern_vector(
        strains: list[str],
        tokens: list[str],
        min_len: float,
        max_len: float,
    ) -> tuple[float, ...]:
        """Build an L2-normalized 8D pattern & conformation preference vector."""
        if strains:
            accum = [0.0] * 8
            for strain in strains:
                prof = STRAIN_VECTOR_PROFILES.get(strain, (0.75,) * 8)
                for idx in range(8):
                    accum[idx] += prof[idx]
            base = [val / len(strains) for val in accum]
        else:
            base = [0.65, 0.65, 0.50, 0.65, 0.70, 0.65, 0.60, 0.65]

        # Subtle conformation emphasis from query keywords & target fry size
        token_set = set(tokens)
        if "高背" in token_set or "tategoi" in token_set:
            base[4] = min(1.0, base[4] + 0.12)
            base[7] = min(1.0, base[7] + 0.10)
        if "墨质" in token_set or "元黑" in token_set or "肩墨" in token_set:
            base[2] = min(1.0, base[2] + 0.15)
        mid_len = 0.5 * (min_len + max_len)
        base[6] = max(0.1, min(1.0, 0.55 + 0.02 * (mid_len - 10.0)))
        return _l2_normalize(base)
