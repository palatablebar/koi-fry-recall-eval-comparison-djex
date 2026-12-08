"""Priority-invariant quarantine, heatwave oxygen, and airport curfew arbitration service."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Iterable

from .contracts import (
    GateCandidateContext,
    GateDecisionRecord,
    GateEvaluationResult,
    QuarantineRule,
)


def canonicalize_rules(rules: Iterable[QuarantineRule | dict[str, Any]]) -> tuple[QuarantineRule, ...]:
    """Convert raw rule dicts to QuarantineRule objects in strict priority-descending order.

    Sorting key (-tier_rank, -sub_priority, -action_severity, rule_id) guarantees
    that arbitrary permutations of the input rule list yield an identical rule table.
    """
    parsed = [
        rule if isinstance(rule, QuarantineRule) else QuarantineRule.from_mapping(rule)
        for rule in rules
    ]
    parsed.sort(key=lambda r: (-r.tier_rank, -r.sub_priority, -r.action_severity, r.rule_id))
    return tuple(parsed)


class GillQuarantineGateService:
    """Evaluates gill-quarantine, heatwave oxygen, and curfew rules with config_hash cache binding."""

    module_name = "gill_quarantine_gate"

    def __init__(
        self,
        rules: Iterable[QuarantineRule | dict[str, Any]] | None = None,
        config_hash: str = "bootstrap",
        version: int = 1,
    ) -> None:
        self._config_hash = config_hash
        self._version = version
        self._rules: tuple[QuarantineRule, ...] = canonicalize_rules(rules or ())
        self._decision_cache: dict[str, GateEvaluationResult] = {}
        self.cache_hits = 0
        self.cache_invalidations = 0

    @property
    def bound_config_hash(self) -> str:
        """Return currently bound policy configuration hash."""
        return self._config_hash

    @property
    def bound_version(self) -> int:
        """Return currently bound policy version."""
        return self._version

    @property
    def rules(self) -> tuple[QuarantineRule, ...]:
        """Return canonically ordered rules."""
        return self._rules

    def update_rules(
        self,
        rules: Iterable[QuarantineRule | dict[str, Any]],
        config_hash: str,
        version: int,
        clear_cache: bool = True,
    ) -> None:
        """Install a newly published or rolled-back ruleset and optionally clear decision caches."""
        self._rules = canonicalize_rules(rules)
        self._config_hash = config_hash
        self._version = version
        if clear_cache:
            self._decision_cache.clear()

    def invalidate_config_cache(self, config_hash: str, version: int) -> int:
        """Invalidate cached gate evaluations when koi_ban_hub switches config_hash."""
        evicted = len(self._decision_cache)
        self._decision_cache.clear()
        self._config_hash = config_hash
        self._version = version
        self.cache_invalidations += 1
        return evicted

    @staticmethod
    def _rule_matches(rule: QuarantineRule, ctx: GateCandidateContext) -> bool:
        if rule.tier == "QUARANTINE_BAN":
            pond_hit = bool(rule.pond_regions) and ctx.pond_region in rule.pond_regions
            dest_hit = bool(rule.dest_regions) and ctx.dest_region in rule.dest_regions
            flag_hit = bool(rule.disease_flags) and bool(set(rule.disease_flags) & set(ctx.disease_flags))
            # If both dest_regions and disease_flags are specified on a border rule, match if dest_region AND disease_flag,
            # or if pond_region / disease_flag triggers an outright origin embargo.
            if rule.dest_regions and rule.disease_flags:
                return dest_hit and flag_hit
            return pond_hit or flag_hit or dest_hit

        if rule.tier == "HEATWAVE_OXYGEN_STOP":
            effective_oxy = min(ctx.max_oxygen_hours, ctx.oxygen_tolerance_hours)
            oxygen_margin = effective_oxy - ctx.transit_hours
            dest_overheat = rule.max_dest_temp_c is not None and ctx.dest_temp_c >= rule.max_dest_temp_c
            pond_overheat = rule.max_pond_temp_c is not None and ctx.pond_temp_c >= rule.max_pond_temp_c
            margin_short = (
                rule.min_oxygen_margin_hours is not None and oxygen_margin < rule.min_oxygen_margin_hours
            )
            return dest_overheat or pond_overheat or margin_short

        if rule.tier == "AIRPORT_CURFEW":
            airport_hit = bool(rule.restricted_airports) and ctx.dest_airport in rule.restricted_airports
            layover_hit = rule.max_layovers is not None and ctx.layovers > rule.max_layovers
            return airport_hit or layover_hit

        if rule.tier == "GRADE_PREF":
            grade_hit = bool(rule.preferred_grades) and ctx.grade in rule.preferred_grades
            blood_hit = bool(rule.preferred_bloodlines) and ctx.bloodline in rule.preferred_bloodlines
            return grade_hit or blood_hit

        return False

    def evaluate_candidate(self, ctx: GateCandidateContext) -> GateDecisionRecord:
        """Arbitrate all matching rules for a single candidate under strict tier precedence."""
        matched: list[QuarantineRule] = [rule for rule in self._rules if self._rule_matches(rule, ctx)]
        if not matched:
            return GateDecisionRecord(
                lot_id=ctx.lot_id,
                allowed=True,
                action="ALLOW",
                winning_rule_id=None,
                winning_tier=None,
                reason_codes=(),
                overridden_rule_ids=(),
                matched_rule_ids=(),
                adjusted_logit=ctx.base_logit,
                ice_pack_required=False,
            )

        # Matched rules are already in strict canonical order (-tier_rank, -sub_priority, -action_severity, rule_id).
        winner = matched[0]
        overridden = [r.rule_id for r in matched[1:] if r.tier_rank < winner.tier_rank or r.action != winner.action]
        blocking = any(r.action == "BLOCK" for r in matched)
        ice_pack = any(r.action == "ICE_PACK_MANDATE" for r in matched)
        reason_codes = tuple(dict.fromkeys(r.reason_code for r in matched))

        # Apply soft preference deltas ONLY when not blocked by higher tiers
        adjusted_logit = ctx.base_logit
        if not blocking:
            for rule in matched:
                if rule.tier == "GRADE_PREF":
                    adjusted_logit += rule.score_delta
                elif rule.action == "ICE_PACK_MANDATE":
                    adjusted_logit -= 0.15

        return GateDecisionRecord(
            lot_id=ctx.lot_id,
            allowed=not blocking,
            action="BLOCK" if blocking else winner.action,
            winning_rule_id=winner.rule_id,
            winning_tier=winner.tier,
            reason_codes=reason_codes,
            overridden_rule_ids=tuple(overridden),
            matched_rule_ids=tuple(r.rule_id for r in matched),
            adjusted_logit=adjusted_logit,
            ice_pack_required=ice_pack,
        )

    def _batch_cache_key(self, contexts: Iterable[GateCandidateContext]) -> str:
        fingerprint = [
            (
                c.lot_id,
                c.pond_region,
                round(c.pond_temp_c, 3),
                round(c.dest_temp_c, 3),
                round(c.oxygen_tolerance_hours, 3),
                round(c.transit_hours, 3),
                c.dest_airport,
                c.dest_region,
                c.layovers,
                c.disease_flags,
                round(c.base_logit, 6),
            )
            for c in contexts
        ]
        raw = json.dumps(
            {"config_hash": self._config_hash, "version": self._version, "items": fingerprint},
            sort_keys=True,
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def evaluate_batch(self, contexts: Iterable[GateCandidateContext]) -> GateEvaluationResult:
        """Evaluate all candidate lots, reusing config_hash-bound cache when unchanged."""
        ctx_list = list(contexts)
        cache_key = self._batch_cache_key(ctx_list)
        cached = self._decision_cache.get(cache_key)
        if cached is not None and cached.config_hash == self._config_hash:
            self.cache_hits += 1
            return GateEvaluationResult(
                config_hash=cached.config_hash,
                version=cached.version,
                decisions=cached.decisions,
                allowed_lot_ids=cached.allowed_lot_ids,
                blocked_lot_ids=cached.blocked_lot_ids,
                conflict_count=cached.conflict_count,
                cache_hit=True,
                matched_summary=dict(cached.matched_summary),
            )

        decisions = tuple(self.evaluate_candidate(ctx) for ctx in ctx_list)
        allowed_ids = tuple(d.lot_id for d in decisions if d.allowed)
        blocked_ids = tuple(d.lot_id for d in decisions if not d.allowed)
        conflict_count = sum(1 for d in decisions if d.overridden_rule_ids)
        tier_counts: dict[str, int] = {}
        for d in decisions:
            if d.winning_tier:
                tier_counts[d.winning_tier] = tier_counts.get(d.winning_tier, 0) + 1

        result = GateEvaluationResult(
            config_hash=self._config_hash,
            version=self._version,
            decisions=decisions,
            allowed_lot_ids=allowed_ids,
            blocked_lot_ids=blocked_ids,
            conflict_count=conflict_count,
            cache_hit=False,
            matched_summary=tier_counts,
        )
        self._decision_cache[cache_key] = result
        return result
