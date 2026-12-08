"""Largest-remainder (Hamilton) box quota allocator guaranteeing exact box conservation."""

from __future__ import annotations

from decimal import Decimal, ROUND_DOWN
from typing import Iterable

from .contracts import QuotaAllocationItem, QuotaAllocationResult, QuotaSlotDemand


def _compute_fry_density(min_cm: float, max_cm: float, dest_temp_c: float, ice_pack_required: bool) -> tuple[int, int]:
    """Determine safe fry count per pure-oxygen insulated box and cooling gel-ice packs."""
    avg_cm = max(5.0, 0.5 * (min_cm + max_cm))
    # Baseline oxygen bag density inversely scales with fry body length
    if avg_cm <= 11.0:
        base_fry = 45
    elif avg_cm <= 14.0:
        base_fry = 32
    elif avg_cm <= 17.0:
        base_fry = 22
    else:
        base_fry = 14

    if dest_temp_c >= 30.0 or ice_pack_required:
        fry_per_box = max(6, int(round(base_fry * 0.72)))
        ice_packs = 3 if dest_temp_c >= 32.0 else 2
    elif dest_temp_c >= 26.0:
        fry_per_box = max(8, int(round(base_fry * 0.88)))
        ice_packs = 1
    else:
        fry_per_box = base_fry
        ice_packs = 0
    return fry_per_box, ice_packs


class OxBagQuotaMixerService:
    """Allocates shipping boxes across eligible koi lots via Decimal Largest Remainder."""

    def allocate(
        self,
        slots: Iterable[QuotaSlotDemand],
        total_boxes: int,
        dest_temp_c: float = 25.0,
    ) -> QuotaAllocationResult:
        """Allocate integer oxygen-packed boxes with exact sum conservation and stock-cap compliance."""
        if total_boxes < 0:
            raise ValueError(f"total_boxes must be non-negative, got {total_boxes}")
        slot_list = [s for s in slots if s.max_boxes > 0]
        if total_boxes == 0 or not slot_list:
            return QuotaAllocationResult(
                requested_boxes=total_boxes,
                target_allocatable_boxes=0,
                allocated_total=0,
                unfilled_boxes=total_boxes,
                conserved=True,
                items=(),
            )

        total_capacity = sum(s.max_boxes for s in slot_list)
        target_total = min(total_boxes, total_capacity)
        unfilled = total_boxes - target_total

        # Prepare Decimal weights; fall back to uniform weights if all weights are zero
        raw_weights = [Decimal(str(max(0.0, s.weight))) for s in slot_list]
        weight_sum = sum(raw_weights)
        if weight_sum <= Decimal("0"):
            raw_weights = [Decimal("1") for _ in slot_list]
            weight_sum = Decimal(len(slot_list))

        allocations: dict[str, int] = {s.slot_id: 0 for s in slot_list}
        exact_quotas: dict[str, Decimal] = {}
        remainders: dict[str, Decimal] = {}
        shares: dict[str, Decimal] = {
            s.slot_id: w / weight_sum for s, w in zip(slot_list, raw_weights)
        }

        # Initial reference exact quotas for reporting
        for s in slot_list:
            exact_quotas[s.slot_id] = Decimal(target_total) * shares[s.slot_id]

        # Capacity-constrained iterative Hamilton Largest Remainder allocation
        remaining_to_assign = target_total
        active_slots = list(slot_list)

        while remaining_to_assign > 0 and active_slots:
            active_weight_sum = sum(shares[s.slot_id] for s in active_slots)
            if active_weight_sum <= Decimal("0"):
                active_weight_sum = Decimal(len(active_slots))
                round_shares = {s.slot_id: Decimal("1") / active_weight_sum for s in active_slots}
            else:
                round_shares = {s.slot_id: shares[s.slot_id] / active_weight_sum for s in active_slots}

            round_rem: list[tuple[Decimal, Decimal, str]] = []
            assigned_in_round = 0
            capped_hit = False

            for s in active_slots:
                headroom = s.max_boxes - allocations[s.slot_id]
                quota = Decimal(remaining_to_assign) * round_shares[s.slot_id]
                floor_val = int(quota.to_integral_value(rounding=ROUND_DOWN))
                rem_val = quota - Decimal(floor_val)
                if s.slot_id not in remainders:
                    remainders[s.slot_id] = rem_val

                if floor_val >= headroom:
                    allocations[s.slot_id] += headroom
                    assigned_in_round += headroom
                    if floor_val > headroom:
                        capped_hit = True
                else:
                    allocations[s.slot_id] += floor_val
                    assigned_in_round += floor_val
                    round_rem.append((rem_val, round_shares[s.slot_id], s.slot_id))

            remaining_to_assign -= assigned_in_round

            if not capped_hit and remaining_to_assign > 0:
                round_rem.sort(key=lambda item: (-item[0], -item[1], item[2]))
                for _, _, sid in round_rem:
                    if remaining_to_assign <= 0:
                        break
                    slot_obj = next(item for item in active_slots if item.slot_id == sid)
                    if allocations[sid] < slot_obj.max_boxes:
                        allocations[sid] += 1
                        remaining_to_assign -= 1

            active_slots = [s for s in active_slots if allocations[s.slot_id] < s.max_boxes]

        allocated_sum = sum(allocations.values())
        if allocated_sum != target_total:
            raise AssertionError(
                f"Conservation invariant violated: allocated {allocated_sum} != target {target_total}"
            )

        items: list[QuotaAllocationItem] = []
        for s in slot_list:
            boxes = allocations[s.slot_id]
            fry_per_box, ice_packs = _compute_fry_density(
                s.min_length_cm, s.max_length_cm, dest_temp_c, s.ice_pack_required
            )
            items.append(
                QuotaAllocationItem(
                    slot_id=s.slot_id,
                    strain=s.strain,
                    grade=s.grade,
                    normalized_share=float(shares[s.slot_id]),
                    exact_quota=float(exact_quotas[s.slot_id]),
                    allocated_boxes=boxes,
                    remainder=float(remainders.get(s.slot_id, Decimal("0"))),
                    fry_per_box=fry_per_box,
                    estimated_fry_total=boxes * fry_per_box,
                    ice_packs_per_box=ice_packs,
                )
            )

        items.sort(key=lambda item: (-item.allocated_boxes, -item.normalized_share, item.slot_id))
        return QuotaAllocationResult(
            requested_boxes=total_boxes,
            target_allocatable_boxes=target_total,
            allocated_total=allocated_sum,
            unfilled_boxes=unfilled,
            conserved=(allocated_sum == target_total),
            items=tuple(items),
        )
