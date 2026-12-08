"""Top-level coordinator wiring all eight koi fry recall, quarantine, calibration, and ledger modules."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .fry_query_intake import FryQueryIntakeService, IntakeValidationError
from .fry_recall_eval import FryRecallEvalService
from .gill_quarantine_gate import GateCandidateContext, GillQuarantineGateService
from .koi_ban_hub import KoiBanHubService
from .koi_dispatch_log import KoiDispatchLogService
from .koi_ips_calibrator import CalibrationInputCandidate, KoiIpsCalibratorService
from .koi_wal_vault import KoiWalVault, StaleEditionConflictError
from .ox_bag_quota_mixer import OxBagQuotaMixerService, QuotaSlotDemand
from .paired_recall_eval import (
    CheckpointInputMismatchError,
    FinalizationBlockedError,
    PairedEvalStore,
    PairedRecallEvalService,
)
from .pond_multi_recall import PondLotRecord, PondMultiRecallService, RecallQuerySpec


def _default_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


class RecallCoordinator:
    """Orchestrates end-to-end koi fry multi-channel recall, quarantine arbitration, IPS calibration, and dispatch logging."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        policy_path: str | Path | None = None,
        pond_seed_path: str | Path | None = None,
        paired_eval_db_path: str | Path | None = None,
    ) -> None:
        root = _default_project_root()
        self.project_root = root
        self.db_path = Path(db_path or os.environ.get("KOI_FRY_DB") or (root / "data" / "koi_fry_recall.sqlite3"))
        self.paired_eval_db_path = Path(
            paired_eval_db_path
            or os.environ.get("KOI_FRY_PAIRED_EVAL_DB")
            or (root / "data" / "paired_recall_eval.sqlite3")
        )
        self.policy_path = Path(
            policy_path or os.environ.get("KOI_FRY_POLICY") or (root / "configs" / "quarantine_policy.json")
        )
        self.pond_seed_path = Path(
            pond_seed_path or os.environ.get("KOI_FRY_POND_SEED") or (root / "configs" / "pond_stock_seed.json")
        )

        self.vault = KoiWalVault(self.db_path)
        self.intake = FryQueryIntakeService()
        self.multi_recall = PondMultiRecallService(lots=self._load_pond_lots())
        self.quarantine_gate = GillQuarantineGateService()
        self.ips_calibrator = KoiIpsCalibratorService()
        self.quota_mixer = OxBagQuotaMixerService()
        self.dispatch_log = KoiDispatchLogService(self.vault)
        self.ban_hub = KoiBanHubService(
            self.vault,
            observers=[self.quarantine_gate, self.ips_calibrator, self.dispatch_log],
        )
        self.eval_service = FryRecallEvalService()
        self.paired_eval_store = PairedEvalStore(self.paired_eval_db_path)
        self.paired_eval_service = PairedRecallEvalService(self.paired_eval_store)

        policy_data = self._load_json(self.policy_path)
        self.ban_hub.bootstrap_policy(
            edition_tag=str(policy_data.get("edition_tag", "2026-summer-v1")),
            rules=list(policy_data.get("rules", ())),
            ips_config=dict(policy_data.get("ips_config", {})),
            note=str(policy_data.get("note", "Bootstrap policy edition")),
        )

    @staticmethod
    def _load_json(path: Path) -> dict[str, Any]:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)

    def _load_pond_lots(self) -> list[PondLotRecord]:
        data = self._load_json(self.pond_seed_path)
        return [PondLotRecord.from_mapping(item) for item in data.get("lots", ())]

    def health_snapshot(self) -> dict[str, Any]:
        """Return runtime health and active policy fingerprint."""
        state = self.ban_hub.get_state()
        return {
            "status": "ok",
            "service": "koi_fry_recall",
            "active_version": state.active_version,
            "edition_tag": state.edition_tag,
            "config_hash": state.config_hash,
            "indexed_lots": len(self.multi_recall._lots),
            "observers": self.ban_hub.observer_names,
        }

    def run_recall(self, raw_request: dict[str, Any]) -> dict[str, Any]:
        """Execute full 8-stage retrieval, quarantine gate, IPS calibration, quota mixing, and ledger recording."""
        norm_q = self.intake.normalize(raw_request)
        fusion_mode = str(raw_request.get("fusion_mode", "hybrid")).lower()
        if fusion_mode not in {"hybrid", "rrf", "zscore"}:
            raise IntakeValidationError("INVALID_FUSION_MODE", f"Unsupported fusion_mode: {fusion_mode}")

        recall_spec = RecallQuerySpec(
            request_id=norm_q.request_id,
            tokens=norm_q.tokens,
            canonical_strains=norm_q.canonical_strains,
            preferred_bloodlines=norm_q.preferred_bloodlines,
            min_length_cm=norm_q.min_length_cm,
            max_length_cm=norm_q.max_length_cm,
            pattern_query_vector=norm_q.pattern_query_vector,
            top_k=max(norm_q.top_k * 2, 8),
            fusion_mode=fusion_mode,
        )
        recall_res = self.multi_recall.recall(recall_spec)

        gate_contexts = [
            GateCandidateContext(
                lot_id=cand.lot.lot_id,
                strain=cand.lot.strain,
                bloodline=cand.lot.bloodline,
                grade=cand.lot.grade,
                pond_region=cand.lot.pond_region,
                pond_temp_c=cand.lot.pond_temp_c,
                max_oxygen_hours=cand.lot.max_oxygen_hours,
                disease_flags=cand.lot.disease_flags,
                dest_temp_c=norm_q.dest_temp_c,
                oxygen_tolerance_hours=norm_q.oxygen_tolerance_hours,
                transit_hours=norm_q.transit_hours,
                dest_airport=norm_q.dest_airport,
                dest_region=norm_q.dest_region,
                layovers=norm_q.layovers,
                base_logit=cand.fused_logit,
            )
            for cand in recall_res.candidates
        ]
        gate_res = self.quarantine_gate.evaluate_batch(gate_contexts)
        gate_by_id = {d.lot_id: d for d in gate_res.decisions}
        lot_by_id = {c.lot.lot_id: c.lot for c in recall_res.candidates}

        cal_inputs = []
        for cand in recall_res.candidates:
            decision = gate_by_id[cand.lot.lot_id]
            if decision.allowed:
                quality_sig = max(0.0, min(1.0, cand.lot.live_arrival_rate * cand.lot.breeder_reliability))
                cal_inputs.append(
                    CalibrationInputCandidate(
                        lot_id=cand.lot.lot_id,
                        strain=cand.lot.strain,
                        bloodline=cand.lot.bloodline,
                        grade=cand.lot.grade,
                        available_boxes=cand.lot.available_boxes,
                        historical_exposure_pos=cand.lot.historical_exposure_pos,
                        raw_logit=decision.adjusted_logit,
                        quality_signal=quality_sig,
                    )
                )

        cal_res = self.ips_calibrator.calibrate(
            cal_inputs,
            domain_signal_ratio=norm_q.domain_signal_ratio,
        )

        # Determine final dispatch decision and box quota mixing
        if not cal_inputs:
            final_decision = "BLOCKED"
            reason_codes = sorted(
                {rc for d in gate_res.decisions if not d.allowed for rc in d.reason_codes}
                or {"ALL_CANDIDATES_BLOCKED_BY_QUARANTINE_GATE"}
            )
            quota_dict = self.quota_mixer.allocate([], norm_q.requested_boxes, norm_q.dest_temp_c).to_dict()
        elif cal_res.ood_rejected:
            final_decision = "OOD_REJECTED"
            reason_codes = list(cal_res.ood_reasons)
            quota_dict = self.quota_mixer.allocate([], norm_q.requested_boxes, norm_q.dest_temp_c).to_dict()
        else:
            top_calibrated = list(cal_res.candidates[: norm_q.top_k])
            slots = [
                QuotaSlotDemand(
                    slot_id=item.lot_id,
                    strain=item.strain,
                    grade=item.grade,
                    weight=item.calibrated_prob,
                    max_boxes=item.available_boxes,
                    min_length_cm=lot_by_id[item.lot_id].min_length_cm,
                    max_length_cm=lot_by_id[item.lot_id].max_length_cm,
                    ice_pack_required=gate_by_id[item.lot_id].ice_pack_required,
                )
                for item in top_calibrated
            ]
            quota_res = self.quota_mixer.allocate(
                slots=slots,
                total_boxes=norm_q.requested_boxes,
                dest_temp_c=norm_q.dest_temp_c,
            )
            quota_dict = quota_res.to_dict()
            final_decision = "PARTIAL" if quota_res.unfilled_boxes > 0 else "RELEASED"
            reason_codes = sorted(
                {rc for d in gate_res.decisions if d.allowed for rc in d.reason_codes}
                | ({"INSUFFICIENT_POND_BOX_CAPACITY"} if quota_res.unfilled_boxes > 0 else {"DISPATCH_RELEASED"})
            )

        voucher_payload = {
            "request_id": norm_q.request_id,
            "decision": final_decision,
            "allowed_lots": list(gate_res.allowed_lot_ids),
            "blocked_lots": list(gate_res.blocked_lot_ids),
            "allocated_total": quota_dict["allocated_total"],
            "free_energy": cal_res.free_energy,
        }
        voucher = self.dispatch_log.record_voucher(
            request_id=norm_q.request_id,
            decision=final_decision,
            reason_codes=reason_codes,
            payload=voucher_payload,
            config_hash=gate_res.config_hash,
        )

        return {
            "request_id": norm_q.request_id,
            "decision": final_decision,
            "reason_codes": reason_codes,
            "config_hash": gate_res.config_hash,
            "active_version": gate_res.version,
            "normalized_query": norm_q.to_dict(),
            "recall": {
                "fusion_mode": recall_res.fusion_mode,
                "channel_counts": recall_res.channel_counts,
                "candidates": [c.to_dict() for c in recall_res.candidates[: norm_q.top_k]],
            },
            "quarantine_gate": {
                "allowed_lot_ids": list(gate_res.allowed_lot_ids),
                "blocked_lot_ids": list(gate_res.blocked_lot_ids),
                "conflict_count": gate_res.conflict_count,
                "cache_hit": gate_res.cache_hit,
                "decisions": [d.to_dict() for d in gate_res.decisions],
            },
            "calibration": {
                "ood_rejected": cal_res.ood_rejected,
                "ood_reasons": list(cal_res.ood_reasons),
                "free_energy": cal_res.free_energy,
                "domain_signal_ratio": cal_res.domain_signal_ratio,
                "max_probability": cal_res.max_probability,
                "cache_hit": cal_res.cache_hit,
                "candidates": (
                    [] if cal_res.ood_rejected else [c.to_dict() for c in cal_res.candidates[: norm_q.top_k]]
                ),
            },
            "quota_allocation": quota_dict,
            "dispatch_voucher": voucher.to_dict(),
        }

    def run_gate(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Run standalone quarantine/heatwave/curfew conflict arbitration over candidate contexts."""
        if not isinstance(payload, dict) or not isinstance(payload.get("candidates"), list) or not payload["candidates"]:
            raise ValueError("Payload must include non-empty 'candidates' array")
        if "rules" in payload and isinstance(payload["rules"], list):
            # Allow stateless ad-hoc rule permutation testing without mutating persisted policy
            temp_gate = GillQuarantineGateService(
                rules=payload["rules"],
                config_hash="adhoc-rules",
                version=0,
            )
            gate_svc = temp_gate
        else:
            gate_svc = self.quarantine_gate

        contexts: list[GateCandidateContext] = []
        for idx, item in enumerate(payload["candidates"]):
            if not isinstance(item, dict) or not item.get("lot_id"):
                raise ValueError(f"Candidate at index {idx} must be an object with 'lot_id'")
            contexts.append(
                GateCandidateContext(
                    lot_id=str(item["lot_id"]),
                    strain=str(item.get("strain", "KOHAKU")).upper(),
                    bloodline=str(item.get("bloodline", "DAINICHI")).upper(),
                    grade=str(item.get("grade", "TATEGOI")).upper(),
                    pond_region=str(item.get("pond_region", "NIIGATA_MAIN")).upper(),
                    pond_temp_c=float(item.get("pond_temp_c", 22.0)),
                    max_oxygen_hours=float(item.get("max_oxygen_hours", 30.0)),
                    disease_flags=tuple(str(f).upper() for f in item.get("disease_flags", ())),
                    dest_temp_c=float(item.get("dest_temp_c", 25.0)),
                    oxygen_tolerance_hours=float(item.get("oxygen_tolerance_hours", 24.0)),
                    transit_hours=float(item.get("transit_hours", 12.0)),
                    dest_airport=str(item.get("dest_airport", "PVG_CARGO")).upper(),
                    dest_region=str(item.get("dest_region", "CN_EAST")).upper(),
                    layovers=int(item.get("layovers", 0)),
                    base_logit=float(item.get("base_logit", 0.0)),
                )
            )
        res = gate_svc.evaluate_batch(contexts)
        return {
            "config_hash": res.config_hash,
            "version": res.version,
            "allowed_lot_ids": list(res.allowed_lot_ids),
            "blocked_lot_ids": list(res.blocked_lot_ids),
            "conflict_count": res.conflict_count,
            "cache_hit": res.cache_hit,
            "decisions": [d.to_dict() for d in res.decisions],
        }

    def run_quota(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Run standalone Largest-Remainder pure-oxygen box quota allocation."""
        if not isinstance(payload, dict) or not isinstance(payload.get("slots"), list):
            raise ValueError("Payload must include 'slots' array")
        if "total_boxes" not in payload:
            raise ValueError("Payload must include 'total_boxes'")
        total_boxes = int(payload["total_boxes"])
        dest_temp_c = float(payload.get("dest_temp_c", 25.0))
        slots = [QuotaSlotDemand.from_mapping(item) for item in payload["slots"]]
        return self.quota_mixer.allocate(slots, total_boxes=total_boxes, dest_temp_c=dest_temp_c).to_dict()

    def get_ban_state(self) -> dict[str, Any]:
        """Return active quarantine policy edition and history."""
        return self.ban_hub.get_state().to_dict()

    def publish_ban(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Publish a new quarantine policy edition under optimistic lock."""
        if not isinstance(payload, dict):
            raise ValueError("Publish payload must be a JSON object")
        if "expected_version" not in payload or "rules" not in payload:
            raise ValueError("Publish payload requires 'expected_version' and 'rules'")
        outcome = self.ban_hub.publish_edition(
            expected_version=int(payload["expected_version"]),
            edition_tag=str(payload.get("edition_tag", "")),
            rules=list(payload["rules"]),
            ips_config=payload.get("ips_config"),
            note=str(payload.get("note", "")),
        )
        return outcome.to_dict()

    def rollback_ban(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Roll back to a prior quarantine policy edition under optimistic lock."""
        if not isinstance(payload, dict):
            raise ValueError("Rollback payload must be a JSON object")
        if "target_version" not in payload or "expected_version" not in payload:
            raise ValueError("Rollback payload requires 'target_version' and 'expected_version'")
        outcome = self.ban_hub.rollback_edition(
            target_version=int(payload["target_version"]),
            expected_version=int(payload["expected_version"]),
            note=str(payload.get("note", "")),
        )
        return outcome.to_dict()

    def evaluate_recall(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Evaluate Recall@k, MRR, and NDCG@k over a batch of recall evaluation cases."""
        if not isinstance(payload, dict) or not isinstance(payload.get("cases"), list):
            raise ValueError("Eval payload must include 'cases' array")
        k = int(payload.get("k", 3))
        return self.eval_service.evaluate(payload["cases"], k=k).to_dict()

    def run_paired_eval(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Run/resume an old-vs-new paired ranking evaluation and publish a provisional or final report."""
        if not isinstance(payload, dict) or not isinstance(payload.get("cases"), list):
            raise ValueError("Paired eval payload must include 'cases' array")
        k = int(payload.get("k", 3))
        publish_mode = str(payload.get("publish_mode", "AUTO"))
        run_id = payload.get("run_id")
        note = str(payload.get("note", ""))
        interrupt_after = payload.get("interrupt_after")
        if interrupt_after is not None:
            interrupt_after = int(interrupt_after)
            if interrupt_after <= 0:
                raise ValueError("interrupt_after must be a positive integer when provided")
        return self.paired_eval_service.run_paired_evaluation(
            payload["cases"],
            k=k,
            publish_mode=publish_mode,
            run_id=str(run_id) if run_id is not None else None,
            note=note,
            interrupt_after=interrupt_after,
        )

    def get_paired_report(self, report_id: str) -> dict[str, Any]:
        """Fetch one paired report; superseded report content stays fully queryable."""
        return self.paired_eval_service.get_report(str(report_id))

    def list_paired_reports(self) -> dict[str, Any]:
        """List every paired report, including superseded history, newest first."""
        reports = self.paired_eval_service.list_reports()
        return {"total_reports": len(reports), "reports": reports}

    def get_dispatch_chain(self, export_path: str | Path | None = None) -> dict[str, Any]:
        """Verify and return SHA-256 dispatch ledger links, optionally exporting atomically."""
        verification = self.dispatch_log.verify_chain()
        vouchers = [v.to_dict() for v in self.dispatch_log.list_vouchers()]
        exported_to = None
        if export_path is not None:
            exported_to = str(self.dispatch_log.export_chain_atomic(export_path))
        return {
            "verification": verification.to_dict(),
            "vouchers": vouchers,
            "exported_to": exported_to,
        }

    def run_demo(self) -> dict[str, Any]:
        """Execute sample wholesale requests and return full pipeline & chain verification report."""
        sample_req_path = self.project_root / "sample_data" / "fry_recall_requests.json"
        requests_data = self._load_json(sample_req_path)
        results = [self.run_recall(req) for req in requests_data.get("requests", ())]
        chain = self.get_dispatch_chain()
        return {
            "mode": "demo",
            "processed_requests": len(results),
            "results": results,
            "chain_verification": chain["verification"],
        }

    def run_degraded(self) -> dict[str, Any]:
        """Exercise dirty, OOD, stale-version conflict, heatwave conflict, and empty-set evaluation cases."""
        dirty_path = self.project_root / "sample_data" / "quarantine_editions_dirty.json"
        eval_path = self.project_root / "sample_data" / "fry_eval_cases.json"
        dirty_data = self._load_json(dirty_path)
        eval_data = self._load_json(eval_path)

        outcomes: list[dict[str, Any]] = []
        for scenario in dirty_data.get("scenarios", ()):
            sid = scenario["scenario_id"]
            if "expected_version" in scenario and "rules" in scenario:
                try:
                    self.publish_ban(scenario)
                    outcomes.append({"scenario_id": sid, "status": "UNEXPECTED_ACCEPT"})
                except StaleEditionConflictError as err:
                    outcomes.append(
                        {
                            "scenario_id": sid,
                            "status": "REJECTED_STALE_VERSION",
                            "expected_version": err.expected_version,
                            "active_version": err.active_version,
                        }
                    )
            elif "request" in scenario:
                res = self.run_recall(scenario["request"])
                outcomes.append(
                    {
                        "scenario_id": sid,
                        "decision": res["decision"],
                        "reason_codes": res["reason_codes"],
                        "ood_rejected": res["calibration"]["ood_rejected"],
                        "blocked_lots": res["quarantine_gate"]["blocked_lot_ids"],
                    }
                )
            elif "logits" in scenario:
                from .koi_ips_calibrator import shifted_logsumexp, shifted_softmax

                logits = [float(x) for x in scenario["logits"]]
                temp = float(scenario.get("temperature", 1.0))
                lse = shifted_logsumexp(logits, temperature=temp)
                probs = shifted_softmax(logits, temperature=temp)
                outcomes.append(
                    {
                        "scenario_id": sid,
                        "logsumexp": round(lse, 8),
                        "prob_sum": round(sum(probs), 12),
                        "probs": [round(p, 8) for p in probs],
                    }
                )

        eval_report = self.evaluate_recall(eval_data)
        return {
            "mode": "degraded",
            "scenarios": outcomes,
            "eval_report": eval_report,
            "chain_verification": self.dispatch_log.verify_chain().to_dict(),
        }
