"""Command-line interface for koi_fry_recall."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .fry_query_intake import IntakeValidationError
from .koi_wal_vault import EditionNotFoundError, StaleEditionConflictError
from .paired_recall_eval import (
    CheckpointInputMismatchError,
    FinalizationBlockedError,
    PairedReportNotFoundError,
)
from .recall_coordinator import RecallCoordinator


def _read_json_file(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"JSON file {path} must contain an object at root")
    return data


def build_parser() -> argparse.ArgumentParser:
    """Construct CLI argument parser with demo, degraded, recall, policy, and eval commands."""
    parser = argparse.ArgumentParser(
        prog="python3 -m koi_fry_recall.cli",
        description="Ornamental koi fry multi-channel recall fusion and quarantine linkage CLI",
    )
    parser.add_argument("--db", help="Optional SQLite WAL database path")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run sample wholesale koi fry recall workflow and dispatch verification")
    sub.add_parser("degraded", help="Run dirty OOD, stale-version conflict, ±500 logit, and empty-set eval suite")

    recall_p = sub.add_parser("recall", help="Run single wholesale koi fry recall request")
    recall_p.add_argument("--input", help="Path to request JSON file")
    recall_p.add_argument("--query", default="红白 锦鲤 鱼苗 12-15cm", help="Buyer query text")
    recall_p.add_argument("--strain-hint", default="", help="Optional strain hint")
    recall_p.add_argument("--length-spec", default="12-15cm", help="Target fry length range")
    recall_p.add_argument("--dest-temp", default="26C", help="Destination airport tarmac temperature")
    recall_p.add_argument("--oxygen-spec", default="28h", help="Pure oxygen bag endurance")
    recall_p.add_argument("--transit-hours", type=float, default=12.0, help="Air freight transit duration")
    recall_p.add_argument("--dest-airport", default="PVG_CARGO", help="Destination cargo airport code")
    recall_p.add_argument("--dest-region", default="CN_EAST", help="Destination region code")
    recall_p.add_argument("--layovers", type=int, default=0, help="Transit layover count")
    recall_p.add_argument("--boxes", type=int, default=8, help="Requested insulated shipping boxes")
    recall_p.add_argument("--top-k", type=int, default=5, help="Top-K candidate slots to return")
    recall_p.add_argument("--fusion-mode", default="hybrid", choices=["hybrid", "rrf", "zscore"])

    policy_p = sub.add_parser("policy", help="Inspect, publish, or roll back quarantine policy editions")
    policy_p.add_argument("--action", default="state", choices=["state", "publish", "rollback"])
    policy_p.add_argument("--input", help="Path to JSON payload for publish/rollback")
    policy_p.add_argument("--target-version", type=int, help="Target version for rollback")
    policy_p.add_argument("--expected-version", type=int, help="Optimistic lock expected active version")
    policy_p.add_argument("--note", default="", help="Audit note")

    eval_p = sub.add_parser("eval", help="Compute Recall@k, MRR, and NDCG@k from evaluation cases JSON")
    eval_p.add_argument("--input", help="Path to evaluation cases JSON (defaults to sample_data/fry_eval_cases.json)")
    eval_p.add_argument("--k", type=int, default=None, help="Cutoff rank k")

    paired_p = sub.add_parser(
        "eval-paired",
        help="Run/resume old-vs-new paired ranking evaluation and publish provisional/final reports",
    )
    paired_p.add_argument(
        "--input",
        help="Path to paired evaluation cases JSON (defaults to sample_data/paired_eval_cases.json)",
    )
    paired_p.add_argument("--k", type=int, default=None, help="Cutoff rank k")
    paired_p.add_argument(
        "--publish-mode",
        default=None,
        choices=["AUTO", "PROVISIONAL", "FINAL"],
        help="AUTO: final when all annotations are ready, provisional otherwise; FINAL is rejected if pending",
    )
    paired_p.add_argument("--run-id", default=None, help="Explicit run id to resume; defaults to fingerprint auto-resume")
    paired_p.add_argument("--note", default="", help="Audit note attached to the published report")
    paired_p.add_argument(
        "--interrupt-after",
        type=int,
        default=None,
        help="Score at most N new queries this invocation, then stop with a resumable checkpoint saved",
    )
    paired_p.add_argument(
        "--report-id",
        default=None,
        help="Fetch a previously published report (including superseded ones) instead of running an evaluation",
    )
    paired_p.add_argument("--list", action="store_true", help="List all paired reports including superseded history")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint returning process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    coord = RecallCoordinator(db_path=args.db)

    try:
        if args.command == "demo":
            output = coord.run_demo()
        elif args.command == "degraded":
            output = coord.run_degraded()
        elif args.command == "recall":
            if args.input:
                payload = _read_json_file(args.input)
            else:
                payload = {
                    "request_id": "CLI-RECALL-001",
                    "query": args.query,
                    "strain_hint": args.strain_hint,
                    "length_spec": args.length_spec,
                    "dest_temp_spec": args.dest_temp,
                    "oxygen_spec": args.oxygen_spec,
                    "transit_hours": args.transit_hours,
                    "dest_airport": args.dest_airport,
                    "dest_region": args.dest_region,
                    "layovers": args.layovers,
                    "requested_boxes": args.boxes,
                    "top_k": args.top_k,
                    "fusion_mode": args.fusion_mode,
                }
            output = coord.run_recall(payload)
        elif args.command == "policy":
            if args.action == "state":
                output = coord.get_ban_state()
            elif args.action == "publish":
                if not args.input:
                    raise ValueError("--input JSON is required for policy publish")
                payload = _read_json_file(args.input)
                if args.expected_version is not None:
                    payload["expected_version"] = args.expected_version
                output = coord.publish_ban(payload)
            else:
                payload = _read_json_file(args.input) if args.input else {}
                if args.target_version is not None:
                    payload["target_version"] = args.target_version
                if args.expected_version is not None:
                    payload["expected_version"] = args.expected_version
                if args.note:
                    payload["note"] = args.note
                output = coord.rollback_ban(payload)
        elif args.command == "eval":
            eval_path = args.input or (coord.project_root / "sample_data" / "fry_eval_cases.json")
            payload = _read_json_file(eval_path)
            if args.k is not None:
                payload["k"] = args.k
            output = coord.evaluate_recall(payload)
        elif args.command == "eval-paired":
            if args.list:
                output = coord.list_paired_reports()
            elif args.report_id:
                output = coord.get_paired_report(args.report_id)
            else:
                paired_path = args.input or (coord.project_root / "sample_data" / "paired_eval_cases.json")
                payload = _read_json_file(paired_path)
                if args.k is not None:
                    payload["k"] = args.k
                if args.publish_mode is not None:
                    payload["publish_mode"] = args.publish_mode
                if args.run_id is not None:
                    payload["run_id"] = args.run_id
                if args.note:
                    payload["note"] = args.note
                if args.interrupt_after is not None:
                    payload["interrupt_after"] = args.interrupt_after
                output = coord.run_paired_eval(payload)
        else:
            parser.error(f"Unknown command: {args.command}")
            return 2
    except (
        IntakeValidationError,
        StaleEditionConflictError,
        EditionNotFoundError,
        FinalizationBlockedError,
        CheckpointInputMismatchError,
        PairedReportNotFoundError,
        ValueError,
    ) as exc:
        print(json.dumps({"error": type(exc).__name__, "message": str(exc)}, ensure_ascii=False, indent=2), file=sys.stderr)
        return 1

    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
