"""Pure standard library HTTP JSON API server for koi_fry_recall."""

from __future__ import annotations

import argparse
import json
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from .fry_query_intake import IntakeValidationError
from .koi_wal_vault import EditionNotFoundError, StaleEditionConflictError
from .paired_recall_eval import (
    CheckpointInputMismatchError,
    FinalizationBlockedError,
    PairedReportNotFoundError,
)
from .recall_coordinator import RecallCoordinator


ROUTE_CATALOG: list[dict[str, str]] = [
    {"method": "GET", "path": "/healthz", "description": "Service readiness and active config_hash"},
    {"method": "GET", "path": "/routes", "description": "HTTP route inventory"},
    {"method": "POST", "path": "/api/koi/recall", "description": "Full multi-channel recall, gating, IPS calibration, and quota allocation"},
    {"method": "POST", "path": "/api/koi/gate", "description": "Standalone gill quarantine, heatwave, and airport curfew arbitration"},
    {"method": "POST", "path": "/api/koi/quota", "description": "Standalone Largest-Remainder pure-oxygen box quota allocation"},
    {"method": "GET", "path": "/api/ban/state", "description": "Active quarantine ban edition and version history"},
    {"method": "POST", "path": "/api/ban/publish", "description": "Optimistic-locked quarantine edition publish"},
    {"method": "POST", "path": "/api/ban/rollback", "description": "Optimistic-locked quarantine edition rollback"},
    {"method": "POST", "path": "/api/eval/recall", "description": "Recall@k, MRR, and NDCG@k evaluation with empty/negative bucketing"},
    {"method": "POST", "path": "/api/eval/paired", "description": "Old-vs-new paired ranking report with provisional/final publishing and resumable checkpoints"},
    {"method": "GET", "path": "/api/eval/paired/reports", "description": "List paired reports including superseded history"},
    {"method": "GET", "path": "/api/eval/paired/reports/{report_id}", "description": "Fetch one paired report; superseded content remains queryable"},
    {"method": "GET", "path": "/api/dispatch/chain", "description": "Verify and inspect SHA-256 hash-chained dispatch vouchers"},
]


class KoiHttpServer(ThreadingHTTPServer):
    """Threaded HTTP server holding a shared RecallCoordinator instance."""

    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], coordinator: RecallCoordinator) -> None:
        self.coordinator = coordinator
        super().__init__(server_address, KoiRequestHandler)


class KoiRequestHandler(BaseHTTPRequestHandler):
    """HTTP JSON request dispatcher returning strict 400 JSON errors on malformed requests."""

    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        """Suppress noisy stderr access logging unless explicitly enabled."""
        if os.environ.get("KOI_FRY_ACCESS_LOG") == "1":
            super().log_message(format, *args)

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json_body(self) -> dict[str, Any]:
        length_header = self.headers.get("Content-Length")
        if length_header is None:
            raise ValueError("Missing Content-Length header")
        try:
            length = int(length_header)
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header") from exc
        if length <= 0 or length > 2_097_152:
            raise ValueError("Request body must be between 1 byte and 2 MiB")
        raw_bytes = self.rfile.read(length)
        try:
            parsed = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Malformed JSON request body: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError("JSON body root must be an object")
        return parsed

    def do_GET(self) -> None:
        """Handle GET endpoints."""
        parsed = urlparse(self.path)
        path = parsed.path
        query_params = parse_qs(parsed.query)
        coord: RecallCoordinator = self.server.coordinator  # type: ignore[attr-defined]

        try:
            if path == "/healthz":
                self._send_json(HTTPStatus.OK, coord.health_snapshot())
            elif path == "/routes":
                self._send_json(HTTPStatus.OK, {"routes": ROUTE_CATALOG})
            elif path == "/api/ban/state":
                self._send_json(HTTPStatus.OK, coord.get_ban_state())
            elif path == "/api/eval/paired/reports":
                self._send_json(HTTPStatus.OK, coord.list_paired_reports())
            elif path.startswith("/api/eval/paired/reports/"):
                report_id = path.rsplit("/", 1)[-1]
                self._send_json(HTTPStatus.OK, coord.get_paired_report(report_id))
            elif path == "/api/dispatch/chain":
                export_flag = query_params.get("export", ["0"])[0] == "1"
                export_path = (
                    coord.db_path.parent / "dispatch_chain_export.json" if export_flag else None
                )
                self._send_json(HTTPStatus.OK, coord.get_dispatch_chain(export_path=export_path))
            else:
                self._send_json(
                    HTTPStatus.NOT_FOUND,
                    {"error": "not_found", "message": f"Unknown GET route: {path}"},
                )
        except PairedReportNotFoundError as exc:
            self._send_json(
                HTTPStatus.NOT_FOUND,
                {"error": "paired_report_not_found", "message": str(exc)},
            )
        except Exception as exc:
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"error": "internal_error", "message": str(exc)},
            )

    def do_POST(self) -> None:
        """Handle POST endpoints with strict 400/404/409 JSON error mapping."""
        parsed = urlparse(self.path)
        path = parsed.path
        coord: RecallCoordinator = self.server.coordinator  # type: ignore[attr-defined]

        try:
            body = self._read_json_body()
            if path == "/api/koi/recall":
                self._send_json(HTTPStatus.OK, coord.run_recall(body))
            elif path == "/api/koi/gate":
                self._send_json(HTTPStatus.OK, coord.run_gate(body))
            elif path == "/api/koi/quota":
                self._send_json(HTTPStatus.OK, coord.run_quota(body))
            elif path == "/api/ban/publish":
                self._send_json(HTTPStatus.OK, coord.publish_ban(body))
            elif path == "/api/ban/rollback":
                self._send_json(HTTPStatus.OK, coord.rollback_ban(body))
            elif path == "/api/eval/recall":
                self._send_json(HTTPStatus.OK, coord.evaluate_recall(body))
            elif path == "/api/eval/paired":
                self._send_json(HTTPStatus.OK, coord.run_paired_eval(body))
            else:
                self._send_json(
                    HTTPStatus.NOT_FOUND,
                    {"error": "not_found", "message": f"Unknown POST route: {path}"},
                )
        except IntakeValidationError as exc:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "bad_request", "code": exc.code, "message": exc.message},
            )
        except CheckpointInputMismatchError as exc:
            self._send_json(
                HTTPStatus.CONFLICT,
                {"error": "checkpoint_mismatch", "code": "INPUT_FINGERPRINT_MISMATCH", "message": str(exc)},
            )
        except (ValueError, TypeError, KeyError) as exc:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "bad_request", "code": "INVALID_REQUEST", "message": str(exc)},
            )
        except StaleEditionConflictError as exc:
            self._send_json(
                HTTPStatus.CONFLICT,
                {
                    "error": "version_conflict",
                    "expected_version": exc.expected_version,
                    "active_version": exc.active_version,
                    "message": str(exc),
                },
            )
        except FinalizationBlockedError as exc:
            self._send_json(
                HTTPStatus.CONFLICT,
                {
                    "error": "finalization_blocked",
                    "code": "PENDING_ANNOTATIONS",
                    "pending_query_ids": exc.pending_query_ids,
                    "message": str(exc),
                },
            )
        except PairedReportNotFoundError as exc:
            self._send_json(
                HTTPStatus.NOT_FOUND,
                {"error": "paired_report_not_found", "message": str(exc)},
            )
        except EditionNotFoundError as exc:
            self._send_json(
                HTTPStatus.NOT_FOUND,
                {"error": "edition_not_found", "message": str(exc)},
            )
        except Exception as exc:
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"error": "internal_error", "message": str(exc)},
            )


def create_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    db_path: str | None = None,
) -> KoiHttpServer:
    """Instantiate a ready-to-serve KoiHttpServer."""
    coordinator = RecallCoordinator(db_path=db_path)
    return KoiHttpServer((host, port), coordinator)


def main(argv: list[str] | None = None) -> int:
    """Start the HTTP API server until interrupted."""
    parser = argparse.ArgumentParser(description="Start koi_fry_recall HTTP API server")
    parser.add_argument("--host", default=os.environ.get("KOI_FRY_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("KOI_FRY_PORT", "8000")))
    parser.add_argument("--db", default=None, help="Optional SQLite WAL database path")
    args = parser.parse_args(argv)

    server = create_server(host=args.host, port=args.port, db_path=args.db)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
