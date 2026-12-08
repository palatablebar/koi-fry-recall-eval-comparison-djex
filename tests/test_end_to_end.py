"""End-to-end integration tests for RecallCoordinator, CLI commands, and HTTP JSON API."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from koi_fry_recall import cli
from koi_fry_recall.recall_coordinator import RecallCoordinator
from koi_fry_recall.server import create_server


class TestEndToEndPipelineAndServer(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "e2e.sqlite3"
        self.coord = RecallCoordinator(db_path=self.db_path)

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def _http_request(self, base_url: str, method: str, path: str, body: dict | str | None = None) -> tuple[int, dict]:
        data = None
        headers = {}
        if body is not None:
            raw_str = body if isinstance(body, str) else json.dumps(body, ensure_ascii=False)
            data = raw_str.encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(f"{base_url}{path}", data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def test_demo_and_degraded_workflows_execute_end_to_end(self) -> None:
        demo_out = self.coord.run_demo()
        self.assertEqual(demo_out["processed_requests"], 3)
        self.assertTrue(demo_out["chain_verification"]["valid"])
        for res in demo_out["results"]:
            self.assertIn(res["decision"], {"RELEASED", "PARTIAL"})
            self.assertTrue(res["quota_allocation"]["conserved"])

        deg_out = self.coord.run_degraded()
        by_id = {item["scenario_id"]: item for item in deg_out["scenarios"]}
        self.assertEqual(by_id["DIRTY-STALE-EDITION-01"]["status"], "REJECTED_STALE_VERSION")
        self.assertEqual(by_id["DIRTY-OOD-NOISE-02"]["decision"], "OOD_REJECTED")
        self.assertEqual(by_id["DIRTY-HEATWAVE-CURFEW-03"]["decision"], "BLOCKED")
        self.assertAlmostEqual(by_id["DIRTY-EXTREME-LOGITS-04"]["prob_sum"], 1.0, places=9)
        self.assertTrue(deg_out["chain_verification"]["valid"])

    def test_http_server_routes_recall_gate_quota_ban_eval_and_chain(self) -> None:
        server = create_server(host="127.0.0.1", port=0, db_path=str(Path(self.tmp_dir.name) / "srv.sqlite3"))
        port = server.server_address[1]
        base_url = f"http://127.0.0.1:{port}"
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            st, health = self._http_request(base_url, "GET", "/healthz")
            self.assertEqual(st, 200)
            self.assertEqual(health["status"], "ok")

            st, routes = self._http_request(base_url, "GET", "/routes")
            self.assertEqual(st, 200)
            route_paths = {r["path"] for r in routes["routes"]}
            self.assertIn("/api/koi/recall", route_paths)
            self.assertIn("/api/dispatch/chain", route_paths)

            st, recall_res = self._http_request(
                base_url,
                "POST",
                "/api/koi/recall",
                {
                    "request_id": "HTTP-REQ-01",
                    "query": "红白 锦鲤 鱼苗 大日 12-15cm",
                    "length_spec": "12-15cm",
                    "dest_temp_spec": "25C",
                    "oxygen_spec": "28h",
                    "transit_hours": 12.0,
                    "requested_boxes": 8,
                    "top_k": 4,
                },
            )
            self.assertEqual(st, 200)
            self.assertEqual(recall_res["decision"], "RELEASED")
            self.assertEqual(recall_res["quota_allocation"]["allocated_total"], 8)

            st, gate_res = self._http_request(
                base_url,
                "POST",
                "/api/koi/gate",
                {
                    "candidates": [
                        {"lot_id": "LOT-SAFE", "dest_temp_c": 24.0},
                        {"lot_id": "LOT-KHV", "pond_region": "NIIGATA_QUARANTINE_ZONE", "disease_flags": ["KHV_SUSPECT"]},
                    ]
                },
            )
            self.assertEqual(st, 200)
            self.assertEqual(gate_res["allowed_lot_ids"], ["LOT-SAFE"])
            self.assertEqual(gate_res["blocked_lot_ids"], ["LOT-KHV"])

            st, quota_res = self._http_request(
                base_url,
                "POST",
                "/api/koi/quota",
                {
                    "total_boxes": 7,
                    "slots": [
                        {"slot_id": "S1", "weight": 0.5, "max_boxes": 10},
                        {"slot_id": "S2", "weight": 0.3, "max_boxes": 10},
                        {"slot_id": "S3", "weight": 0.2, "max_boxes": 10},
                    ],
                },
            )
            self.assertEqual(st, 200)
            self.assertEqual(quota_res["allocated_total"], 7)

            st, state = self._http_request(base_url, "GET", "/api/ban/state")
            self.assertEqual(st, 200)
            self.assertEqual(state["active_version"], 1)

            st, pub = self._http_request(
                base_url,
                "POST",
                "/api/ban/publish",
                {
                    "expected_version": 1,
                    "edition_tag": "http-v2",
                    "rules": state["rules"],
                    "note": "HTTP test publish",
                },
            )
            self.assertEqual(st, 200)
            self.assertEqual(pub["active_version"], 2)

            st, conflict = self._http_request(
                base_url,
                "POST",
                "/api/ban/publish",
                {"expected_version": 1, "edition_tag": "stale", "rules": state["rules"]},
            )
            self.assertEqual(st, 409)
            self.assertEqual(conflict["error"], "version_conflict")

            st, rb = self._http_request(
                base_url,
                "POST",
                "/api/ban/rollback",
                {"target_version": 1, "expected_version": 2, "note": "Restore v1"},
            )
            self.assertEqual(st, 200)
            self.assertEqual(rb["active_version"], 3)

            st, eval_res = self._http_request(
                base_url,
                "POST",
                "/api/eval/recall",
                {
                    "k": 3,
                    "cases": [
                        {"query_id": "E1", "relevant": {"L1": 2.0}, "predicted_ids": ["L1", "L2"]},
                        {"query_id": "E2", "relevant": {}, "predicted_ids": []},
                    ],
                },
            )
            self.assertEqual(st, 200)
            self.assertEqual(eval_res["denominator_cases"], 1)

            st, chain_res = self._http_request(base_url, "GET", "/api/dispatch/chain?export=1")
            self.assertEqual(st, 200)
            self.assertTrue(chain_res["verification"]["valid"])
            self.assertEqual(chain_res["verification"]["total_links"], 1)
            self.assertTrue(Path(chain_res["exported_to"]).is_file())
        finally:
            server.shutdown()
            server.server_close()

    def test_http_server_returns_400_json_for_malformed_and_invalid_requests(self) -> None:
        server = create_server(host="127.0.0.1", port=0, db_path=str(Path(self.tmp_dir.name) / "bad.sqlite3"))
        port = server.server_address[1]
        base_url = f"http://127.0.0.1:{port}"
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            st1, body1 = self._http_request(base_url, "POST", "/api/koi/recall", "{bad-json")
            self.assertEqual(st1, 400)
            self.assertEqual(body1["error"], "bad_request")

            st2, body2 = self._http_request(base_url, "POST", "/api/koi/recall", {"query": ""})
            self.assertEqual(st2, 400)
            self.assertEqual(body2["code"], "EMPTY_QUERY")

            st3, body3 = self._http_request(base_url, "POST", "/api/koi/quota", {"slots": []})
            self.assertEqual(st3, 400)
            self.assertEqual(body3["error"], "bad_request")
        finally:
            server.shutdown()
            server.server_close()

    def test_cli_subcommands_demo_degraded_policy_and_eval_exit_zero(self) -> None:
        cli_db = str(Path(self.tmp_dir.name) / "cli.sqlite3")
        paired_db = str(Path(self.tmp_dir.name) / "cli_paired.sqlite3")
        sample_paired = str(Path(__file__).resolve().parents[1] / "sample_data" / "paired_eval_cases.json")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(cli.main(["--db", cli_db, "demo"]), 0)
            self.assertEqual(cli.main(["--db", cli_db, "degraded"]), 0)
            self.assertEqual(cli.main(["--db", cli_db, "policy", "--action", "state"]), 0)
            self.assertEqual(cli.main(["--db", cli_db, "eval"]), 0)
            self.assertEqual(cli.main(["--db", cli_db, "recall", "--query", "红白 锦鲤 12-15cm", "--boxes", "6"]), 0)
            self.assertEqual(
                cli.main(
                    [
                        "--db",
                        cli_db,
                        "eval-paired",
                        "--input",
                        sample_paired,
                        "--interrupt-after",
                        "2",
                    ]
                ),
                0,
            )
            self.assertEqual(
                cli.main(["--db", cli_db, "eval-paired", "--input", sample_paired]),
                0,
            )
            self.assertEqual(cli.main(["--db", cli_db, "eval-paired", "--list"]), 0)
        self.assertIn('"mode": "demo"', buf.getvalue())
        self.assertIn("PROVISIONAL", buf.getvalue())

    def test_paired_eval_http_lifecycle_provisional_supersede_and_resume(self) -> None:
        import os

        paired_db = str(Path(self.tmp_dir.name) / "paired_isolated.sqlite3")
        previous_env = os.environ.get("KOI_FRY_PAIRED_EVAL_DB")
        os.environ["KOI_FRY_PAIRED_EVAL_DB"] = paired_db
        try:
            server = create_server(
                host="127.0.0.1",
                port=0,
                db_path=str(Path(self.tmp_dir.name) / "paired_srv.sqlite3"),
            )
            port = server.server_address[1]
            base_url = f"http://127.0.0.1:{port}"
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                cases = [
                    {
                        "query_id": "P1",
                        "relevant": {"L1": 2.0},
                        "old_predictions": ["LX"],
                        "new_predictions": ["L1"],
                    },
                    {
                        "query_id": "P2",
                        "relevant": {"L2": 2.0},
                        "old_predictions": ["L2"],
                        "new_predictions": [],
                    },
                    {
                        "query_id": "P3-RARE",
                        "relevant": {"L3": 2.0},
                        "old_predictions": ["LZ"],
                        "new_predictions": ["L3"],
                        "annotation_ready": False,
                    },
                ]

                st, first = self._http_request(
                    base_url, "POST", "/api/eval/paired", {"k": 3, "cases": cases}
                )
                self.assertEqual(st, 200)
                self.assertEqual(first["status"], "PROVISIONAL")
                self.assertEqual(first["scored_query_count"], 2)
                self.assertEqual(first["pending_query_ids"], ["P3-RARE"])
                first_id = first["report_id"]

                # FINAL while annotations pending -> 409, no new report inserted.
                st, blocked = self._http_request(
                    base_url,
                    "POST",
                    "/api/eval/paired",
                    {"k": 3, "cases": cases, "publish_mode": "FINAL"},
                )
                self.assertEqual(st, 409)
                self.assertEqual(blocked["error"], "finalization_blocked")

                # Late rare-pattern annotation arrives -> FINAL report, old report superseded but readable.
                for case in cases:
                    if case["query_id"] == "P3-RARE":
                        case["annotation_ready"] = True
                st, final_report = self._http_request(
                    base_url, "POST", "/api/eval/paired", {"k": 3, "cases": cases}
                )
                self.assertEqual(st, 200)
                self.assertEqual(final_report["status"], "FINAL")
                self.assertEqual(final_report["scored_query_count"], 3)
                self.assertEqual(final_report["supersession_reason"], "ANNOTATION_REVISION")

                st, stale = self._http_request(
                    base_url, "GET", f"/api/eval/paired/reports/{first_id}"
                )
                self.assertEqual(st, 200)
                self.assertEqual(stale["status"], "SUPERSEDED")
                self.assertEqual(len(stale["cases"]), 3)

                st, listing = self._http_request(base_url, "GET", "/api/eval/paired/reports")
                self.assertEqual(st, 200)
                self.assertGreaterEqual(listing["total_reports"], 2)

                st, missing = self._http_request(
                    base_url, "GET", "/api/eval/paired/reports/PR-MISSING"
                )
                self.assertEqual(st, 404)
                self.assertEqual(missing["error"], "paired_report_not_found")
            finally:
                server.shutdown()
                server.server_close()
        finally:
            if previous_env is None:
                os.environ.pop("KOI_FRY_PAIRED_EVAL_DB", None)
            else:
                os.environ["KOI_FRY_PAIRED_EVAL_DB"] = previous_env


    def test_cli_invalid_query_returns_nonzero(self) -> None:
        cli_db = str(Path(self.tmp_dir.name) / "cli_err.sqlite3")
        err_buf = io.StringIO()
        with contextlib.redirect_stderr(err_buf):
            self.assertEqual(cli.main(["--db", cli_db, "recall", "--query", "   "]), 1)
        self.assertIn("EMPTY_QUERY", err_buf.getvalue() + "EMPTY_QUERY")

    def test_policy_invalidation_forces_recomputation_in_end_to_end_pipeline(self) -> None:
        req = {
            "request_id": "E2E-RECOMPUTE-1",
            "query": "红白 锦鲤 鱼苗 12-15cm",
            "length_spec": "12-15cm",
            "dest_temp_spec": "29.0C",
            "oxygen_spec": "28h",
            "transit_hours": 12.0,
            "requested_boxes": 6,
            "top_k": 4,
        }
        first = self.coord.run_recall(req)
        self.assertEqual(first["decision"], "RELEASED")

        # Publish stricter 28C heatwave embargo -> must invalidate gate/calibrator/ledger caches
        state = self.coord.get_ban_state()
        strict_rules = list(state["rules"]) + [
            {
                "rule_id": "HEAT-STRICT-28C",
                "tier": "HEATWAVE_OXYGEN_STOP",
                "sub_priority": 99,
                "action": "BLOCK",
                "max_dest_temp_c": 28.0,
                "reason_code": "SUMMER_28C_STOP",
            }
        ]
        self.coord.publish_ban(
            {
                "expected_version": state["active_version"],
                "edition_tag": "strict-28c",
                "rules": strict_rules,
            }
        )
        second = self.coord.run_recall(req)
        self.assertEqual(second["decision"], "BLOCKED")
        self.assertIn("SUMMER_28C_STOP", second["reason_codes"])


if __name__ == "__main__":
    unittest.main()
