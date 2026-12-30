import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
import logging
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from threading import Barrier, Event
from time import monotonic, sleep
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from uuid import UUID

import httpx

from backend.config import Settings
from backend.database import SCHEMA, InspectionStore, database_connection
from backend.admin_cli import backup_database
from backend.service import ApiError, InspectionService
from src.bridge_inspection.retrieval.vector import EmbeddingMemoryError, MiniLMEmbedder
from test_inspection_api import synthetic_png
from api_fixtures import authenticated_client


class ReliabilityTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.settings = Settings(database=root / "temp.sqlite3", knowledge_index=root / "no-index")

    def client(self, *, authenticated=True, **settings):
        return authenticated_client(self.settings.model_copy(update=settings), authenticated=authenticated)

    @staticmethod
    def post(client, key=None, data=None, filename="fixture.png"):
        return client.post("/api/inspections", files={"file": (filename, data or synthetic_png())},
                           headers={"Idempotency-Key": key} if key else None)

    def test_retrieval_failure_is_scoped_to_one_photo(self):
        from unittest.mock import Mock
        from src.bridge_inspection.retrieval.references import RetrievalResult
        ok = RetrievalResult("no_matches", "No matching protocol.")
        for failure in (RetrievalResult("unavailable", "Query failed."), OSError("private-index-path")):
            service = Mock()
            service.knowledge.status = "ready"
            service.knowledge.model_copy.return_value.status = "degraded"
            service.retriever.retrieve.side_effect = [failure, ok]
            first = InspectionService.retrieve(service, None, None)
            self.assertEqual(first.status, "unavailable")
            self.assertNotIn("private-index-path", first.explanation)
            self.assertIs(InspectionService.retrieve(service, None, None), ok)

    def wait(self, predicate):
        deadline = monotonic() + 3
        while monotonic() < deadline:
            if predicate():
                return
            sleep(0.01)
        self.fail("Timed out waiting for the test state.")

    def index(self, warmup):
        return SimpleNamespace(metadata={
            "embedding_model": MiniLMEmbedder.identity, "source_count": 1, "record_count": 1,
            "categories": ["guideline"], "dimension": 384,
        }, warmup=warmup, search=lambda *_: [])

    def test_readiness_remains_responsive_and_concurrent_warmup_runs_once(self):
        entered, release = Event(), Event()

        def start(_):
            entered.set()
            release.wait(4)

        warmup = Mock(side_effect=start)
        with patch("backend.service.open_index", return_value=self.index(warmup)) as opened, self.client() as client:
            with ThreadPoolExecutor() as workers:
                try:
                    self.assertTrue(entered.wait(3))
                    for _ in range(3):
                        workers.submit(client.app.state.service.warmup)
                    self.assertEqual(client.get("/api/health").status_code, 200)
                    ready = client.get("/api/ready")
                    self.assertEqual(ready.status_code, 503)
                    self.assertEqual(ready.json()["knowledge"], "initializing")
                    info = client.get("/api/system/info").json()
                    self.assertEqual(info["knowledge"]["index_state"], "ready")
                    self.assertEqual(info["knowledge"]["embedding_state"], "initializing")
                    self.assertEqual(self.post(client).json()["error"]["code"], "services_initializing")
                finally:
                    release.set()
            self.wait(lambda: client.get("/api/ready").status_code == 200)
            self.assertEqual(client.get("/api/ready").json()["status"], "ready")
            self.assertEqual(self.post(client).json()["report"]["reference_status"], "no_matches")
            warmup.assert_called_once()
            opened.assert_called_once()

    def test_failed_warmup_is_reported_and_no_inspection_tries_to_reload(self):
        warmup = Mock(side_effect=EmbeddingMemoryError("guard"))
        with patch("backend.service.open_index", return_value=self.index(warmup)), self.client() as client:
            self.wait(lambda: client.get("/api/ready").status_code == 200)
            data = client.get("/api/system/info").json()
            self.assertEqual(data["readiness"]["status"], "degraded")
            self.assertEqual(data["knowledge"]["embedding_state"], "failed")
            self.assertIn("2 GiB", data["knowledge"]["explanation"])
            for _ in range(2):
                report = self.post(client).json()["report"]
                self.assertEqual(report["reference_status"], "unavailable")
                self.assertEqual(report["retrieved_engineering_references"], [])
                self.assertTrue(any("retrieval was unavailable" in item for item in report["limitations"]))
            warmup.assert_called_once()

    def test_missing_index_skips_encode_and_database_failure_keeps_liveness(self):
        with patch.object(MiniLMEmbedder, "encode") as encode, self.client() as client:
            self.assertEqual(client.get("/api/ready").json()["status"], "degraded")
            self.assertEqual(client.get("/api/knowledge/status").json()["embedding_state"], "not_initialized")
            self.assertEqual(self.post(client).status_code, 201)
            encode.assert_not_called()
        with self.client(database=self.settings.database.parent, authenticated=False) as client:
            self.assertEqual(client.get("/api/health").status_code, 200)
            self.assertEqual(client.app.state.service.readiness.database, "failed")
            self.assertEqual(self.post(client).json()["error"]["code"], "session_required")

    def test_conflicting_idempotency_headers_cannot_bind_either_key(self):
        with self.client() as client:
            reply = client.post("/api/inspections", files={"file": ("fixture.png", synthetic_png())},
                                headers=[("Idempotency-Key", "first"), ("Idempotency-Key", "second")])
            self.assertEqual(reply.status_code, 422)
            self.assertEqual(reply.json()["error"]["code"], "invalid_idempotency_key")
            for key in ("first", "second"):
                self.assertEqual(self.post(client, key, filename="other.png").status_code, 201)

    def test_corrupt_png_data_checksum_rejected_before_key_claim(self):
        damaged = bytearray(synthetic_png())
        chunk = damaged.index(b"IDAT")
        length = int.from_bytes(damaged[chunk - 4:chunk], "big")
        damaged[chunk + 4 + length] ^= 1  # Only the CRC changes. Pixels still decode.
        with self.client() as client:
            reply = self.post(client, "png-retry", bytes(damaged))
            self.assertEqual(reply.status_code, 422)
            self.assertEqual(reply.json()["error"]["code"], "invalid_image")
            self.assertEqual(self.post(client, "png-retry").status_code, 201)

    def test_drain_exception_releases_admission_and_allows_saved_replay(self):
        with self.client(inspection_queue=0) as client:
            requests = client.app.state.inspections
            remote = Mock()
            remote.status.return_value.model = "ready"
            remote.wait_for_drain.side_effect = RuntimeError("private drain detail")
            try:
                with patch.object(InspectionService, "remote_gpu", remote):
                    reply = self.post(client, "drain-retry")
            finally:
                self.assertEqual((requests.admitted, requests.active_keys, requests.slots.locked()),
                                 (0, {}, False))
            self.assertEqual(reply.status_code, 201)
            self.assertNotIn("private drain detail", reply.text)
            replay = self.post(client, "drain-retry")
            self.assertEqual(replay.status_code, 200)
            self.assertEqual(replay.headers["Idempotency-Replayed"], "true")
            self.assertEqual(replay.json(), reply.json())

    def test_hosted_reports_for_renamed_identical_uploads_cannot_be_compared(self):
        from src.bridge_inspection.vision.models import ModelSpec

        backend = SimpleNamespace(
            model_spec=ModelSpec("fixture/hosted", "fixture"), run_kind="model",
            inference_mode="hosted_cuda", warmup=lambda: None, close=lambda: None,
            generate=lambda *args, **kwargs: "Uncertain",
        )
        with patch("src.bridge_inspection.vision.qwen.CachedQwenBackend", return_value=backend), \
                self.client(inference_mode="hosted_cuda") as client:
            self.wait(lambda: client.get("/api/ready").status_code == 200)
            data = synthetic_png()
            ids = []
            for name in ("first.png", "renamed.png"):
                response = self.post(client, data=data, filename=name)
                self.assertEqual(response.status_code, 201, response.text)
                ids.append(response.json()["report"]["inspection_id"])
            self.assertNotEqual(*ids)
            reply = client.get("/api/inspections/compare", params={"first_id": ids[0], "second_id": ids[1]})
            self.assertEqual(reply.status_code, 422)
            self.assertEqual(reply.json()["error"]["code"], "duplicate_image")

    def test_idempotency_persists_across_restarts_and_rejects_changed_bytes(self):
        with self.client() as client:
            original = self.post(client, "retry-1")
            self.assertEqual(original.status_code, 201)
            self.assertEqual(self.post(client, "bad key").status_code, 422)
            path = "/api/inspections/" + original.json()["report"]["inspection_id"]
            client.patch(path + "/review", json={"status": "reviewed"})
        with self.client() as client:
            replay = self.post(client, "retry-1")
            self.assertEqual(replay.status_code, 200)
            self.assertEqual(replay.headers["idempotency-replayed"], "true")
            self.assertEqual(replay.json()["report"], original.json()["report"])
            self.assertEqual(replay.json()["review"]["status"], "reviewed")
            changed = self.post(client, "retry-1", data=synthetic_png(81))
            self.assertEqual(changed.status_code, 409)
            self.assertEqual(changed.json()["error"]["code"], "idempotency_conflict")
            self.assertEqual(client.get("/api/inspections").json()["total"], 1)

    def test_failed_inspection_keeps_key_bound_to_its_validated_upload(self):
        failed = ApiError(503, "inference_unavailable", "Temporary test failure.")
        with self.client() as client, patch("backend.service.InspectionPipeline.inspect", side_effect=failed):
            self.assertEqual(self.post(client, "failed-then-retry").status_code, 503)
            self.assertEqual(client.get("/api/inspections").json()["total"], 0)
        with self.client() as client:
            self.assertEqual(self.post(client, "failed-then-retry", data=synthetic_png(81)).status_code, 409)
            self.assertEqual(self.post(client, "failed-then-retry").status_code, 201)

    def test_concurrent_work_is_bounded_and_queue_can_expire(self):
        entered, release = Event(), Event()
        inspect = InspectionService.inspect

        def slow(instance, filename, data, request):
            if filename == "first.png":
                entered.set()
                release.wait(4)
            return inspect(instance, filename, data, request)

        with patch.object(InspectionService, "inspect", slow), self.client(inspection_queue=2, queue_timeout_seconds=0.6) as client:
            with ThreadPoolExecutor() as workers:
                first = workers.submit(self.post, client, "active", None, "first.png")
                try:
                    self.assertTrue(entered.wait(3))
                    for data, code in ((None, "inspection_in_progress"), (synthetic_png(81), "idempotency_conflict")):
                        duplicate = self.post(client, "active", data, "first.png")
                        self.assertEqual(duplicate.json()["error"]["code"], code)
                    second = workers.submit(self.post, client, "queued")
                    third = workers.submit(self.post, client, "also-queued")
                    self.wait(lambda: client.app.state.inspections.admitted == 3)
                    overloaded = self.post(client)
                    self.assertEqual(overloaded.json()["error"]["code"], "inspection_overloaded")
                    self.assertEqual(overloaded.headers["retry-after"], "2")
                    self.assertEqual(client.get("/api/ready").status_code, 200)
                    for queued in (second, third):
                        self.assertEqual(queued.result(3).json()["error"]["code"], "inspection_queue_timeout")
                finally:
                    release.set()
                self.assertEqual(first.result(3).status_code, 201)
                independent = [workers.submit(self.post, client, f"key-{i}") for i in range(2)]
                saved = [trial.result(3).json()["report"]["inspection_id"] for trial in independent]
                self.assertEqual(len(set(saved)), 2)
            self.assertEqual(client.get("/api/inspections").json()["total"], 3)

    def test_deadline_keeps_active_slot_until_the_result_is_committed(self):
        entered, release = Event(), Event()
        inspect = InspectionService.inspect

        def slow(instance, filename, data, request):
            entered.set()
            release.wait(4)
            return inspect(instance, filename, data, request)

        with self.client(inspection_queue=0, inspection_timeout_seconds=0.25) as client:
            with patch.object(InspectionService, "inspect", slow):
                try:
                    response = self.post(client, "timeout")
                    self.assertTrue(entered.is_set())
                    self.assertEqual(response.status_code, 504)
                    self.assertEqual(response.json()["error"]["code"], "inspection_timeout")
                    self.assertEqual(self.post(client, "timeout").json()["error"]["code"], "inspection_overloaded")
                    self.assertEqual(client.get("/api/inspections").json()["total"], 0)
                finally:
                    release.set()
                self.wait(lambda: client.app.state.inspections.admitted == 0)
            self.assertEqual(self.post(client, "timeout").status_code, 200)
            self.assertEqual(client.get("/api/inspections").json()["total"], 1)

    def test_two_synthetic_workers_persist_distinct_inspections(self):
        simultaneous = Barrier(2)
        inspect = InspectionService.inspect

        def run(instance, filename, data, request):
            simultaneous.wait(timeout=3)
            return inspect(instance, filename, data, request)

        with self.client(inspection_workers=2, inspection_queue=0) as client:
            with patch.object(InspectionService, "inspect", run), ThreadPoolExecutor() as workers:
                trials = [workers.submit(self.post, client, f"parallel-{i}") for i in range(2)]
                responses = [trial.result(5) for trial in trials]
            self.assertTrue(all(response.status_code == 201 for response in responses))
            ids = {response.json()["report"]["inspection_id"] for response in responses}
            self.assertEqual(len(ids), 2)
            self.assertEqual(client.get("/api/inspections").json()["total"], 2)

    def test_four_concurrent_writes_use_wal_timeout_and_close_connections(self):
        with self.client(inspection_workers=4, inspection_queue=0) as client:
            store = client.app.state.service.store
            with store._connection() as conn:
                self.assertEqual(conn.execute("PRAGMA journal_mode").fetchone()[0], "wal")
                self.assertEqual(conn.execute("PRAGMA busy_timeout").fetchone()[0], 5000)
            with self.assertRaises(sqlite3.ProgrammingError):
                conn.execute("SELECT 1")
            with self.assertRaises(RuntimeError), store._connection() as failed:
                failed.execute("BEGIN IMMEDIATE")
                raise RuntimeError("abort test transaction")
            with self.assertRaises(sqlite3.ProgrammingError):
                failed.execute("SELECT 1")

            barrier = Barrier(4)
            save = store.save

            def concurrent_save(*args, **kwargs):
                barrier.wait(timeout=8)
                return save(*args, **kwargs)

            with patch.object(store, "save", concurrent_save), ThreadPoolExecutor(max_workers=4) as pool:
                futures = [pool.submit(self.post, client, f"write-{i}", synthetic_png(80 + i))
                           for i in range(4)]
                responses = [future.result(15) for future in futures]
            self.assertEqual([r.status_code for r in responses], [201] * 4)
            self.assertEqual(len({r.json()["report"]["inspection_id"] for r in responses}), 4)
            self.assertEqual(client.get("/api/inspections").json()["total"], 4)

    def test_asgi_disconnect_releases_queue_but_keeps_running_worker(self):
        entered, release = Event(), Event()
        inspect = InspectionService.inspect

        def slow(instance, filename, data, request):
            entered.set()
            release.wait(4)
            return inspect(instance, filename, data, request)

        async def disconnect(client):
            async def launch(key):
                cookie = client.cookies.get(client.app.state.auth.settings.cookie_name)
                wire = httpx.Request("POST", "http://127.0.0.1:8000/api/inspections",
                                     files={"file": ("fixture.png", synthetic_png())},
                                     headers={"Idempotency-Key": key, "Origin": client.headers["origin"],
                                              "X-CSRF-Token": client.headers["x-csrf-token"],
                                              "Cookie": f"bridge_session={cookie}"})
                queue = asyncio.Queue()
                queue.put_nowait({"type": "http.request", "body": wire.read(), "more_body": False})
                replies = []

                async def send(message):
                    replies.append(message)

                task = asyncio.create_task(client.app({
                    "type": "http", "method": "POST", "path": "/api/inspections", "scheme": "http",
                    "headers": [(name.lower(), value) for name, value in wire.headers.raw],
                    "query_string": b"", "root_path": "", "http_version": "1.1", "client": ("127.0.0.1", 51001),
                }, queue.get, send))
                return task, queue, replies

            running, active_queue, active_reply = await launch("cancel-running")
            self.assertTrue(await asyncio.to_thread(entered.wait, 2), active_reply)
            queued, wait_queue, wait_reply = await launch("cancel-queue")
            async with asyncio.timeout(2):
                while client.app.state.inspections.admitted < 2:
                    await asyncio.sleep(0.005)
                wait_queue.put_nowait({"type": "http.disconnect"})
                await queued
                self.assertEqual(wait_reply[0]["status"], 499)
                active_queue.put_nowait({"type": "http.disconnect"})
                await running
                self.assertEqual(active_reply[0]["status"], 499)
                self.assertEqual(client.app.state.inspections.admitted, 1)

        with self.client(inspection_queue=1) as client, patch.object(InspectionService, "inspect", slow):
            try:
                client.portal.call(disconnect, client)
            finally:
                release.set()
            self.wait(lambda: client.app.state.inspections.admitted == 0)
            self.assertEqual(self.post(client, "cancel-running").status_code, 200)
            self.assertEqual(client.get("/api/inspections").json()["total"], 1)

    def test_migration_preserves_legacy_records_and_stats_cover_every_page(self):
        with self.client() as client:
            baseline = self.post(client).json()["report"]
        # Populate a separate schema-v0 database, using only synthetic metadata.
        legacy = self.settings.database.with_name("legacy.sqlite3")
        with closing(sqlite3.connect(legacy)) as connection, connection:
            connection.executescript(SCHEMA)
            rows = []
            for i in range(1020):
                key = str(UUID(int=i + 1))
                kind, mode = ("model", "hosted_cuda") if i % 2 else ("synthetic", "synthetic")
                labels = ["spalling", "exposed_reinforcement", "spalling"] if i % 2 else ["crack"]
                report = baseline | {
                    "inspection_id": key, "run_kind": kind, "inference_mode": mode,
                    "image": baseline["image"] | {"filename": f"fixture_{i}.png"},
                    "vision": baseline["vision"] | {"observation": baseline["vision"]["observation"] | {"damage_types": labels}},
                }
                rows.append((key, report["inspected_at_utc"], mode, json.dumps(report), "original", "reviewed" if i % 2 else "pending", "note"))
            connection.executemany("INSERT INTO inspections VALUES (?, ?, ?, ?, ?, ?, ?, NULL)", rows)
        backup_database(legacy, legacy.with_name("legacy-backup.sqlite3"))
        InspectionStore(legacy, allow_legacy=True)
        with self.client(database=legacy) as client:
            engineer = client.get("/api/auth/me").json()["user"]["user_id"]
            with database_connection(legacy) as connection:
                connection.execute("UPDATE inspections SET owner_id=? WHERE owner_id IS NULL", (engineer,))
            first = client.get("/api/inspections?limit=20&run_kind=model&inference_mode=hosted_cuda&review_status=reviewed&search=exposed+reinforcement").json()
            second = client.get("/api/inspections?limit=20&offset=20&run_kind=model").json()
            self.assertEqual(first["total"], 510)
            self.assertEqual(len(first["items"]), 20)
            self.assertFalse({row["inspection_id"] for row in first["items"]} & {row["inspection_id"] for row in second["items"]})
            self.assertEqual(client.get("/api/inspections?search=fixture_1019.png").json()["total"], 1)
            self.assertEqual(client.get("/api/inspections?severity=High").json()["total"], 0)
            stats = client.get("/api/inspections/statistics").json()
            self.assertEqual((stats["total"], stats["reviewed"]), (1020, 510))
            self.assertEqual(stats["by_damage"], {"crack": 510, "exposed_reinforcement": 510, "spalling": 510})
            self.assertEqual(len(stats["recent"]), 5)
            self.assertEqual(client.get("/api/inspections/statistics?run_kind=model").json()["total"], 510)
            detail = client.get("/api/inspections/" + rows[0][0]).json()
            self.assertEqual(detail["review"]["notes"], "note")
            self.assertEqual(detail["report"], json.loads(rows[0][3]))
        with closing(sqlite3.connect(legacy)) as connection:
            self.assertEqual(connection.execute("PRAGMA user_version").fetchone()[0], 3)
            self.assertEqual(connection.execute("PRAGMA integrity_check").fetchone()[0], "ok")

    def test_correlated_logs_include_stages_and_exclude_upload_metadata(self):
        logger = "uvicorn.error.bridge"
        with patch("backend.service.open_index", return_value=self.index(lambda _: None)), self.client() as client:
            self.wait(lambda: client.get("/api/ready").status_code == 200)
            with self.assertLogs(logger, logging.INFO) as capture:
                response = self.post(client, "privatekey", filename="privatefilename.png")
                self.assertEqual(response.status_code, 201)
                self.wait(lambda: len(capture.records) >= 2)
            events = [json.loads(record.getMessage()) for record in capture.records]
            self.assertEqual({event["request_id"] for event in events}, {response.headers["x-request-id"]})
            work = next(event for event in events if event["event"] == "inspection_work")
            self.assertIn("image_preprocessing", work["stages_ms"])
            self.assertIn("database_persistence", work["stages_ms"])
            self.assertNotIn("private", " ".join(capture.output))
