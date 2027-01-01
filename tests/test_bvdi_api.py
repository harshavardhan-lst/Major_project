"""Temporary databases and synthetic fixtures. Never call the real worker here."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from api_fixtures import authenticated_client, seed, sign_in
from backend.config import Settings
from backend.database import database_connection, InspectionStore
from src.bridge_inspection.pipeline import InspectionPipeline
from src.bridge_inspection.synthetic_demo import SyntheticDemoBackend
from test_bvdi import finding, photo
from test_inspection_api import synthetic_png


def synthetic_report(path, service):
    report = InspectionPipeline(SyntheticDemoBackend(), retriever=service).inspect(path)
    return replace(report, run_kind="model", inference_mode="local_cpu_validation",
                   inference_provenance="synthetic-test-only")


class ReviewTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        db = Path(temp.name) / "isolated.sqlite3"
        self.settings = Settings(database=db, knowledge_index=db.parent / "missing",
                                 inference_mode="local_cpu_validation")
        self.enterContext(patch("backend.local_cpu.LocalCPU.warmup"))
        self.inspect = self.enterContext(patch("backend.local_cpu.LocalCPU.inspect", side_effect=synthetic_report))
        self.seg = self.enterContext(patch("backend.segmentation.diagnose", return_value={"union_pixels": 100}))

    def create(self, c):
        reports = []
        for width in (70, 80):
            reply = c.post("/api/inspections", files={"file": ("test.png", synthetic_png(width))})
            self.assertEqual(reply.status_code, 201, reply.text)
            reports.append(reply.json()["report"])
        a,b = [r["inspection_id"] for r in reports]
        body = dict(photos=[photo(finding(3,2,damage="spalling")) | {"inspection_id":a},
                            photo(finding(1,1,damage="spalling")) | {"inspection_id":b}],
                    comparable=True, confirmed=True, save=True)
        return reports, body, dict(first_id=a, second_id=b)

    def test_review_is_append_only_and_scoped_after_restart(self):
        with authenticated_client(self.settings) as c:
            reports,body,keys = self.create(c)
            url = "/api/inspections/" + keys["first_id"]
            self.assertEqual(c.get(url + "/diagnostics").json()["diagnostic"]["union_pixels"], 100)
            self.assertEqual(c.post("/api/bvdi",json=body,headers={"X-CSRF-Token":"bad"}).status_code,403)
            self.assertEqual(c.post("/api/bvdi",json=body | {"confirmed":False}).status_code,422)
            self.assertEqual(c.post("/api/bvdi",json=body | {"reviewer":"other"}).status_code,422)
            draft = c.post("/api/bvdi",json=body | {"confirmed":False,"save":False}).json()
            self.assertEqual(draft["priority"], "INSUFFICIENT")
            self.assertIsNone(c.get("/api/bvdi",params=keys).json())
            answer = c.post("/api/bvdi",json=body).json()
            self.assertEqual(answer["priority"], "A_FIRST", answer)
            self.assertTrue(answer["reviewer"] and answer["reviewed_at"])
            self.assertEqual(c.get(url).json()["report"],reports[0])
            with database_connection(self.settings.database) as db:
                db.execute("UPDATE bvdi_diagnostics SET payload=?", ('{"union_pixels": 999}',))
            self.assertEqual(c.post("/api/bvdi",json=body).json()["priority"], "A_FIRST")
            self.assertEqual(c.post("/api/bvdi",json=body | {"photos":body["photos"][::-1],"save":False}).json()["priority"], "B_FIRST")
            self.assertEqual(self.inspect.call_count,2)
            self.assertEqual(self.seg.call_count,2)
        with authenticated_client(self.settings, authenticated=False) as c:
            self.assertEqual(c.get("/api/bvdi",params=keys).status_code,401)
            sign_in(c)
            self.assertEqual(c.get("/api/bvdi",params=keys).json()["priority"],"A_FIRST")
            with database_connection(self.settings.database) as db:
                self.assertEqual(db.execute("SELECT COUNT(*) FROM bvdi_reviews").fetchone()[0],2)
            seed(c.app.state.auth,"other@example.test")
            sign_in(c,"other@example.test")
            self.assertEqual(c.get(url+"/diagnostics").status_code,404)
            self.assertEqual(c.get("/api/bvdi",params=keys).status_code,404)
            self.assertEqual(c.post("/api/bvdi",json=body).status_code,404)

    def test_missing_segmentation_and_omitted_suggestion(self):
        self.seg.side_effect = MemoryError("private detail")
        with authenticated_client(self.settings) as c:
            _,body,keys = self.create(c)
            response = c.get("/api/inspections/"+keys["first_id"]+"/diagnostics")
            self.assertIsNone(response.json()["diagnostic"])
            self.assertNotIn("private detail",response.text)
            body["photos"][0]["findings"] = [finding()]
            self.assertEqual(c.post("/api/bvdi",json=body).json()["priority"],"INSUFFICIENT")
            body["photos"][1] = body["photos"][0]
            self.assertEqual(c.post("/api/bvdi",json=body).status_code,422)

    def test_existing_database_backed_up_before_extension_once(self):
        db = self.settings.database
        InspectionStore(db)
        for _ in range(2):
            with authenticated_client(self.settings,authenticated=False):
                pass
        backup, = db.parent.glob("*.before-bvdi-*.sqlite3")
        with database_connection(backup) as conn:
            self.assertIsNone(conn.execute("SELECT 1 FROM sqlite_master WHERE name='bvdi_reviews'").fetchone())

    def test_progress_rejects_ambiguous_or_invalid_upload_keys(self):
        with authenticated_client(self.settings) as c:
            owner = c.get("/api/auth/me").json()["user"]["user_id"]
            c.app.state.inspections.progress[(owner, "first")] = {"stage": "Preparing image"}
            for keys in [("first", "second"), ("bad key",), ("x" * 129,)]:
                with self.subTest(keys=keys):
                    reply = c.get("/api/inspection-progress",
                                  headers=[("Idempotency-Key", key) for key in keys])
                    self.assertEqual(reply.status_code, 422, reply.text)
                    self.assertEqual(reply.json()["error"]["code"], "invalid_idempotency_key")

    def test_progress_keys_are_owner_scoped(self):
        with authenticated_client(self.settings) as c:
            user = c.get("/api/auth/me").json()["user"]["user_id"]
            c.app.state.inspections.progress[(user, "local-key")] = {"stage": "Checking visible evidence"}
            headers = {"Idempotency-Key": "local-key"}
            self.assertEqual(c.get("/api/inspection-progress", headers=headers).json()["stage"],
                             "Checking visible evidence")
            seed(c.app.state.auth, "another@example.test")
            sign_in(c, "another@example.test")
            self.assertIsNone(c.get("/api/inspection-progress", headers=headers).json()["stage"])

    def test_paging_stop_clears_progress_and_retry_saves_once(self):
        from backend.progress import stage

        def fail(path, service):
            stage("Waiting for Windows memory activity to settle")
            raise MemoryError("Windows hard-page I/O recovery deadline expired. private-worker-path")

        self.inspect.side_effect = fail
        with authenticated_client(self.settings) as c:
            headers = {"Idempotency-Key": "paging-test"}
            files = {"file": ("photo.png", synthetic_png())}
            failed = c.post("/api/inspections", headers=headers, files=files)
            self.assertEqual(failed.status_code, 503)
            self.assertEqual(failed.json()["error"]["code"], "inference_unavailable")
            self.assertIn("paging", failed.text)
            self.assertNotIn("private-worker-path", failed.text)
            self.assertEqual(c.get("/api/inspections").json()["total"], 0)
            self.assertIsNone(c.get("/api/inspection-progress", headers=headers).json()["stage"])
            requests = c.app.state.inspections
            self.assertEqual(requests.admitted, 0)
            self.assertFalse(requests.active_keys)
            self.assertFalse(requests.slots.locked())
            self.inspect.side_effect = synthetic_report
            saved = c.post("/api/inspections", headers=headers, files=files)
            replay = c.post("/api/inspections", headers=headers, files=files)
            self.assertEqual((saved.status_code, replay.status_code), (201, 200))
            self.assertEqual(saved.json()["report"], replay.json()["report"])
            self.assertEqual(self.inspect.call_count, 2)
            self.assertEqual(c.get("/api/inspections").json()["total"], 1)

    def test_wait_for_io_respects_existing_guard(self):
        from backend.local_cpu import InspectionJob
        server = Mock()
        busy = dict(page_reads_per_sec=60, page_writes_per_sec=0)
        server.measurements = {"memory_samples": [busy]}
        server.sample.side_effect = [busy, MemoryError("guard")]
        with patch("backend.local_cpu.sleep"), self.assertRaises(MemoryError):
            InspectionJob.wait_for_io(server)
        self.assertEqual(server.sample.call_count, 2)
