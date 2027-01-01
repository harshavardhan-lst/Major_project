from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
import unittest
from unittest.mock import patch
from uuid import uuid4

from PIL import Image

from backend.config import Settings
from src.bridge_inspection.vision.inspection import VisionBackendError
from api_fixtures import authenticated_client, seed, sign_in
from backend.service import make_preview


def synthetic_png(width=80, height=40):
    output = BytesIO()
    with Image.new("RGB", (width, height), "gray") as image:
        image.save(output, format="PNG")
    return output.getvalue()


class InspectionApiTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.settings = Settings(
            database=root / "history.sqlite3", knowledge_index=root / "missing-index",
            upload_max_bytes=2048, max_image_edge=160, max_image_pixels=20000,
        )

    def client(self, *, authenticated=True, **settings):
        return authenticated_client(self.settings.model_copy(update=settings), authenticated=authenticated)

    def post(self, client, data=None, name="synthetic-test-upload.png", headers=None):
        return client.post("/api/inspections", files={"file": (name, data if data is not None else synthetic_png())}, headers=headers)

    def test_preview_resizes_orients_and_removes_metadata(self):
        original = BytesIO()
        exif = Image.Exif()
        exif[274] = 6
        exif[270] = "Private caption"
        with Image.new("RGB", (1600, 800)) as photo:
            photo.save(original, "JPEG", exif=exif)
        with Image.open(BytesIO(make_preview(original.getvalue()))) as result:
            self.assertEqual(result.size, (640, 1280))
            self.assertFalse(result.getexif())

    def test_preview_is_persistent_and_owner_only(self):
        with self.client() as client:
            service = client.app.state.service
            # Exercise atomic storage using the test fixture, without loading a model.
            save = service.store.save
            jpeg = make_preview(synthetic_png())
            with patch.object(service.store, "save", side_effect=lambda report, request:
                              save(report, request, preview=jpeg)):
                result = self.post(client).json()
            url = "/api/inspections/" + result["report"]["inspection_id"] + "/preview"
            self.assertEqual(client.get(url).content, jpeg)
            seed(client.app.state.auth, "another@example.test")
            sign_in(client, "another@example.test")
            self.assertEqual(client.get(url).status_code, 404)
        with self.client(authenticated=False) as client:
            self.assertEqual(client.get(url).status_code, 401)
            sign_in(client)
            image = client.get(url)
            self.assertEqual(image.content, jpeg)
            self.assertEqual(image.headers["content-type"], "image/jpeg")
            self.assertEqual(image.headers["cache-control"], "no-store")

    def test_health_openapi_and_missing_knowledge(self):
        with self.client() as client:
            self.assertEqual(client.get("/api/health").json(), {"status": "ok"})
            self.assertEqual(client.get("/api/system/info").json()["knowledge"]["status"], "missing")
            self.assertEqual(client.get("/api/knowledge/status").json()["record_count"], 0)
            self.assertTrue(client.get("/api/system/info").json()["synthetic"])
            self.assertIn("Swagger UI", client.get("/docs").text)
            self.assertIn("/api/inspections", client.get("/openapi.json").json()["paths"])
            preflight = client.options("/api/inspections", headers={
                "Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST",
            })
            self.assertEqual(preflight.headers["access-control-allow-origin"], "http://localhost:5173")

    def test_frontend_metadata_exposes_server_limits_and_list_labels(self):
        with self.client() as client:
            info = client.get("/api/system/info").json()
            self.assertEqual(info["upload_limits"], {"max_bytes": 2048, "max_edge": 160, "max_pixels": 20000})
            self.assertIsNone(client.get("/api/knowledge/status").json()["embedding_dimensions"])
            report = self.post(client).json()["report"]
            history = client.get("/api/inspections").json()
            self.assertEqual(history["items"][0]["damage_types"], report["vision"]["observation"]["damage_types"])

    def test_ready_knowledge_exposes_index_dimension(self):
        from types import SimpleNamespace
        from src.bridge_inspection.retrieval.vector import MiniLMEmbedder

        index = SimpleNamespace(metadata={
            "embedding_model": MiniLMEmbedder.identity, "source_count": 2, "record_count": 3,
            "categories": ["guideline"], "dimension": 384,
        }, warmup=lambda embedder: None)
        with patch("backend.service.open_index", return_value=index), self.client() as client:
            self.wait_until_ready(client)
            status = client.get("/api/knowledge/status").json()
            self.assertEqual(status["status"], "ready")
            self.assertEqual(status["embedding_dimensions"], 384)

    def test_synthetic_uploads_are_independent_and_persistent(self):
        with self.client() as client:
            first = self.post(client, name="..\\private.png")
            second = self.post(client)
            self.assertEqual(first.status_code, 201, first.text)
            self.assertEqual(second.status_code, 201, second.text)
            a, b = first.json()["report"], second.json()["report"]
            self.assertNotEqual(a["inspection_id"], b["inspection_id"])
            self.assertEqual(a["inference_provenance"], "synthetic_fixture")
            self.assertEqual(a["image"]["filename"], "synthetic_concrete_panel.png")
            self.assertEqual(a["image"]["oriented_dimensions"], [640, 360])
            self.assertTrue(any("upload was validated only" in item for item in a["limitations"]))
            self.assertEqual(client.get("/api/inspections?limit=1").json()["total"], 2)
        with self.client() as client:
            history = client.get("/api/inspections").json()
            self.assertEqual({item["inspection_id"] for item in history["items"]}, {a["inspection_id"], b["inspection_id"]})
            self.assertEqual(client.get(f"/api/inspections/{a['inspection_id']}").json()["report"], a)
            self.assertEqual(client.get(f"/api/inspections/{uuid4()}").status_code, 404)

    def test_upload_validation_enforces_body_and_image_limits(self):
        with self.client() as client:
            for data, name, status, code in (
                (b"fake", "synthetic.png", 422, "invalid_image"),
                (synthetic_png(), "synthetic.jpg", 415, "image_format_mismatch"),
                (synthetic_png(), "synthetic.gif", 415, "unsupported_image_format"),
                (b"x" * 2049, "synthetic.png", 413, "upload_too_large"),
                (b"x" * 70000, "synthetic.png", 413, "upload_too_large"),
                (synthetic_png(width=161), "synthetic.png", 413, "image_dimensions_exceeded"),
            ):
                with self.subTest(case=code):
                    response = self.post(client, data, name)
                    self.assertEqual(response.status_code, status, response.text)
                    self.assertEqual(response.json()["error"]["code"], code)
            self.assertEqual(client.get("/api/inspections").json()["total"], 0)
            duplicate = client.post("/api/inspections", files=[
                ("file", ("one.png", synthetic_png())), ("file", ("two.png", synthetic_png())),
            ])
            self.assertEqual(duplicate.status_code, 422)

    def test_pixel_cap_and_bomb_checks_reject_before_saving(self):
        with self.client() as client:
            data = synthetic_png(150, 140)  # Under each edge limit but above 20,000 pixels.
            self.assertEqual(self.post(client, data).status_code, 413)
            small = synthetic_png()
            for threshold in (2500, 1000):  # Trigger Pillow warning and error on small fixtures.
                with self.subTest(threshold=threshold), patch.object(Image, "MAX_IMAGE_PIXELS", threshold):
                    rejected = self.post(client, small)
                    self.assertEqual(rejected.status_code, 413)
                    self.assertEqual(rejected.json()["error"]["code"], "image_dimensions_exceeded")
            self.assertEqual(client.get("/api/inspections").json()["total"], 0)
            self.assertEqual(self.post(client, synthetic_png(160, 125)).status_code, 201)

    def test_engineer_review_is_separate_from_original_downloads(self):
        with self.client() as client:
            identifier = self.post(client).json()["report"]["inspection_id"]
            path = f"/api/inspections/{identifier}"
            before = client.get(f"{path}/report/json")
            self.assertIn("attachment", before.headers["content-disposition"])
            updated = client.patch(f"{path}/review", json={"status": "needs_follow_up", "notes": "Synthetic review."})
            self.assertEqual(updated.status_code, 200)
            self.assertEqual(updated.json()["status"], "needs_follow_up")
            self.assertIsNotNone(updated.json()["updated_at_utc"])
            self.assertEqual(client.patch(f"{path}/review", json={}).status_code, 422)
            self.assertEqual(client.patch(f"{path}/review", json={"notes": ""}).json()["status"], "needs_follow_up")
            markdown = client.get(f"{path}/report/markdown")
            self.assertIn("text/markdown", markdown.headers["content-type"])
            self.assertIn("SYNTHETIC DEMONSTRATION", markdown.text)
            self.assertIn("needs\\_follow\\_up", markdown.text)
            baseline, current = before.json(), client.get(f"{path}/report/json").json()
            self.assertEqual(baseline.pop("engineer_review")["status"], "pending")
            self.assertEqual(current.pop("engineer_review")["status"], "needs_follow_up")
            self.assertEqual(baseline, current)

    def test_presentation_export_keeps_snapshot_and_review_history_separate(self):
        with self.client() as client:
            report = self.post(client).json()["report"]
            identifier = report["inspection_id"]
            owner = client.get("/api/auth/me").json()["user"]["user_id"]
            store = client.app.state.service.store
            original = store.get(identifier, owner)
            route = f"/api/inspections/{identifier}"
            self.assertEqual(client.get(route + "/review/history").json(), [])
            client.patch(route + "/review", json={"status": "reviewed", "notes": "<b>Checked</b>"})
            client.patch(route + "/review", json={"status": "needs_follow_up"})
            review_history = client.get(route + "/review/history?limit=1&offset=1").json()
            self.assertEqual(review_history[0]["status"], "reviewed")
            self.assertEqual(review_history[0]["notes"], "<b>Checked</b>")
            export = client.get(route + "/report/markdown").text
            self.assertLess(export.index("## Inspection summary"), export.index("## Detailed observations"))
            self.assertLess(export.index("## Engineer review"), export.index("## Detailed observations"))
            self.assertIn("## Model provenance and technical trace", export)
            self.assertIn("Engineering references unavailable", export)
            self.assertIn("&lt;b&gt;Checked&lt;/b&gt;", export)
            snapshot = store.get(identifier, owner)
            self.assertEqual(snapshot["report_json"], original["report_json"])
            self.assertEqual(snapshot["report_markdown"], original["report_markdown"])

    def test_real_modes_never_fall_back_to_synthetic(self):
        with self.client(inference_mode="remote_gpu", authenticated=False) as client:
            self.assertEqual(client.get("/api/health").json(), {"status": "ok"})
            self.assertEqual(self.post(client).status_code, 401)
        with self.client(inference_mode="remote_gpu") as client:
            self.assertEqual(client.get("/api/system/info").json()["inference_status"], "unavailable")
            response = self.post(client)
            self.assertEqual(response.status_code, 503)
            self.assertEqual(response.json()["error"]["code"], "inference_unavailable")
            self.assertEqual(client.get("/api/inspections").json()["total"], 0)

    def test_hosted_backend_failure_sanitizes_error_and_does_not_store_report(self):
        from src.bridge_inspection.vision.models import ModelSpec

        class BrokenBackend:
            model_spec = ModelSpec("synthetic/hosted-test", "fixture")
            run_kind = "model"
            inference_mode = "hosted_cuda"

            def generate(self, image, prompt, *, max_new_tokens):
                raise VisionBackendError("C:/private/credentials")

            def warmup(self):
                pass

            def close(self):
                pass

        with (
            patch("src.bridge_inspection.vision.qwen.CachedQwenBackend", return_value=BrokenBackend()),
            self.client(inference_mode="hosted_cuda") as client,
        ):
            self.wait_until_ready(client)
            response = self.post(client)
            self.assertEqual(response.status_code, 503)
            self.assertNotIn("credentials", response.text)
            self.assertEqual(client.get("/api/inspections").json()["total"], 0)

    def wait_until_ready(self, client):
        deadline = monotonic() + 3
        while monotonic() < deadline:
            response = client.get("/api/ready")
            if response.status_code == 200:
                return response.json()
            sleep(0.01)
        self.fail("The test service did not become ready.")
