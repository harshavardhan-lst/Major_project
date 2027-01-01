from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
import httpx
from PIL import Image
from pydantic import ValidationError

from api_fixtures import authenticated_client
from backend.config import Settings
from experiments.cloud.phase12a.model_io import CONFIG
from experiments.cloud.phase12a.prepare import read_json
from experiments.cloud.phase12a.smoke import TARGET_MODULES
from gpu_service.lora import load_adapter, verify_adapter
from gpu_service.main import GpuSettings, create_gpu_app
from gpu_service.runtime import GpuFailure
from src.bridge_inspection.retrieval.references import EngineeringReference, RetrievalResult
from src.bridge_inspection.vision.remote import RemoteFineTunedBackend
from src.bridge_inspection.vision.remote_contract import LORA_OBSERVATION, QWEN_SPEC, VARIANT_HEADER

TOKEN = "fixture_gpu_token_abcdefghijklmnopqrstuvwxyz"
ADAPTER = "a" * 64


def png(color):
    with BytesIO() as output, Image.new("RGB", (720, 360), (color, 20, 30)) as image:
        image.save(output, "PNG")
        return output.getvalue()


class FakeRuntime:
    def __init__(self, checksum=ADAPTER):
        self.adapter_sha256 = checksum
        self.images = []
        self.loads = 0
        self.fail = False

    def load(self):
        self.loads += 1

    def close(self):
        pass

    def generate(self, image, prompt, _limit, _deadline):
        assert prompt == LORA_OBSERVATION
        red = image.getpixel((0, 0))[0]
        self.images.append((red, image.size, image.info))
        if self.fail:
            raise GpuFailure("gpu_unavailable")
        if red == 10:
            result = ["Yes", "No", "No", "No", "Clear", "A localized hairline fracture crosses the concrete face.",
                      "Concrete girder", "Lower face",
                      "Extent: localized\nLocation: lower face\nAppearance: superficial\n"
                      "Evidence: A hairline fracture confined to one small area at the lower face of the concrete girder."]
        elif red == 50:
            result = ["No", "No", "Yes", "No", "Clear", "Widespread broken-away concrete around a deep cavity.",
                      "Concrete deck", "Underside",
                      "Extent: widespread\nLocation: underside\nAppearance: pronounced\n"
                      "Evidence: Broken-away concrete across most of the visible deck at the underside surrounds a deep cavity."]
        else:
            result = ["Uncertain", "No", "No", "No", "Uncertain"]
        return json.dumps(result), 0.1, 512


class FineTunedTests(TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def settings(self, **overrides):
        values = {"database": self.root / "test.sqlite3", "knowledge_index": self.root / "unused", "inference_mode": "remote_finetuned",
                  "gpu_origin": "https://worker.example.test", "gpu_token": TOKEN, "adapter_sha256": ADAPTER,
                  "require_finetuned": True}
        return Settings(**(values | overrides))

    def client_backend(self, worker):
        def send(request):
            if request.method == "POST":
                self.assertEqual(request.headers[VARIANT_HEADER], LORA_OBSERVATION)
                self.assertNotIn("cookie", request.headers)
                self.assertNotIn("x-csrf-token", request.headers)
            response = worker.request(request.method, request.url.path, headers=dict(request.headers), content=request.content)
            return httpx.Response(response.status_code, headers=response.headers, content=response.content)

        return RemoteFineTunedBackend("https://worker.example.test", TOKEN, adapter_sha256=ADAPTER,
                                     transport=httpx.MockTransport(send))

    def wait(self, client, expected):
        deadline = monotonic() + 4
        while monotonic() < deadline:
            state = client.get("/api/system/info").json()["remote_gpu"]
            if state["code"] == expected:
                return
            sleep(0.02)
        self.fail(f"Expected worker status {expected}, got {state}")

    def post(self, client, color, name):
        return client.post("/api/inspections", files={"file": (name, png(color))})

    def test_full_mocked_upload_comparison_and_unavailable_workflow(self):
        runtime = FakeRuntime()
        with TestClient(create_gpu_app(GpuSettings(token=TOKEN, adapter_run=self.root), runtime=runtime)) as worker:
            remote = self.client_backend(worker)
            with patch("src.bridge_inspection.vision.remote.RemoteFineTunedBackend", return_value=remote), authenticated_client(self.settings()) as client:
                self.wait(client, "ready")
                service = client.app.state.service
                service.knowledge = service.knowledge.model_copy(update={"status": "ready", "embedding_state": "ready"})
                service.retriever = Mock()

                def retrieval(observation, _severity):
                    if observation.response_status != "parsed":
                        return RetrievalResult("no_matches", "Mock inspection lacks evidence.")
                    reference = EngineeringReference("Mock guideline", "https://example.test/ref", "Section 2",
                                                     damage_types=observation.damage_types, source_id="fixture",
                                                     excerpt="Confirm the visible material condition.")
                    return RetrievalResult("retrieved", "Mock retrieval test.", (reference,))

                service.retriever.retrieve.side_effect = retrieval
                first, second = [self.post(client, color, name) for color, name in ((10, "first.png"), (50, "second.png"))]
                self.assertEqual([first.status_code, second.status_code], [201, 201], [first.text, second.text])
                a, b = first.json()["report"], second.json()["report"]
                self.assertNotEqual(a["inspection_id"], b["inspection_id"])
                self.assertEqual(runtime.images, [(10, (640, 320), {}), (50, (640, 320), {})])
                for report, color, label, grade in ((a, 10, "crack", "Low"), (b, 50, "spalling", "High")):
                    self.assertEqual(report["adapter_sha256"], ADAPTER)
                    self.assertEqual(report["image_sha256"], sha256(png(color)).hexdigest())
                    self.assertEqual(report["model"]["revision"], QWEN_SPEC.revision)
                    self.assertEqual(report["inference_mode"], "remote_finetuned")
                    self.assertEqual(report["visual_severity"]["level"], grade)
                    self.assertEqual(report["vision"]["observation"]["damage_types"], [label])
                    self.assertEqual(report["target_review"]["predictions"][label], "yes")
                    self.assertEqual(report["target_review"]["view_quality"], "clear")
                    self.assertIn("highest_supported_finding", report["visual_severity"]["rules_fired"])
                    self.assertTrue(report["target_review"]["findings"][0]["visual_attributes"]["evidence"])
                    self.assertTrue(report["retrieved_engineering_references"])
                    saved = client.get(f"/api/inspections/{report['inspection_id']}").json()["report"]
                    self.assertEqual(saved, report)
                comparison = client.get("/api/inspections/compare", params={"first_id": a["inspection_id"], "second_id": b["inspection_id"]})
                self.assertEqual(comparison.json()["higher_review_priority"], b["inspection_id"])
                # Different engineering grades, but exactly one supported class on each side.
                screening = comparison.json()["visual_screening"]
                self.assertEqual(screening["priority"], "EQUAL")
                self.assertEqual([screening[k]["score"] for k in "AB"], [25, 25])
                self.assertEqual(screening["A"]["supported"], ["crack"])
                self.assertEqual(screening["B"]["supported"], ["spalling"])
                # The mock source remains excluded. Only the reviewed FHWA catalog can fill the gap.
                ref, = screening["A"]["references"]
                self.assertTrue(ref["locator"].startswith("FLD-DC-VIC-005"))
                self.assertEqual(ref["reference_scope"], "Component-matched catalog guidance")
                self.assertIn("Concrete elements only", ref["scope_note"])
                self.assertTrue(ref["url"].startswith("https://www.fhwa.dot.gov/"))
                self.assertEqual(client.get(f"/api/inspections/{a['inspection_id']}").json()["report"], a)
                self.assertEqual(len(screening["explanation"]), 3)
                self.assertEqual(comparison.json()["inspections"][1]["target_review"], b["target_review"])
                self.assertEqual(service.retriever.retrieve.call_count, 4)
                uncertain = self.post(client, 100, "uncertain.png").json()["report"]
                self.assertEqual(uncertain["visual_severity"]["level"], "Uncertain")
                runtime.fail = True
                failure = self.post(client, 10, "unavailable.png")
                self.assertEqual(failure.status_code, 503)
                self.assertEqual(client.get("/api/inspections").json()["total"], 3)
                self.assertEqual(runtime.loads, 1)

    def test_mismatched_worker_and_demo_guard(self):
        with self.assertRaises(ValidationError):
            Settings(require_finetuned=True, inference_mode="synthetic")
        with TestClient(create_gpu_app(GpuSettings(token=TOKEN, adapter_run=self.root), runtime=FakeRuntime("b" * 64))) as worker:
            remote = self.client_backend(worker)
            with patch("src.bridge_inspection.vision.remote.RemoteFineTunedBackend", return_value=remote), authenticated_client(self.settings()) as client:
                self.wait(client, "adapter_mismatch")
                reply = self.post(client, 10, "first.png")
                self.assertEqual(reply.status_code, 503)
                self.assertIn("fine-tuned adapter", reply.json()["error"]["message"])
                self.assertEqual(client.get("/api/inspections").json()["total"], 0)

    def test_adapter_metadata_and_weight_verification_without_cuda(self):
        directory = self.root / "adapter_epoch_2"
        directory.mkdir()
        data = b"fixture bytes"
        (directory / "adapter_model.safetensors").write_bytes(data)
        config = read_json(CONFIG)
        epochs = [{"epoch": i, "validation_loss": loss, "adapter": f"adapter_epoch_{i}", "adapter_sha256": sha256(data).hexdigest()}
                  for i, loss in enumerate((0.5, 0.2, 0.3), 1)]
        (self.root / "training_results.json").write_text(json.dumps({"mode": "full", "status": "passed", "config": config,
                                                                    "epochs": epochs, "best_adapter": directory.name}), encoding="utf-8")
        metadata = dict(base_model_name_or_path=f"/cache/models--Qwen--Qwen3-VL-2B-Instruct/snapshots/{QWEN_SPEC.revision}",
                        peft_type="LORA", task_type="CAUSAL_LM", r=8, lora_alpha=16, lora_dropout=0.05,
                        target_modules=TARGET_MODULES, bias="none")
        (directory / "adapter_config.json").write_text(json.dumps(metadata), encoding="utf-8")
        self.assertEqual(verify_adapter(self.root)[2], sha256(data).hexdigest())
        (directory / "adapter_config.json").write_text(json.dumps(metadata | {"r": 32}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "recipe"):
            verify_adapter(self.root)

    def test_loader_attaches_only_selected_local_adapter_to_base(self):
        import torch

        selected = self.root / "adapter_epoch_2"
        cache, base, processor = self.root / "cache", object(), object()
        config = read_json(CONFIG)
        peft_factory = Mock()
        model = peft_factory.from_pretrained.return_value.half.return_value.eval.return_value
        model.named_parameters.return_value = [
            ("language_model.layers.0.self_attn.q_proj.lora_A.default.weight",
             SimpleNamespace(dtype=torch.float16, requires_grad=False, device=SimpleNamespace(type="cuda")))
        ]
        with patch.dict(sys.modules, {"peft": SimpleNamespace(PeftModel=peft_factory)}), patch(
            "gpu_service.lora.verify_adapter", return_value=(config, selected, ADAPTER),
        ), patch("gpu_service.lora.load_base", return_value=(processor, base)) as load:
            self.assertEqual(load_adapter(self.root, cache, local_files_only=True), (processor, model, config, ADAPTER))
        load.assert_called_once_with(config, cache, local_files_only=True)
        peft_factory.from_pretrained.assert_called_once_with(base, selected, is_trainable=False, local_files_only=True,
                                                            strict_adapter_check="error", autocast_adapter_dtype=False)
