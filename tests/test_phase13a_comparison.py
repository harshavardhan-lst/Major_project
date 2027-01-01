from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock

from backend.config import Settings
from src.bridge_inspection.retrieval.references import EngineeringReference, RetrievalResult
from api_fixtures import ORIGIN, authenticated_client, seed, sign_in, transport
from test_inspection_api import synthetic_png


def reference(position="review"):
    return EngineeringReference("Fixture guideline", "https://example.test/guideline", "Section 5", source_id="fixture",
                                excerpt="Review visible concrete loss.", damage_types=("spalling",),
                                review_topic="spalling", review_position=position)


class ComparisonApiTests(TestCase):
    def test_offline_measurements_preserve_retrieval_gate_and_saved_reports(self):
        from experiments.segformer.screen import Screening, compare_measured
        with authenticated_client(self.settings) as client:
            first, second = self.create(client), self.create(client)
            for index, report in enumerate((first,second)):
                report["image_sha256"] = str(index)*64
                self.mock_model_report(report,"Uncertain")
            def measured(report,level,extent,reason):
                row = dict(level=level,extent=extent,label="spalling",rule=["test"])
                return Screening(report["image_sha256"],("spalling",),level,reason,(row,),"test")
            a = measured(first,"Low","localized","localized chipping")
            b = measured(second,"High","widespread","widespread concrete loss with large detached pieces")
            missing = compare_measured(first,second,a,b,None)
            self.assertEqual(missing["status"],"review_required")
            retriever = Mock()
            retriever.retrieve.return_value = RetrievalResult("retrieved","Fixture",(reference(),))
            for args in ((first,second,a,b),(second,first,b,a)):
                result = compare_measured(*args,retriever)
                self.assertEqual(result["higher_review_priority"],second["inspection_id"])
                self.assertEqual(len(result["explanation"]),3)
            self.assertEqual(first["visual_severity"]["level"],"Uncertain")
            self.assertEqual(second["visual_severity"]["level"],"Uncertain")
            with self.assertRaises(ValueError):
                compare_measured(first,second,b,a,retriever)

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.settings = Settings(database=root / "history.sqlite3", knowledge_index=root / "missing-index")

    def create(self, client):
        response = client.post("/api/inspections", files={"file": ("fixture.png", synthetic_png())})
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()["report"]

    def compare(self, client, a, b):
        return client.get("/api/inspections/compare", params={"first_id": a["inspection_id"], "second_id": b["inspection_id"]})

    def mock_model_report(self, report, grade):
        report.update(run_kind="model", inference_mode="hosted_cuda", retrieved_engineering_references=[])
        report["visual_severity"]["level"] = grade
        report["vision"]["observation"].update(visible_evidence="Localized concrete loss is visible.")
        with closing(sqlite3.connect(self.settings.database)) as db:
            with db:
                db.execute("UPDATE inspections SET report_json = ? WHERE inspection_id = ?", (json.dumps(report), report["inspection_id"]))

    def ready_retrieval(self, client, retrieval):
        service = client.app.state.service
        service.knowledge = service.knowledge.model_copy(update={"embedding_state": "ready"})
        service.retriever = Mock()
        service.retriever.retrieve.return_value = retrieval
        return service.retriever.retrieve

    def test_priority_grades_tie_uncertainty_and_preserved_observation(self):
        with authenticated_client(self.settings) as client:
            first, second = self.create(client), self.create(client)
            retrieve = self.ready_retrieval(client, RetrievalResult("retrieved", "Fixture context", (reference(),)))
            for left, right, status, winner in (
                ("Low", "High", "suggested", second), ("Moderate", "High", "suggested", second),
                ("High", "Low", "suggested", first), ("High", "High", "tie", None),
                ("Uncertain", "High", "review_required", None),
            ):
                with self.subTest(left=left, right=right):
                    self.mock_model_report(first, left)
                    self.mock_model_report(second, right)
                    response = self.compare(client, first, second)
                    self.assertEqual(response.status_code, 200, response.text)
                    payload = response.json()
                    self.assertEqual(payload["status"], status)
                    self.assertEqual(len(payload["explanation"]), 3)
                    self.assertTrue(all(line.endswith(".") and line.count(".") == 1 for line in payload["explanation"]))
                    swapped = self.compare(client, second, first).json()
                    self.assertEqual(swapped["status"], status)
                    self.assertEqual(swapped["higher_review_priority"], payload["higher_review_priority"])
                    if winner:
                        number = 1 if winner == first else 2
                        self.assertIn(f"Bridge {number}", payload["explanation"][0])
                        self.assertIn(f"Bridge {3-number}", swapped["explanation"][0])
                    self.assertEqual(payload["higher_review_priority"], winner and winner["inspection_id"])
                    self.assertEqual([finding["level"] for finding in payload["inspections"]], [left, right])
                    self.assertEqual(payload["inspections"][0]["citations"][0]["locator"], "Section 5")
                    self.assertEqual(payload["inspections"][0]["visual_extent"], "Localized")
                    self.assertTrue(payload["human_inspector_review_required"])
            self.assertEqual(retrieve.call_count, 20)

    def test_missing_unrelated_and_conflicting_rag_evidence(self):
        from dataclasses import replace

        with authenticated_client(self.settings) as client:
            first, second = self.create(client), self.create(client)
            self.mock_model_report(first, "Low")
            self.mock_model_report(second, "High")
            response = self.compare(client, first, second)
            self.assertEqual(response.json()["status"], "review_required")
            retrieve = self.ready_retrieval(client, RetrievalResult("retrieved", "Unrelated fixture", (
                replace(reference(), damage_types=("crack",)), replace(reference(), provenance="synthetic"),
            )))
            self.assertEqual(self.compare(client, first, second).json()["status"], "review_required")
            retrieve.side_effect = [RetrievalResult("retrieved", "Fixture", (reference(position),))
                                    for position in ("review", "defer")]
            payload = self.compare(client, first, second).json()
            self.assertEqual(payload["status"], "review_required")
            self.assertIn("conflicting", payload["reason"])

    def test_synthetic_duplicate_and_unauthorized_access(self):
        with authenticated_client(self.settings) as client:
            first, second = self.create(client), self.create(client)
            retrieve = self.ready_retrieval(client, RetrievalResult("retrieved", "Fixture", (reference(),)))
            payload = self.compare(client, first, second).json()
            self.assertEqual(payload["status"], "review_required")
            self.assertIsNone(payload["higher_review_priority"])
            self.assertTrue(all(item["run_kind"] == "synthetic" for item in payload["inspections"]))
            self.assertNotIn("visual_screening", payload)
            self.assertEqual(self.compare(client, first, first).json()["error"]["code"], "duplicate_inspection")
            seed(client.app.state.auth, "other-engineer@example.test")
            seed(client.app.state.auth, "admin-fixture@example.test", role="administrator")
            with transport(client.app, headers={"Origin": ORIGIN}) as other:
                self.assertEqual(self.compare(other, first, second).status_code, 401)
                sign_in(other, "other-engineer@example.test")
                own = self.create(other)
                self.assertEqual(self.compare(other, own, first).status_code, 404)
                self.assertEqual(self.compare(other, first, own).status_code, 404)
                sign_in(other, "admin-fixture@example.test")
                self.assertEqual(self.compare(other, first, second).status_code, 403)
            retrieve.assert_not_called()

    def test_separate_engineer_comparison_uses_rubric_and_never_edits_reports(self):
        endpoint = "/api/inspections/compare/review"
        with authenticated_client(self.settings) as client:
            first, second = self.create(client), self.create(client)

            def observation(report, extent, effect):
                return {"inspection_id": report["inspection_id"], "confirmed": True,
                        "findings": {"spalling": {"extent": extent, "effect": effect, "location": "upper"}}}

            low = observation(first, "localized", "shallow chipping")
            high = observation(second, "widespread", "large detached pieces")
            self.assertEqual(client.post(endpoint, json=[low, high]).status_code, 422)
            for item in first, second:
                self.mock_model_report(item, "Uncertain")
            self.ready_retrieval(client, RetrievalResult("retrieved", "Fixture", (reference(),)))
            for pair in ([low, high], [high, low]):
                response = client.post(endpoint, json=pair)
                self.assertEqual(response.status_code, 200, response.text)
                result = response.json()
                self.assertEqual(result["basis"], "engineer_review")
                self.assertEqual(result["higher_review_priority"], high["inspection_id"])
                self.assertEqual(len(result["explanation"]), 3)
                self.assertIn("reviewer reported", result["explanation"][0])
                self.assertIn(f"Bridge {pair.index(high)+1}", result["explanation"][0])
            moderate = observation(first, "distributed", "shallow chipping")
            self.assertEqual(client.post(endpoint, json=[moderate, high]).json()["higher_review_priority"],
                             high["inspection_id"])
            self.assertEqual(client.post(endpoint, json=[moderate, observation(second, "distributed", "shallow chipping")]).json()["status"], "tie")
            self.assertEqual(self.compare(client, first, second).json()["status"], "review_required")
            for incomplete in (high | {"confirmed": False}, observation(second, "uncertain", "large detached pieces")):
                result = client.post(endpoint, json=[low, incomplete]).json()
                self.assertEqual(result["status"], "review_required")
                self.assertIn("still needs", result["explanation"][1])
                self.assertEqual(result["inspections"][1]["visual_extent"], "Uncertain")
            self.assertEqual(client.post(endpoint, json=[low, observation(second, "localized", "hairline")]).status_code, 422)
            self.assertEqual(client.post(endpoint, json=[low, low]).status_code, 422)
            seed(client.app.state.auth, "reviewer@example.test")
            with transport(client.app, headers={"Origin": ORIGIN}) as other:
                sign_in(other, "reviewer@example.test")
                self.assertEqual(other.post(endpoint, json=[low, high]).status_code, 404)
            client.headers.pop("X-CSRF-Token")
            self.assertEqual(client.post(endpoint, json=[low, high]).status_code, 403)
