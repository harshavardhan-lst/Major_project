import json
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

from backend.evidence_adapter import FEATURES, parse, reconcile
from backend.local_cpu import InspectionJob
from src.bridge_inspection.vision.inspection import ObservationAttempt


class EvidenceAdapterTests(TestCase):
    def setUp(self):
        self.data = {label: dict(status="no", feature=None, zone=None) for label in FEATURES}
        self.data["crack"].update(status="yes", feature=FEATURES["crack"], zone="multiple")
        self.row = dict(survey=dict(view="clear", ambiguous=False, component="column"),
                        evidence_fusion={label: dict(state="Rejected", detector="no", decision="no",
                                                     evidence=None) for label in FEATURES})
        self.row["evidence_fusion"]["crack"].update(state="Supported", detector="yes", decision="yes",
                                                    evidence="branching thin line")
        self.vision = SimpleNamespace(attempts=(ObservationAttempt("evidence_crack", "branching thin line",
                                                                    "parsed", None),))

    def test_conflict_in_both_directions_is_not_a_screened_finding(self):
        self.data["crack"].update(status="no", feature=None, zone=None)
        self.data["corrosion"].update(status="yes", feature=FEATURES["corrosion"], zone="middle")
        vision, conflicts = reconcile(self.row, self.vision, json.dumps(self.data))
        self.assertEqual(set(conflicts), {"crack", "corrosion"})
        self.assertEqual(vision.observation.damage_types, ("uncertain",))
        self.assertIsNone(vision.observation.visible_evidence)
        self.assertEqual([a.prompt_variant for a in vision.attempts], ["structured_evidence"])

    def test_independent_support_survives_another_dispute(self):
        self.data["spalling"].update(status="yes", feature=FEATURES["spalling"], zone="upper")
        vision, conflicts = reconcile(self.row, self.vision, json.dumps(self.data))
        self.assertEqual(set(conflicts), {"spalling"})
        self.assertEqual(vision.observation.damage_types, ("crack",))
        self.assertIn("identity:", vision.observation.uncertainty_reason)
        self.assertIsNone(vision.observation.damage_location)

    def test_agreement_alone_cannot_confirm_or_measure(self):
        self.row["evidence_fusion"]["crack"].update(state="Uncertain", decision="uncertain", evidence=None)
        vision, conflicts = reconcile(self.row, SimpleNamespace(attempts=()), json.dumps(self.data))
        self.assertFalse(conflicts)
        self.assertEqual(vision.observation.damage_types, ("uncertain",))
        self.assertIsNone(vision.observation.damage_location)

    def test_strict_schema_and_partial_response(self):
        self.data["spalling"]["feature"] = "concrete_loss"
        self.data["crack"]["zone"] = "widespread"
        self.data["corrosion"]["status"] = "unknown"
        raw = json.dumps(self.data)
        self.assertEqual(set(parse(raw)), {"corrosion", "exposed_reinforcement"})
        self.assertEqual(parse('{"crack":null,' + raw[1:]), {})
        self.assertEqual(parse("broken"), {})
        vision, conflicts = reconcile(self.row, self.vision, raw)
        self.assertFalse(conflicts)
        self.assertEqual(vision.attempts[-1].status, "fallback")
        self.assertEqual(vision.observation.damage_types, ("crack",))

    def test_adapters_are_mutually_exclusive_and_cache_is_reset(self):
        job = InspectionJob.__new__(InspectionJob)
        job.options = SimpleNamespace(strategy="switchable", evidence_adapter=True)
        job.check = job.emit = job.wait_for_io = Mock()
        server = Mock()
        server.generate.return_value = {"seconds": 0}
        for stage, active in [("detector_crack", True), ("adapter_probe", False),
                              ("structured_evidence", False), ("blind_survey", False)]:
            job.request(server, {"requests": [], "image": "input"}, "same", stage, "prompt", 12, adapter_on=active)
        opts = [call.kwargs["options"] for call in server.generate.call_args_list]
        self.assertEqual([[a["scale"] for a in opt["lora"]] for opt in opts],
                         [[1, 0], [0, 0], [0, 1], [0, 0]])
        self.assertFalse(any(opt["cache_prompt"] for opt in opts))
        with self.assertRaises(ValueError):
            job.request(server, {"requests": [], "image": "input"}, "same", "structured_evidence", "prompt", 12, adapter_on=True)
