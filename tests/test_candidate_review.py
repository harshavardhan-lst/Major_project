from copy import deepcopy
from unittest import TestCase

from backend.local_cpu import screening_notes
from experiments.phase14d.evidence import LABELS
from experiments.phase14f.semantic import decide


class CandidateReviewTests(TestCase):
    def test_notes_cannot_promote_or_mutate_ambiguous_or_negative_checks(self):
        survey = dict.fromkeys(LABELS) | {"view": "limited", "ambiguous": True}
        survey["crack"] = {"region": "lower", "cue": "vertical crack in the concrete pillar"}
        decisions = {label: decide(label, "yes" if label in ("crack", "spalling") else "no",
                                   survey, None) for label in LABELS}
        row = {"checks": {}, "evidence_fusion": decisions}
        before = deepcopy(row)
        notes = screening_notes(row)
        self.assertEqual(row, before)
        self.assertEqual(list(notes), ["spalling"])
        self.assertIn("not checked", notes["spalling"])
        row["checks"]["physical_clarification"] = {"classes": ["spalling"], "schema_valid": False}
        self.assertIn("invalid clarification", screening_notes(row)["spalling"])
        self.assertEqual(decisions["spalling"]["decision"], "uncertain")
        row["checks"]["physical_clarification"].update(schema_valid=True, crop_box=None)
        decisions["spalling"]["clarification"]["status"] = "crop_uncertainty"
        self.assertIn("uncertain on the full image", screening_notes(row)["spalling"])
