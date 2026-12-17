from unittest import TestCase

from experiments.phase14f.validate_v2 import copied_prompt, withhold_echoes


class PromptEvidenceTests(TestCase):
    prompt = ("Inspect for concrete cover visibly missing or detached with a rough boundary, recess or exposed "
              "aggregate versus an intact surface with a line.")

    def test_generic_prompt_text_cannot_support_a_finding(self):
        cue = "The concrete cover is visibly missing or detached with a rough boundary, recess or exposed aggregate."
        result = {"decision": "yes", "state": "Supported", "evidence": cue, "full_image": {"status": "unsupported_assertion"},
                  "clarification": {"cue": cue}}
        row = {"evidence_fusion": {"spalling": result}, "requests": [{"stage": "physical_clarification", "prompt": self.prompt}]}
        self.assertEqual(withhold_echoes(row), {"spalling"})
        self.assertEqual((result["state"], result["decision"]), ("Uncertain", "uncertain"))
        self.assertEqual(result["clarification"]["cue"], cue)

    def test_distinct_location_and_material_description_is_not_an_echo(self):
        self.assertFalse(copied_prompt("Coarse stones are exposed in a jagged cavity at the lower beam corner.", self.prompt))

    def test_small_shared_vocabulary_is_not_an_echo(self):
        self.assertFalse(copied_prompt("Rough boundary and exposed aggregate at the pier base.", self.prompt))
