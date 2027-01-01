import copy
from pathlib import Path
import unittest
import json
import zipfile
import os
from src.bridge_inspection.retrieval.screening_references import add_screening_references, load_seed_catalog
from backend.visual_screening import compare_photos, LABELS


def report(labels, component=None):
    return {"target_review": {"predictions": {k:"yes" if k in labels else "no" for k in LABELS},
                              "findings": [{"damage_type": k} for k in labels]},
            "vision": {"observation": {"bridge_component": component}},
            "retrieved_engineering_references": []}


class Tests(unittest.TestCase):
    def setUp(self):
        self.catalog = load_seed_catalog()

    def evaluate(self, a, b):
        before = compare_photos(a,b)
        after = add_screening_references(before, a, b, records=self.catalog)
        self.assertEqual(before["priority"], after["priority"])
        for side in ("A","B"):
            expected = {k:v for k,v in before[side].items() if k!="references"}
            self.assertEqual(expected, {k:v for k,v in after[side].items() if k!="references"})
        self.assertEqual(before["explanation"],after["explanation"])
        return after

    def test_missing_component(self):
        a,b=report(["crack","corrosion","exposed_reinforcement"]),report([])
        x=self.evaluate(a,b)
        self.assertEqual(x["A"]["score"],75)
        self.assertEqual(len(x["A"]["references"]),3)
        self.assertEqual(x["B"]["references"],[])
        self.assertTrue(all(r["reference_scope"]=="General topic reference" for r in x["A"]["references"]))

    def test_known_scope(self):
        x=self.evaluate(report(["spalling"],"concrete deck"),report([]))
        self.assertEqual(len(x["A"]["references"]),1)
        self.assertIn("Concrete decks",x["A"]["references"][0]["scope_note"])
        self.assertEqual(x["A"]["references"][0]["reference_scope"],"Component-matched catalog guidance")

    def test_steel_h_pile(self):
        x=self.evaluate(report(["spalling","corrosion"],"steel H-pile"),report([]))
        self.assertEqual(x["A"]["references"],[])

    def test_no_finding_no_source(self):
        self.assertEqual(self.evaluate(report([]),report([]))["A"]["references"],[])

    def test_spalling_unknown(self):
        x=self.evaluate(report(["spalling"]),report([]))
        self.assertEqual(len(x["A"]["references"]),2)

    def test_unverified_ignored(self):
        records=[r|{"verification_status":"unverified"} for r in self.catalog]
        a,b=report(["crack"]),report([])
        self.assertEqual(add_screening_references(compare_photos(a,b),a,b,records=records)["A"]["references"],[])

    def test_no_mutation(self):
        a,b=report(["crack"]),report([])
        r=compare_photos(a,b)
        snapshot=copy.deepcopy((a,b,r))
        add_screening_references(r,a,b,records=self.catalog)
        self.assertEqual((a,b,r),snapshot)

    def test_saved_pairs(self):
        path=os.environ.get("BRIDGEINSPECT_REPLAY_ZIP")
        if not path:
            self.skipTest("Set BRIDGEINSPECT_REPLAY_ZIP for saved reports.")
        with zipfile.ZipFile(path) as z:
            for n in z.namelist():
                if not n.endswith("genuine_inspection_results.json"):
                    continue
                a,b=json.loads(z.read(n))["reports"]
                result=self.evaluate(a,b)
                reverse=self.evaluate(b,a)
                self.assertEqual(result["A"],reverse["B"])
                self.assertEqual(result["B"],reverse["A"])
                if n.startswith("External/"):
                    self.assertEqual(len(result["A"]["references"]),3)

if __name__=="__main__":
    unittest.main()
