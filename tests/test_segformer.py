"""Geometry and decision invariants only. No predictions or reference labels."""
import json
from pathlib import Path
import unittest
import numpy as np
from PIL import Image
from experiments.segformer.segment import pixels, restore
from experiments.segformer.prepare import verify_split
from experiments.segformer.evaluate import counts, passed
from experiments.segformer.screen import compare, screen


class SegmentationTests(unittest.TestCase):
    def test_padding_removed_before_evaluation(self):
        for size in ((160,80),(80,160)):
            x,fit,original = pixels(Image.new("RGB",size))
            self.assertEqual(x.shape,(3,512,512))
            raw = np.zeros((4,128,128),np.float32)
            self.assertEqual(next(restore(raw,fit,original)).shape,size[::-1])
            x,fit,original = pixels(Image.new("RGB",size),640)
            self.assertEqual(x.shape,(3,640,640))
            raw = np.zeros((4,160,160),np.float32)
            self.assertEqual(next(restore(raw,fit,original,640)).shape,size[::-1])

    def test_detail_loss_ignores_unknown_classes_and_padding(self):
        import torch
        from experiments.segformer.segment import detail_loss
        z = torch.zeros(1,4,4,4,requires_grad=True)
        v = torch.ones_like(z)
        v[:,2] = 0
        v[:,:,:,3] = 0
        truth = torch.zeros_like(z)
        truth[:,:2,1,1] = 1
        detail_loss(z,truth,v).backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertEqual(z.grad[v==0].abs().sum().item(),0)
        self.assertTrue((z.grad[:,:2,1,1]<0).all())
        self.assertTrue((z.grad[:,3,0,0]>0).all())

    def test_refined_notebook_embeds_current_source_and_configuration(self):
        base = Path("experiments/segformer")
        doc = json.loads((base/"BridgeInspect-refined.ipynb").read_bytes())
        script = "".join(doc["cells"][2]["source"])
        self.assertIn((base/"segment.py").read_text(encoding="utf8").strip(),script)
        self.assertIn("refined=True",script)
        self.assertIn("BridgeInspect-refined.zip","".join(doc["cells"][-1]["source"]))
        for cell in doc["cells"][1:]:
            code = "".join(cell["source"])
            compile(code.split("\n",1)[1] if code.startswith("%%") else code,"cell","exec")

    def test_duplicate_guard(self):
        rows = [dict(bridge_group=None,dhash=h,split="train") for h in ("0","7")]
        with self.assertRaises(ValueError):
            verify_split(rows)

    def test_false_alarm(self):
        mask = np.ones((50,50),bool)
        self.assertEqual(counts(mask,~mask)["false_alarms"],1)
        self.assertFalse(passed(dict(positives=4)))

    def test_notebook_matches_source(self):
        base = Path("experiments/segformer")
        doc = json.loads((base/"BridgeInspect.ipynb").read_bytes())
        self.assertIn((base/"segment.py").read_text(encoding="utf8").strip(),
                      "".join(doc["cells"][2]["source"]))
        for cell in doc["cells"][1:]:
            code = "".join(cell["source"])
            if code.startswith("%%"):
                code = code.split("\n",1)[1]
            compile(code,"cell","exec")

    def setUp(self):
        self.surface = np.zeros((80,100),bool)
        self.surface[:,:60] = True
        self.mask = np.zeros_like(self.surface)
        self.mask[:,:30] = True
        self.args = dict(supported=["spalling"], masks={"spalling":self.mask},
            surface=self.surface, effects={"spalling":"large detached pieces"},
            policy=dict(approved_by="unit-test",engineering_reference="test-only",version="test",
                        coverage_limits={"spalling":[.2,.4]}),
            model_sha="test", evaluation=dict(model="test",gate_passed=True),
            clear=True,surface_verified=True,complete=True)

    def test_surface_and_separate_effect_required(self):
        a = screen("a",**self.args)
        self.assertEqual(a.measurements[0]["fraction"],.5)
        for changes in (dict(effects={}),dict(surface_verified=False),dict(clear=False),
                        dict(complete=False),dict(model_sha="other"),dict(policy={}),
                        dict(surface=~self.surface)):
            b = screen("b",**(self.args|changes))
            self.assertEqual(b.level,"Uncertain")
            decision, lines = compare(a,b)
            self.assertEqual(decision,"insufficient")
            self.assertEqual(len(lines),3)

    def test_order_and_tie(self):
        a = screen("a",**self.args)
        b = screen("b",**(self.args|dict(effects={"spalling":"shallow chipping"})))
        for left,right,expect in ((a,b,"A"),(b,a,"B"),(a,screen("c",**self.args),"equal")):
            result, lines = compare(left,right)
            self.assertEqual(result,expect)
            self.assertEqual(len(lines),3)
            self.assertTrue(all(s.count(".")==1 for s in lines))

    def test_real_policy_withholds_grades(self):
        policy = json.loads(Path("experiments/segformer/criteria.json").read_bytes())
        if not policy["approved_by"]:
            result = screen("a",**(self.args|dict(policy=policy)))
            self.assertEqual(result.level,"Uncertain")
            self.assertEqual(result.measurements,())

    def test_missing_surface_or_distinct_reports(self):
        a = screen("a",**self.args)
        self.assertEqual(compare(a,a)[0],"insufficient")
        self.assertEqual(screen("b",**(self.args|dict(surface=None))).level,"Uncertain")
