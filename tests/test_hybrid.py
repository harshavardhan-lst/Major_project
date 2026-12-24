"""Algorithm invariants, separate from real photographs and held-out scoring."""
import unittest
import numpy as np
from experiments.segformer.hybrid import fusion, monotone, bins
from experiments.segformer.hybrid_score import detection


class HybridTests(unittest.TestCase):
    def test_monotonic_calibration_pools_with_pixel_weights(self):
        hist=np.zeros((20,2),dtype=int)
        hist[0]=[9,1]
        hist[2]=[1,4]
        hist[3]=[4,1]
        hist[19]=[0,9]
        lut=monotone(hist)
        self.assertTrue((np.diff(lut)>=0).all())
        np.testing.assert_allclose(lut[[0,2,3,19]],[.1,.5,.5,1])
        self.assertEqual(bins(np.array([0.,1.])).tolist(),[0,19])

    def test_veto_does_not_fabricate_masks_or_change_other_arms(self):
        scores=np.full((60,60),.99)
        for answer in ("no","uncertain",None):
            parts=fusion(scores,.9,{"cutoff":None},answer)
            self.assertTrue(parts["raw"].all() and parts["filtered"].all())
            self.assertFalse(parts["qwen_gate"].any() or parts["hybrid"].any())
        parts=fusion(scores*.01,.9,{"cutoff":None},"yes")
        self.assertFalse(parts["hybrid"].any())

    def test_component_filter_removes_small_and_weak_islands(self):
        scores=np.zeros((60,60))
        scores[0:15,0:15]=.99
        scores[20:40,20:40]=.55
        scores[-2:,-2:]=.99
        parts=fusion(scores,.5,{"cutoff":.7,"lut":list(np.arange(20)/20)},"yes")
        self.assertEqual(parts["raw"].sum(),629)
        self.assertEqual(parts["hybrid"].sum(),225)

    def test_presence_and_correct_peak_are_separate(self):
        d=detection({"proposed":5,"hits":1,"false_alarms":2,"positives":6})
        self.assertEqual((d["precision"],d["recall"]),(.6,.5))
