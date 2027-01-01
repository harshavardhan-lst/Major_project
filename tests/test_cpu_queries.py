from contextlib import nullcontext
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock, patch

from PIL import Image

from backend.local_cpu import InspectionJob, encoded_image


class QueryTests(TestCase):
    def test_one_encoding_per_upload_even_with_focused_questions(self):
        job = InspectionJob.__new__(InspectionJob)
        job.server = lambda _: nullcontext(None)
        job.guarded_detection = Mock(return_value=[])
        # A bad survey normally skips attributes. Exercise a clear one with two
        # accepted cues by stubbing only the parent evidence call.
        from experiments.phase14f.validate_v2 import EchoGuardJob
        from src.bridge_inspection.vision.inspection import VisionResult
        def survey(server, row, image, attempts):
            row.update(survey={"view": "clear", "ambiguous": False},
                       evidence_fusion={k: {"decision": "yes", "detector": "yes"}
                                        for k in ("crack", "spalling")})
            return VisionResult(observation=None, attempts=())

        job.request = Mock(return_value={"raw": "{}"})
        with patch.object(EchoGuardJob, "evidence", side_effect=survey), patch(
                "backend.local_cpu.encoded_image", wraps=encoded_image) as encode:
            for shade in (40, 180):
                image = Image.new("L", (16, 16), shade)
                job.observe(Path("upload.png"), image)
                self.assertEqual(job.request.call_args.args[3], "photo_impression_v1")
                for call in job.request.call_args_list[-3:]:
                    self.assertEqual(call.args[2], encoded_image(image))
                    self.assertNotIn("_full_frame", call.args[1])
            self.assertEqual(encode.call_count, 2)
            self.assertEqual(job.request.call_count, 6)

    def test_encoding_released_on_failed_probe(self):
        job = InspectionJob.__new__(InspectionJob)
        job.server = lambda _: nullcontext(None)
        job.guarded_detection = Mock(side_effect=MemoryError)
        with self.assertRaises(MemoryError):
            job.observe(Path("upload.png"), Image.new("L", (16, 16)))
        self.assertNotIn("_full_frame", job.guarded_detection.call_args.args[1])
