from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from types import SimpleNamespace

from backend.config import Settings
from backend.local_cpu import LocalCPU, memory_advisory
from experiments.phase14b.cpu_smoke import START_BYTES
from backend.service import InspectionService, local_failure_message


class LocalValidationTests(TestCase):
    def test_paging_feedback_distinguishes_memory_and_hides_details(self):
        for message in ("hard-page I/O", "six consecutive quiet samples"):
            feedback = local_failure_message(MemoryError(message + " private-path"))
            self.assertIn("paging", feedback)
            self.assertNotIn("private-path", feedback)
        self.assertNotIn("paging", local_failure_message(MemoryError("commit headroom")))
        self.assertNotIn("private-path", local_failure_message(ValueError("private-path")))

    @patch("backend.local_cpu.commit_headroom", return_value=None)
    def test_memory_advisory_matches_physical_worker_threshold(self, _commit):
        for available, expected in ((START_BYTES - 1, False), (START_BYTES, True)):
            with self.subTest(available=available), patch("psutil.virtual_memory", return_value=SimpleNamespace(available=available)):
                self.assertEqual(memory_advisory(), {"available_bytes": available, "required_bytes": START_BYTES,
                                                     "commit_available_bytes": None, "can_start": expected})

    def test_commit_shortage_blocks_launch_even_with_free_ram(self):
        with patch("psutil.virtual_memory", return_value=SimpleNamespace(available=START_BYTES + 1)):
            for value in (START_BYTES - 1, START_BYTES):
                with patch("backend.local_cpu.commit_headroom", return_value=value):
                    self.assertEqual(memory_advisory()["can_start"], value >= START_BYTES)

    def test_local_worker_is_unavailable_in_production(self):
        with self.assertRaisesRegex(ValueError, "local workspace"):
            Settings(inference_mode="local_cpu_validation", security_mode="production",
                     public_origin="https://bridge.example.test")

    def test_invalid_adapter_blocks_readiness(self):
        with TemporaryDirectory() as folder:
            settings = Settings(inference_mode="local_cpu_validation", database=Path(folder) / "isolated.db",
                                knowledge_index=Path(folder) / "missing")
            service = InspectionService(settings)
            self.addCleanup(service.close)
            with patch("backend.local_cpu.verified"), patch("backend.local_cpu.hash_file", return_value="wrong"):
                service.warmup()
            self.assertFalse(service.readiness.accepts_inspections)
            self.assertEqual(service.inference_status, "failed")
            self.assertIsInstance(service.backend, LocalCPU)
