from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from backend.config import Settings
from backend.local_cpu import LocalCPU
from backend.service import InspectionService


class LocalValidationTests(TestCase):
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
