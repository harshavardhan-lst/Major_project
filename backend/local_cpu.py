"""Loopback validation with one bounded, isolated CPU worker per upload."""

from dataclasses import replace
from types import SimpleNamespace

from experiments.cloud.phase12a.model_io import prepared_image_with_dimensions
from experiments.phase14b.cpu_smoke import PINS, ROOT, verified
from experiments.phase14c.artifacts import ADAPTER_SHA256, hash_file
from experiments.phase14d.evidence import (
    APPEARANCE, EXTENT, TEXT, attr_attempt, encoded_image, enum, object_schema, strict_object,
)
from experiments.phase14d.validate import ADAPTER_FILE, ADAPTER_GGUF_SHA256
from experiments.phase14f.validate_v2 import EchoGuardJob, copied_prompt
from src.bridge_inspection.pipeline import InspectionPipeline
from src.bridge_inspection.vision.remote_contract import QWEN_SPEC
from src.bridge_inspection.vision.inspection import ObservationAttempt
from src.bridge_inspection.vision.severity_attributes import attribute_prompt
from src.bridge_inspection.vision.target_assessment import _read_attributes, assess_target_severity


ATTRIBUTE_SCHEMA = object_schema({
    "extent": enum(EXTENT), "location": TEXT, "appearance": enum(APPEARANCE), "evidence": TEXT,
})


def focused_attributes(label, raw, prompt):
    try:
        fields = strict_object(raw, ATTRIBUTE_SCHEMA["properties"])
        invalid = []
        for key, value in fields.items():
            if (not isinstance(value, str) or not value.strip() or len(value) > 150
                    or value.splitlines() != [value]):
                if key == "evidence":
                    raise ValueError("Missing or invalid attribute evidence.")
                fields[key] = "uncertain"
                invalid.append(key)
        if copied_prompt(fields["evidence"], prompt):
            raise ValueError("The description repeats the question.")
    except ValueError as error:
        return attr_attempt(label, "", str(error))
    lines = "\n".join(f"{key.capitalize()}: {fields[key]}" for key in ATTRIBUTE_SCHEMA["properties"])
    _, reason = _read_attributes(label, lines)
    if invalid:
        reason = f"Invalid fields: {', '.join(invalid)}. {reason or ''}".strip()
    return attr_attempt(label, lines, reason)


class InspectionJob(EchoGuardJob):
    def request(self, server, row, photo, stage, prompt, limit, **options):
        if stage == "physical_clarification":
            # Keep the constrained choices, omit candidate descriptions from the question.
            prompt = ("Examine this view. For each field describe the actual material, shape "
                      "and contact with the surrounding surface in your own words. "
                      "Select uncertain or outside_view and use null for absent detail.")
        return super().request(server, row, photo, stage, prompt, limit, **options)

    def observe(self, path, image):
        row = {"image": path.name, "requests": [], "checks": {}}
        with self.server("switchable") as server:
            self.attest_switch(server, path)
            attempts = self.detect(server, path, row)
            return self.evidence(server, row, image, attempts)

    def evidence(self, server, row, image, attempts):
        vision = super().evidence(server, row, image, attempts)
        validated = list(vision.attempts)
        for request in row["requests"]:
            stage = request["stage"]
            if stage in ("blind_survey", "physical_clarification"):
                reason = row.get("survey_error") if stage == "blind_survey" else row["checks"][stage].get("reason")
                validated.append(ObservationAttempt(stage, request["raw"], "fallback" if reason else "parsed", reason))
        if row["survey"]["view"] != "clear" or row["survey"]["ambiguous"]:
            return replace(vision, attempts=tuple(validated))
        for label, finding in row["evidence_fusion"].items():
            if finding["decision"] != "yes":
                continue
            prompt = attribute_prompt(label, structured=True)
            raw = self.request(server, row, encoded_image(image), f"attributes_{label}", prompt, 128,
                               schema=ATTRIBUTE_SCHEMA)["raw"]
            attempt = focused_attributes(label, raw, prompt)
            validated.append(replace(attempt, prompt_variant=f"raw_attributes_{label}", raw_response=raw))
            validated.append(attempt)
        return replace(vision, attempts=tuple(validated))


class LocalCPU:
    run_kind = "model"
    inference_mode = "local_cpu_validation"
    model_spec = QWEN_SPEC
    inference_provenance = f"local_validation_q4_k_m_q8_0_switchable_epoch_2_gguf_sha256:{ADAPTER_GGUF_SHA256}"

    def __init__(self, timeout):
        self.timeout = timeout

    def warmup(self):
        for key in ("windows", "language", "vision"):
            verified(PINS[key])
        if hash_file(ADAPTER_FILE) != ADAPTER_GGUF_SHA256:
            raise ValueError("Unexpected adapter checksum.")
        if len(list((ROOT / "cache" / "b12977-windows-cpu").rglob("llama-server.exe"))) != 1:
            raise ValueError("Missing or ambiguous CPU runtime.")

    def inspect(self, path, retriever):
        options = SimpleNamespace(strategy="switchable", cold_detector=False, compact_cpu=True,
                                  job_timeout=self.timeout, request_timeout=min(45, self.timeout))
        job = InspectionJob(path.parent, options)
        pipeline = InspectionPipeline(
            self, retriever=retriever, severity_assessor=assess_target_severity,
            observer=lambda _, image: job.observe(path, image),
            image_loader=lambda photo: prepared_image_with_dimensions(photo, job.config),
        )
        report = pipeline.inspect(path)
        severity = report.visual_severity
        if "identity:" in (report.vision.observation.uncertainty_reason or "") and severity.level != "Uncertain":
            severity = replace(severity, level="Uncertain", rules_fired=("unresolved_identity",),
                               justification="A target indication still requires engineer review.")
        return replace(report, adapter_sha256=ADAPTER_SHA256, image_sha256=hash_file(path),
                       visual_severity=severity, limitations=report.limitations + (
                           "Local validation only. Trained detection and pretrained physical observations "
                           "require engineer verification. Severity is provisional.",))
