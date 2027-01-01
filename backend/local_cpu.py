"""Loopback validation with one bounded, isolated CPU worker per upload."""

from dataclasses import replace
from time import sleep
from .progress import stage as progress
from . import evidence_adapter, photo_estimate
from .paging import PagingGuard
from types import SimpleNamespace

from experiments.cloud.phase12a.model_io import prepared_image_with_dimensions
from experiments.cloud.phase12a.conversion import question
from experiments.phase14b.cpu_smoke import PINS, ROOT, START_BYTES, verified
from experiments.phase14c.artifacts import ADAPTER_SHA256, hash_file
from experiments.phase14d.evidence import (
    APPEARANCE, EXTENT, LABELS, TEXT, attr_attempt, encoded_image, enum, object_schema, strict_object,
)
from experiments.phase14d.validate import ADAPTER_FILE, ADAPTER_GGUF_SHA256
from experiments.phase14f.validate_v2 import EchoGuardJob, copied_prompt
from src.bridge_inspection.pipeline import InspectionPipeline
from src.bridge_inspection.vision.remote_contract import QWEN_SPEC
from src.bridge_inspection.vision.inspection import ObservationAttempt
from src.bridge_inspection.vision.decomposed import parse_answer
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


def screening_notes(row):
    """Explain withheld positives after all gates. Never change a decision."""
    notes = {}
    trace = row["checks"].get("physical_clarification", {})
    for label, item in row["evidence_fusion"].items():
        if item["detector"] == "no" and item.get("state") == "Uncertain" and "disagree" in item["reason"]:
            notes[label] = item["reason"] + " Verify this separately before grading."
            continue
        if item["detector"] != "yes" or item["decision"] == "yes":
            continue
        full = item["full_image"]["status"].replace("_", " ")
        local = item["clarification"]["status"].replace("_", " ")
        if local == "crop uncertainty" and not trace.get("crop_box"):
            local = "uncertain on the full image"
        if row.get("survey_error"):
            full = "invalid survey response"
        if label in trace.get("classes", ()) and not trace.get("schema_valid"):
            local = "invalid clarification response"
        notes[label] = f"{item['reason']} Full image: {full}. Clarification: {local}."
    return notes


class InspectionJob(EchoGuardJob):
    @staticmethod
    def wait_for_io(server):
        # Keep sampling through the original guard before adding more work.
        row = server.measurements["memory_samples"][-1]
        while row.get("dispatch_paused", row["page_reads_per_sec"] >= 50 or row["page_writes_per_sec"] >= 20):
            progress("Waiting for Windows memory activity to settle")
            sleep(1)
            row = server.sample("before_image_request")

    def request(self, server, row, photo, stage, prompt, limit, **options):
        self.wait_for_io(server)
        progress("Verifying trained adapter" if stage == "adapter_probe" else
                 "Identifying damage" if stage.startswith("detector") else "Checking visible evidence")
        if stage == "physical_clarification":
            # Keep the constrained choices, omit candidate descriptions from the question.
            prompt = ("Examine this view. For each field describe the actual material, shape "
                      "and contact with the surrounding surface in your own words. "
                      "Select uncertain or outside_view and use null for absent detail.")
        # Reuse only an identical image prefix in this upload's single slot.
        # Never reuse a prefix across a crop, adapter change or cold probe.
        if stage != "structured_evidence" and not options.get("adapter_on") and not options.get("probe"):
            options["cache"] = photo == getattr(self, "_base_photo", None)
        reply = super().request(server, row, photo, stage, prompt, limit, **options)
        self._base_photo = None if options.get("adapter_on") or stage == "structured_evidence" else photo
        if getattr(self, "diagnostics", None) is not None:
            self.diagnostics.setdefault("completed_calls", []).append({
                "stage": stage, "seconds": reply["seconds"], "timings": reply.get("timings"),
                "usage": reply.get("usage"), "adapter_on": options.get("adapter_on", False),
                "cache_requested": options.get("cache", False),
            })
        return reply

    def observe(self, path, image):
        progress("Preparing guarded model worker")
        row = {"image": path.name, "requests": [], "checks": {}}
        with self.server("switchable") as server:
            # Share only the lossless transport encoding, never a model answer or a crop.
            row["_full_frame"] = encoded_image(image)
            try:
                attempts = self.guarded_detection(server, row, row["_full_frame"])
                vision = self.evidence(server, row, image, attempts)
                # Last call, with both LoRAs off. Never feed its answer back into screening.
                attempt = photo_estimate.ask(self, server, row)
                return replace(vision, attempts=(*vision.attempts, attempt))
            finally:
                row.pop("_full_frame")

    def guarded_detection(self, server, row, photo):
        """Bracket one detector block with the original three cold probe calls.

        The active probe is already the exact spalling question on this upload.
        Hold every answer until the off/on/off signature check succeeds.
        """
        trace = self.data["switch_probe"] = {"image": row["image"], "requests": []}

        def probe(active):
            return self.request(server, trace, photo, "adapter_probe", question("spalling"), 12,
                                adapter_on=active, probe=True)

        before = probe(False)
        active = probe(True)
        replies = {"spalling": active}
        for label in LABELS:
            if label not in replies:
                replies[label] = self.request(server, row, photo, f"detector_{label}",
                                              question(label), 12, adapter_on=True,
                                              cache=not self.options.cold_detector)
        after = probe(False)
        signatures = [(x["raw"], x.get("logprobs")) for x in (before, active, after)]
        trace["verified_switch"] = signatures[0] == signatures[2] and signatures[0] != signatures[1]
        if not trace["verified_switch"]:
            raise ValueError("The runtime did not demonstrate a reversible change with the adapter switched on.")
        row["requests"].append(active | {"stage": "detector_spalling", "adapter_on": True,
                                         "reused_from": "active_probe"})
        row["predictions"] = {}
        attempts = []
        for label in LABELS:
            raw = replies[label]["raw"]
            answer = parse_answer(label, question(label), raw)
            row["predictions"][label] = answer.answer
            attempts.append(ObservationAttempt(label, raw, answer.response_status,
                                               None if answer.response_status == "parsed" else "Invalid detector answer."))
        return attempts

    def evidence(self, server, row, image, attempts):
        raw = None
        if getattr(getattr(self, "options", None), "evidence_adapter", None):
            raw = self.request(server, row, row["_full_frame"], "structured_evidence",
                               evidence_adapter.PROMPT, 180)["raw"]
        vision = super().evidence(server, row, image, attempts)
        self.screening_notes = screening_notes(row)
        self.conflicts = {}
        if raw is not None:
            vision, self.conflicts = evidence_adapter.reconcile(row, vision, raw)
            self.screening_notes.update(self.conflicts)
        if getattr(self, "diagnostics", None) is not None:
            # Private QA only. Keep the actual prompts, responses and post-echo decisions.
            self.diagnostics["screening"] = {k: row[k] for k in (
                "survey", "survey_error", "predictions", "checks", "evidence_fusion"
            ) if k in row}
            self.diagnostics["screening"]["requests"] = [
                {key: call[key] for key in ("stage", "prompt", "raw", "adapter_on", "finish_reason")}
                for call in row["requests"]
            ]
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
            raw = self.request(server, row, row["_full_frame"], f"attributes_{label}", prompt, 128,
                               schema=ATTRIBUTE_SCHEMA)["raw"]
            attempt = focused_attributes(label, raw, prompt)
            validated.append(replace(attempt, prompt_variant=f"raw_attributes_{label}", raw_response=raw))
            validated.append(attempt)
        return replace(vision, attempts=tuple(validated))


def commit_headroom():
    """Cheap Windows system commit snapshot without starting a paging sampler."""
    import ctypes
    import sys
    if sys.platform != "win32":
        return None

    class PerformanceInfo(ctypes.Structure):
        _fields_ = [("size", ctypes.c_ulong), ("total", ctypes.c_size_t),
                    ("limit", ctypes.c_size_t), ("other", ctypes.c_size_t * 7),
                    ("page_size", ctypes.c_size_t), ("counts", ctypes.c_ulong * 3)]

    info = PerformanceInfo()
    if ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(info), ctypes.sizeof(info)):
        return max(0, info.limit - info.total) * info.page_size
    return None


def memory_advisory():
    """Snapshot only. The worker still enforces every launch and runtime check."""
    import psutil
    available = psutil.virtual_memory().available
    headroom = commit_headroom()
    return {"available_bytes": available, "required_bytes": START_BYTES, "commit_available_bytes": headroom,
            "can_start": available >= START_BYTES and (headroom is None or headroom >= START_BYTES)}


class LocalCPU:
    run_kind = "model"
    inference_mode = "local_cpu_validation"
    model_spec = QWEN_SPEC
    inference_provenance = f"local_validation_q4_k_m_q8_0_switchable_epoch_2_gguf_sha256:{ADAPTER_GGUF_SHA256}"

    def __init__(self, timeout, load_mode="mmap"):
        self.evidence_adapter = None
        if evidence_adapter.FILE.exists():
            self.evidence_adapter = (evidence_adapter.FILE, evidence_adapter.SHA256)
            self.inference_provenance += f"+evidence_gguf_sha256:{evidence_adapter.SHA256}"
        self.timeout = timeout
        self.load_mode = load_mode
        self.diagnostics = None

    def warmup(self):
        if self.evidence_adapter and hash_file(self.evidence_adapter[0]) != self.evidence_adapter[1]:
            raise ValueError("Unexpected evidence adapter checksum.")
        for key in ("windows", "language", "vision"):
            verified(PINS[key])
        if hash_file(ADAPTER_FILE) != ADAPTER_GGUF_SHA256:
            raise ValueError("Unexpected adapter checksum.")
        if len(list((ROOT / "cache" / "b12977-windows-cpu").rglob("llama-server.exe"))) != 1:
            raise ValueError("Missing or ambiguous CPU runtime.")

    def inspect(self, path, retriever):
        options = SimpleNamespace(strategy="switchable", cold_detector=False, compact_cpu=True,
                                  load_mode=self.load_mode, evidence_adapter=self.evidence_adapter, paging_guard=PagingGuard(),
                                  job_timeout=self.timeout, request_timeout=min(45, self.timeout))
        job = InspectionJob(path.parent, options)
        job.diagnostics = self.diagnostics
        pipeline = InspectionPipeline(
            self, retriever=retriever, severity_assessor=assess_target_severity,
            observer=lambda _, image: job.observe(path, image),
            image_loader=lambda photo: prepared_image_with_dimensions(photo, job.config),
        )
        try:
            report = pipeline.inspect(path)
        except MemoryError as exc:
            if self.diagnostics is not None:
                self.diagnostics["stop"] = str(exc)
            raise
        finally:
            if self.diagnostics is not None:
                self.diagnostics["workers"] = job.data["workers"]
                worker = job.data["workers"].get("switchable")
                if worker:
                    self.diagnostics.setdefault("worker_runs", []).append({
                        "startup_seconds": worker.get("startup_seconds"),
                        "samples": worker["memory_samples"],
                    })
        if report.target_review and getattr(job, "screening_notes", None):
            pending = tuple(dict.fromkeys((*report.target_review.unresolved_damage_types, *getattr(job, "conflicts", {}))))
            report = replace(report, target_review=replace(report.target_review, screening_notes=job.screening_notes,
                                                           unresolved_damage_types=pending))
        severity = report.visual_severity
        if "identity:" in (report.vision.observation.uncertainty_reason or "") and severity.level != "Uncertain":
            severity = replace(severity, level="Uncertain", rules_fired=("unresolved_identity",),
                               justification="A target indication still requires engineer review.")
        return replace(report, adapter_sha256=ADAPTER_SHA256, image_sha256=hash_file(path),
                       visual_severity=severity, limitations=report.limitations + (
                           "Local validation only. Trained detection and pretrained physical observations "
                           "require engineer verification. Severity is provisional.",))
