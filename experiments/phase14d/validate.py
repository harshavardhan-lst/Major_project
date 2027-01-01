"""Private CPU inspection job with selective LoRA, progress and cancellation."""

import argparse
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
from threading import Event, Thread
from time import monotonic

from experiments.cloud.phase12a.conversion import question
from experiments.cloud.phase12a.model_io import CONFIG, prepared_image_with_dimensions
from experiments.phase14b.cpu_smoke import PINS, ROOT, verified
from experiments.phase14c.artifacts import ADAPTER_SHA256, MODEL_DIR, hash_file, verify_installed
from experiments.phase14c.validate import LocalServer
from experiments.phase14d.evidence import (
    CROP_SCHEMA, LABELS, SURVEY_PROMPT, SURVEY_SCHEMA, adds_detail, assemble, attr_attempt, crop_prompt,
    crop_region, encoded_image, material_cue, validate_crop, validate_survey,
)
from src.bridge_inspection.pipeline import InspectionPipeline
from src.bridge_inspection.reporting.inspection import render_json
from src.bridge_inspection.vision.decomposed import parse_answer
from src.bridge_inspection.vision.inspection import ObservationAttempt
from src.bridge_inspection.vision.remote_contract import QWEN_SPEC
from src.bridge_inspection.vision.target_assessment import assess_target_severity

OUT = ROOT.parent / "phase14d"
ADAPTER_FILE = OUT / "adapter_epoch_2-f16.gguf"
ADAPTER_GGUF_SHA256 = "8cd2bd4c3ea9ddbdd7af3c5ebccdb55be68e60f724135f9eeddc6094e365b6e1"


class Job:
    def __init__(self, directory, options):
        self.directory, self.options = directory, options
        self.cancel = Event()
        self.deadline = monotonic() + options.job_timeout
        self.config = json.loads(CONFIG.read_bytes())
        self.data = {"status": "incomplete", "strategy": options.strategy, "images": [], "workers": {},
                     "settings": {"request_timeout": options.request_timeout, "job_timeout": options.job_timeout,
                                  "detector_cache": not options.cold_detector, "adapter_sha256": ADAPTER_SHA256}}

    def emit(self, stage, **details):
        event = {"at_utc": datetime.now(timezone.utc).isoformat(), "stage": stage} | details
        with (self.directory / "progress.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(event) + "\n")
        print(json.dumps(event), flush=True)

    def check(self):
        if self.cancel.is_set() or (self.directory / "cancel").exists():
            raise InterruptedError("Cancellation requested.")
        if monotonic() >= self.deadline:
            raise TimeoutError("The local inspection job reached its configured deadline.")

    @contextmanager
    def server(self, kind):
        self.check()
        measurements = {"memory_samples": []}
        self.data["workers"][kind] = measurements
        verified(PINS["windows"])
        exe, = (ROOT / "cache" / "b12977-windows-cpu").rglob("llama-server.exe")
        files = (verify_installed(MODEL_DIR) if kind == "merged_detector" else
                 tuple(verified(PINS[key]) for key in ("language", "vision")))
        args = ()
        if kind == "switchable":
            if hash_file(ADAPTER_FILE) != ADAPTER_GGUF_SHA256:
                raise ValueError("The converted epoch-2 adapter failed SHA-256 verification.")
            paths = [ADAPTER_FILE]
            extra = getattr(self.options, "evidence_adapter", None)
            if extra:
                if hash_file(extra[0]) != extra[1]:
                    raise ValueError("Unexpected evidence adapter checksum.")
                paths.append(extra[0])
            args = tuple(arg for path in paths for arg in ("--lora", str(path))) + ("--lora-init-without-apply",)
        self.emit("starting_worker", worker=kind)
        compact = getattr(self.options, "compact_cpu", False)
        if compact:
            # One upload per worker. Avoid a second repacked copy and cross-request prompt storage.
            mode = getattr(self.options, "load_mode", "mmap")
            if mode not in ("mmap", "none"):
                raise ValueError("Unsupported CPU load mode")
            args += ("--load-mode", mode, "--no-repack", "--cache-ram", "0")
        server = LocalServer(exe, *files, self.directory / f"{kind}.log", measurements, mmap=compact,
                             arguments=args, check_cancel=self.check, request_timeout=self.options.request_timeout)
        server.guard = getattr(self.options, "paging_guard", None)
        with server.running():
            if kind == "switchable":
                loaded = server.request("/lora-adapters", timeout=2)
                measurements["adapter_startup_listing"] = loaded
                expected = list(enumerate(paths))
                if [(x["id"], Path(x["path"])) for x in loaded] != expected:
                    raise ValueError("Unexpected runtime LoRA inventory.")
                server.request("/lora-adapters", payload=[{"id": i, "scale": 0.0} for i, _ in expected], timeout=5)
                disabled = server.request("/lora-adapters", timeout=2)
                if ([(x["id"], Path(x["path"])) for x in disabled] != expected
                        or any(x["scale"] != 0 for x in disabled)):
                    raise ValueError("The runtime did not confirm that the global adapter was disabled.")
                measurements["loaded_adapter"] = disabled[0]
            self.emit("worker_ready", worker=kind, seconds=measurements["startup_seconds"])
            yield server
        self.emit("worker_stopped", worker=kind)

    def request(self, server, row, photo, stage, prompt, limit, *, adapter_on=False, cache=False, schema=None, probe=False):
        self.check()
        options = {"cache_prompt": cache}
        if self.options.strategy == "switchable":
            options["lora"] = [{"id": 0, "scale": int(adapter_on)}]
            if getattr(self.options, "evidence_adapter", None):
                evidence = stage == "structured_evidence"
                if evidence and (adapter_on or cache):
                    raise ValueError("Evidence requires an isolated adapter and fresh context.")
                options["lora"].append({"id": 1, "scale": int(evidence)})
        if schema:
            options["response_format"] = {"type": "json_schema", "schema": schema}
        if probe:
            options.update(logprobs=True, top_logprobs=3)
        reply = server.generate(photo, prompt, limit, stage, options=options)
        row["requests"].append(reply | {"stage": stage, "adapter_on": adapter_on, "cache_requested": cache})
        self.emit("reply_received", image=row["image"], question=stage, seconds=round(reply["seconds"], 3))
        return reply

    def attest_switch(self, server, path):
        record = self.data["switch_probe"] = {"image": path.name, "requests": []}
        image, _ = prepared_image_with_dimensions(path, self.config)
        with image:
            photo = encoded_image(image)
        for scale in (False, True, False):
            self.request(server, record, photo, "adapter_probe", question("spalling"), 12, adapter_on=scale, probe=True)
        before, active, after = record["requests"]
        def signature(reply):
            return reply["raw"], reply.get("logprobs")
        record["verified_switch"] = signature(before) == signature(after) and signature(before) != signature(active)
        if not record["verified_switch"]:
            raise ValueError("The runtime did not demonstrate a reversible change with the adapter switched on.")

    def detect(self, server, path, row):
        image, _ = prepared_image_with_dimensions(path, self.config)
        with image:
            photo = encoded_image(image)
        starting = monotonic()
        decisions, attempts = {}, []
        for index, label in enumerate(LABELS):
            prompt = question(label)
            reply = self.request(server, row, photo, f"detector_{label}", prompt, 12, adapter_on=True,
                                 cache=bool(index and not self.options.cold_detector))
            parsed = parse_answer(label, prompt, reply["raw"])
            decisions[label] = parsed.answer
            attempts.append(ObservationAttempt(label, reply["raw"], parsed.response_status,
                                               None if parsed.response_status == "parsed" else "Invalid detector answer."))
        row["detection_seconds"] = monotonic() - starting
        row["predictions"] = decisions
        return attempts

    def evidence(self, server, row, image, attempts):
        reply = self.request(server, row, encoded_image(image), "blind_survey", SURVEY_PROMPT, 260, schema=SURVEY_SCHEMA)
        try:
            survey = validate_survey(reply["raw"])
        except ValueError as exc:
            survey = dict.fromkeys(LABELS) | {"view": "uncertain", "ambiguous": True, "component": None}
            row["survey_error"] = str(exc)
        row["survey"] = survey
        attempts.append(ObservationAttempt("view_quality", survey["view"], "parsed", None))
        accepted = {}
        for label, answer in row["predictions"].items():
            if answer != "yes":
                continue
            mark = survey[label]
            cue, reason = material_cue(label, mark["cue"] if mark else None)
            if not cue:
                row["checks"][label] = {"status": "unresolved", "reason": reason}
                continue
            crop, box = crop_region(image, mark["region"])
            with crop:
                response = self.request(server, row, encoded_image(crop), f"crop_{label}", crop_prompt(label),
                                        120, schema=CROP_SCHEMA)
            try:
                close_cue, lines, issue = validate_crop(label, response["raw"])
                json_valid = True
            except ValueError as exc:
                close_cue, lines, issue = None, None, str(exc)
                json_valid = False
            if close_cue and not adds_detail(cue, close_cue):
                close_cue, lines, issue = None, None, "The crop response only repeated the survey words."
            row["checks"][label] = {"status": "corroborated" if close_cue else "unresolved", "crop_box": box,
                                     "reason": issue, "attribute_json_valid": json_valid, "crop_cue": close_cue}
            if close_cue:
                accepted[label] = cue
                attempts.append(ObservationAttempt(f"evidence_{label}", cue, "parsed", None))
                attempts.append(attr_attempt(label, lines, issue))
        return assemble(row["predictions"], survey, accepted, attempts)

    def inspect(self, server, path, row, attempts):
        class Backend:
            run_kind = "model"
            inference_mode = "local_cpu_validation"
            model_spec = QWEN_SPEC
            inference_provenance = f"phase14d_{self.options.strategy}_adapter_sha256:{ADAPTER_SHA256}"

        pipeline = InspectionPipeline(Backend(), severity_assessor=assess_target_severity,
                                      observer=lambda _, image: self.evidence(server, row, image, attempts),
                                      image_loader=lambda photo: prepared_image_with_dimensions(photo, self.config))
        started = monotonic()
        report = pipeline.inspect(path)
        if "identity:" in (report.vision.observation.uncertainty_reason or "") and report.visual_severity.level != "Uncertain":
            report = replace(report, visual_severity=replace(
                report.visual_severity, level="Uncertain", rules_fired=("unresolved_identity",),
                justification="At least one possible indication still needs independent review.",
            ))
        row["report"] = json.loads(render_json(report))
        row["evidence_seconds"] = monotonic() - started
        row["inspection_seconds"] = row["detection_seconds"] + row["evidence_seconds"]
        self.emit("image_completed", image=row["image"], seconds=round(row["inspection_seconds"], 3))

    def run(self):
        started = monotonic()
        try:
            paths = self.options.photos
            self.data["images"] = [{"image": path.name, "sha256": hash_file(path), "requests": [], "checks": {}}
                                   for path in paths]
            if len({row["sha256"] for row in self.data["images"]}) != len(paths):
                raise ValueError("The job received duplicate photo content.")
            cases = list(zip(paths, self.data["images"], strict=True))
            if self.options.strategy == "switchable":
                with self.server("switchable") as server:
                    self.attest_switch(server, paths[0])
                    for path, row in cases:
                        self.inspect(server, path, row, self.detect(server, path, row))
            else:
                with self.server("merged_detector") as server:
                    decisions = [self.detect(server, path, row) for path, row in cases]
                with self.server("base_evidence") as server:
                    for (path, row), attempts in zip(cases, decisions, strict=True):
                        self.inspect(server, path, row, attempts)
            self.data["status"] = "completed"
        except (OSError, ValueError, KeyError, RuntimeError, MemoryError) as exc:
            self.data.update(status="cancelled" if isinstance(exc, InterruptedError) else "stopped",
                             error=f"{type(exc).__name__}: {exc}")
        finally:
            self.data["elapsed_seconds"] = monotonic() - started
            with (self.directory / "results.json").open("x", encoding="utf-8") as file:
                json.dump(self.data, file, indent=2, ensure_ascii=False)
            self.emit(self.data["status"], error=self.data.get("error"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photos", type=Path, nargs="+")
    parser.add_argument("--strategy", choices=("switchable", "sequential"), default="switchable")
    parser.add_argument("--request-timeout", type=float, default=45)
    parser.add_argument("--job-timeout", type=float, default=600)
    parser.add_argument("--cold-detector", action="store_true")
    options = parser.parse_args()
    if not (1 <= options.request_timeout <= 120 and options.request_timeout <= options.job_timeout <= 1800):
        parser.error("Use a request timeout of 1–120 seconds and a job timeout up to 1,800 seconds.")
    output = OUT / datetime.now(timezone.utc).strftime("validation-%Y%m%d-%H%M%S-%f")
    output.mkdir(parents=True)
    print(output, flush=True)
    job = Job(output, options)
    worker = Thread(target=job.run)
    worker.start()
    try:
        while worker.is_alive():
            worker.join(timeout=0.5)
    except KeyboardInterrupt:
        job.cancel.set()
        worker.join()
    return 0 if job.data["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
