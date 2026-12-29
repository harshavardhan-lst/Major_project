"""Phase 14F commands using the guarded, switchable Phase 14D worker."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from threading import Thread

from experiments.phase14b.cpu_smoke import ROOT
from experiments.phase14c.artifacts import hash_file
from experiments.phase14d.evidence import LABELS, SURVEY_PROMPT, SURVEY_SCHEMA, encoded_image, validate_survey
from experiments.phase14e.fusion import assemble
from experiments.phase14e.validate import FusionJob, POLICY_FILES as PRIOR_POLICY_FILES, unfinished
from experiments.phase14f.semantic import (
    clarification_prompt, clarification_schema, decide, parse_clarification, read_observation,
)
from src.bridge_inspection.vision.inspection import ObservationAttempt

OUT = ROOT.parent / "phase14f"
POLICY_FILES = (*PRIOR_POLICY_FILES, "experiments/phase14e/cohort.py", "experiments/phase14f/criteria.json",
                "experiments/phase14f/semantic.py", "experiments/phase14f/validate.py")


def frozen_policy(cohort):
    return {"cohort_sha256": hash_file(cohort), "policy_files": {name: hash_file(Path(name)) for name in POLICY_FILES}}


def targeted_box(image, labels, survey):
    """Widen only material-loss or exposed-bar crops with consistent vertical location cues."""
    if not set(labels) <= {"spalling", "exposed_reinforcement"} or any(not survey[label] for label in labels):
        return None
    marks = [survey[label] for label in labels]
    regions = {mark["region"] for mark in marks}
    if len(regions) != 1:
        return None
    region, = regions
    anchors = {"upper": r"\b(?:upper|top)\b", "middle": r"\b(?:middle|cent(?:er|re)|central)\b",
               "lower": r"\b(?:lower|bottom|base)\b"}[region]
    if not all(re.search(anchors, mark["cue"], re.I) for mark in marks):
        return None
    low, high = {"upper": (0, 0.68), "middle": (0.15, 0.85), "lower": (0.32, 1)}[region]
    return 0, int(image.height * low), image.width, max(1, round(image.height * high))


class SemanticJob(FusionJob):
    def evidence(self, server, row, image, attempts):
        photo = row.get("_full_frame") or encoded_image(image)
        reply = self.request(server, row, photo, "blind_survey", SURVEY_PROMPT, 260, schema=SURVEY_SCHEMA)
        try:
            survey = validate_survey(reply["raw"])
        except ValueError as exc:
            survey = dict.fromkeys(LABELS) | {"view": "uncertain", "ambiguous": True, "component": None}
            row["survey_error"] = str(exc)
        row["survey"] = survey
        attempts.append(ObservationAttempt("view_quality", survey["view"], "parsed", None))

        statuses = {label: read_observation(label, survey[label]["cue"] if survey[label] else None)["status"] for label in LABELS}
        candidates = [label for label in LABELS if row["predictions"][label] == "yes"
                      and statuses[label] not in ("positive_visual_support", "negative_observation", "contradictory_visual_evidence")]
        # Established full-image findings consume no budget. Put a visually marked unresolved class first.
        candidates.sort(key=lambda label: statuses[label] == "no_indication")
        checking = candidates[:2]
        focused = {}
        if checking:
            box = targeted_box(image, checking, survey)
            if box:
                with image.crop(box) as crop:
                    focus = encoded_image(crop)
            else:
                focus = photo
            observation = self.request(server, row, focus, "physical_clarification", clarification_prompt(checking, bool(box)),
                                       120, schema=clarification_schema(checking))
            trace = {"classes": checking, "crop_box": box, "schema_valid": True}
            try:
                focused = parse_clarification(observation["raw"], checking)
            except ValueError as exc:
                trace.update(schema_valid=False, reason=str(exc))
            row["checks"]["physical_clarification"] = trace

        decisions = {label: decide(label, row["predictions"][label], survey, focused.get(label)) for label in LABELS}
        for label, result in decisions.items():
            if result["evidence"]:
                attempts.append(ObservationAttempt(f"evidence_{label}", result["evidence"], "parsed", None))
        row["evidence_fusion"] = decisions
        # Full-component extent remains unresolved. Physical-feature fields do not imply a severity grade.
        return assemble(survey, decisions, attempts)

    def inspect(self, server, path, row, attempts):
        super().inspect(server, path, row, attempts)
        report = row["report"]
        report["inference_provenance"] = report["inference_provenance"].replace("phase14e_", "phase14f_", 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photos", type=Path, nargs="*")
    parser.add_argument("--cohort", type=Path)
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--resume-from", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--job-timeout", type=float, default=850)
    parser.add_argument("--request-timeout", type=float, default=45)
    args = parser.parse_args()
    if args.freeze:
        if not args.cohort or args.photos or args.protocol:
            parser.error("Freezing requires only a cohort and a new freeze file.")
        manifest = {"at_utc": datetime.now(timezone.utc).isoformat(), "digests": frozen_policy(args.cohort),
                    "references_sha256": hash_file(args.cohort.with_name("references.json"))}
        with args.freeze.open("x", encoding="utf-8") as stream:
            json.dump(manifest, stream, indent=2)
        return 0
    if args.cohort and args.protocol and not args.photos:
        frozen = json.loads(args.protocol.read_bytes())
        if frozen["digests"] != frozen_policy(args.cohort):
            parser.error("The frozen evaluation code or cohort has changed.")
        rows = json.loads(args.cohort.read_bytes())["images"]
        args.photos = [args.cohort.parent / row["image_path"] for row in rows]
        if any(hash_file(path) != row["sha256"] for path, row in zip(args.photos, rows, strict=True)):
            parser.error("A frozen evaluation photo has changed.")
        args.photos = unfinished(args.photos, args.resume_from, args.protocol)
    elif args.cohort or args.protocol or args.resume_from:
        parser.error("Use regression photos or the frozen cohort and its protocol.")
    if not args.photos:
        parser.error("There are no photos to inspect.")
    if not (1 <= args.request_timeout <= 120 and args.request_timeout <= args.job_timeout <= 1800):
        parser.error("Use a request timeout of 1–120 seconds and a job timeout up to 1,800 seconds.")
    args.strategy, args.cold_detector = "switchable", False
    output = args.output or OUT / datetime.now(timezone.utc).strftime("regression-%Y%m%d-%H%M%S-%f")
    output.mkdir(parents=True)
    print(output, flush=True)
    job = SemanticJob(output, args)
    job.data["protocol_sha256"] = hash_file(args.protocol) if args.protocol else None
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
