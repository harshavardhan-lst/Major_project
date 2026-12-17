"""Run Phase 14E locally using the guarded Phase 14D worker."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from threading import Thread

from experiments.phase14b.cpu_smoke import ROOT
from experiments.phase14c.artifacts import hash_file
from experiments.phase14d.evidence import (
    LABELS, SURVEY_PROMPT, SURVEY_SCHEMA, attr_attempt, crop_region, encoded_image, validate_survey,
)
from experiments.phase14d.validate import Job
from experiments.phase14e.fusion import (
    CROP_SCHEMA, assemble, assess_cue, fuse, new_crop_prompt, parse_crop,
)
from src.bridge_inspection.vision.inspection import ObservationAttempt
from src.bridge_inspection.vision.target_assessment import _read_attributes

POLICY_FILES = (
    "experiments/phase14e/criteria.json", "experiments/phase14e/fusion.py", "experiments/phase14e/validate.py",
    "experiments/phase14e/score.py",
    "experiments/phase14d/evidence.py", "experiments/phase14d/validate.py", "experiments/phase14c/validate.py",
    "src/bridge_inspection/vision/target_assessment.py", "src/bridge_inspection/vision/severity.py",
)
OUT = ROOT.parent / "phase14e"


def frozen_policy(cohort):
    return {"cohort_sha256": hash_file(cohort), "policy_files": {name: hash_file(Path(name)) for name in POLICY_FILES}}


def verify_cohort(cohort, protocol):
    frozen = json.loads(protocol.read_bytes())
    if frozen["digests"] != frozen_policy(cohort):
        raise ValueError("The frozen evaluation code or cohort has changed.")
    rows = json.loads(cohort.read_bytes())["images"]
    photos = [(cohort.parent / row["image_path"], row["sha256"]) for row in rows]
    if not all(hash_file(path) == checksum for path, checksum in photos):
        raise ValueError("A frozen evaluation photograph has changed.")
    return [path for path, _ in photos]


def unfinished(photos, prior_runs, protocol):
    done = set()
    valid = {hash_file(path) for path in photos}
    for record in prior_runs:
        previous = json.loads(record.read_bytes())
        if previous["protocol_sha256"] != hash_file(protocol):
            raise ValueError("A resume file used a different frozen protocol.")
        for row in previous["images"]:
            if row["sha256"] not in valid or row["sha256"] in done:
                raise ValueError("A resume file contains an unexpected or duplicate completed image.")
            if row.get("report"):
                done.add(row["sha256"])
    return [path for path in photos if hash_file(path) not in done]


class FusionJob(Job):
    def evidence(self, server, row, image, attempts):
        reply = self.request(server, row, encoded_image(image), "blind_survey", SURVEY_PROMPT, 260, schema=SURVEY_SCHEMA)
        try:
            survey = validate_survey(reply["raw"])
        except ValueError as exc:
            survey = dict.fromkeys(LABELS) | {"view": "uncertain", "ambiguous": True, "component": None}
            row["survey_error"] = str(exc)
        row["survey"] = survey
        attempts.append(ObservationAttempt("view_quality", survey["view"], "parsed", None))
        candidates = [label for label in LABELS if row["predictions"][label] != "no" and survey[label]
                      and assess_cue(label, survey[label]["cue"]) not in ("negative_observation", "contradictory_visual_evidence")]
        # Spend the two regional checks on indications with the weakest full-frame support first.
        candidates.sort(key=lambda label: assess_cue(label, survey[label]["cue"]) == "positive_visual_support")
        crops = {}
        for label in candidates[:2]:
            crop, box = crop_region(image, survey[label]["region"])
            with crop:
                response = self.request(server, row, encoded_image(crop), f"crop_{label}", new_crop_prompt(label),
                                        100, schema=CROP_SCHEMA)
            try:
                crops[label] = parse_crop(response["raw"])
                row["checks"][label] = {"crop_box": box, "schema_valid": True}
            except ValueError as exc:
                row["checks"][label] = {"crop_box": box, "schema_valid": False, "reason": str(exc)}

        decisions = {label: fuse(label, row["predictions"][label], survey, crops.get(label)) for label in LABELS}
        for label, result in decisions.items():
            if result["evidence"]:
                attempts.append(ObservationAttempt(f"evidence_{label}", result["evidence"], "parsed", None))
            if result["evidence"] and result["crop"]["status"] == "positive_visual_support":
                value = crops[label]
                lines = (f"Extent: uncertain\nLocation: {value['location'] or 'uncertain'}\n"
                         f"Appearance: {value['appearance']}\nEvidence: {value['cue']}")
                attempts.append(attr_attempt(label, lines, _read_attributes(label, lines)[1]))
        row["evidence_fusion"] = decisions
        return assemble(survey, decisions, attempts)

    def inspect(self, server, path, row, attempts):
        super().inspect(server, path, row, attempts)
        report = row["report"]
        report["inference_provenance"] = report["inference_provenance"].replace("phase14d_", "phase14e_", 1)
        report["evidence_fusion"] = row["evidence_fusion"]
        if report["visual_severity"]["level"] != "Uncertain":
            report["visual_severity"].update(level="Uncertain", rules_fired=["full_component_extent_unresolved"],
                                             justification="The views do not establish full-component damage extent.")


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
    options = parser.parse_args()
    if options.freeze:
        if not options.cohort or options.protocol or options.photos:
            parser.error("Freezing requires a cohort and a new freeze file.")
        with options.freeze.open("x", encoding="utf-8") as stream:
            json.dump({"at_utc": datetime.now(timezone.utc).isoformat(), "digests": frozen_policy(options.cohort),
                       "references_sha256": hash_file(options.cohort.with_name("references.json"))}, stream, indent=2)
        return 0
    if options.cohort and options.protocol and not options.photos:
        options.photos = verify_cohort(options.cohort, options.protocol)
        if options.resume_from:
            options.photos = unfinished(options.photos, options.resume_from, options.protocol)
            if not options.photos:
                parser.error("Every image in the frozen cohort is already complete.")
    elif not options.photos or options.cohort or options.protocol:
        parser.error("Provide regression photos or a frozen cohort and its protocol.")
    elif options.resume_from:
        parser.error("Resuming requires a frozen cohort and protocol.")
    if not (1 <= options.request_timeout <= 120 and options.request_timeout <= options.job_timeout <= 1800):
        parser.error("Request timeout must be 1–120 seconds and job timeout up to 1,800 seconds.")
    options.strategy, options.cold_detector = "switchable", False
    output = options.output or OUT / datetime.now(timezone.utc).strftime("regression-%Y%m%d-%H%M%S-%f")
    output.mkdir(parents=True)
    print(output, flush=True)
    job = FusionJob(output, options)
    job.data["protocol_sha256"] = hash_file(options.protocol) if options.protocol else None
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
