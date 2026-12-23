"""Frozen, offline website assessment with a single guarded worker and separate scoring."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from backend.local_cpu import InspectionJob
from experiments.phase14c.artifacts import hash_file
from experiments.phase14d.validate import Job
from experiments.phase14e.validate import unfinished
from experiments.phase14f.validate_v2 import manifest


class AssessmentJob(InspectionJob):
    def inspect(self, server, path, row, attempts):
        # Phase 14E forced Uncertain for crops. Apply the website observer and full-frame rubric.
        Job.inspect(self, server, path, row, attempts)
        row["report"]["inference_provenance"] = "assessment_v1_" + row["report"]["inference_provenance"]


def protocol(folder):
    cohort = folder / "cohort.json"
    files = ["backend/local_cpu.py", "experiments/assessment.py", "experiments/assessment_criteria.json",
             "src/bridge_inspection/vision/severity_attributes.py", "src/bridge_inspection/pipeline.py",
             "src/bridge_inspection/reporting/comparison.py", "backend/comparison.py"]
    digests = manifest(cohort)
    if (folder.parent / "criteria.json").is_file():
        digests["evaluation_criteria_sha256"] = hash_file(folder.parent / "criteria.json")
        files.extend(["experiments/resume_assessment.py", "backend/visual_review.py",
                      "src/bridge_inspection/retrieval/retriever.py", "backend/service.py"])
    digests["policy_files"].update({name: hash_file(Path(name)) for name in files})
    return {"digests": digests, "references_sha256": hash_file(folder / "references.json")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume-from", type=Path, action="append", default=[])
    args = parser.parse_args()
    frozen = args.folder / "protocol.json"
    current = protocol(args.folder)
    if args.freeze:
        with frozen.open("x") as stream:
            json.dump(current, stream, indent=2)
        return
    if not args.output or json.loads(frozen.read_bytes()) != current:
        parser.error("Supply a new output path and the unchanged frozen evaluation.")
    records = json.loads((args.folder / "cohort.json").read_bytes())["images"]
    paths = [args.folder / row["image_path"] for row in records]
    if any(hash_file(path) != row["sha256"] for path, row in zip(paths, records, strict=True)):
        parser.error("Cohort image checksum mismatch.")
    paths = unfinished(paths, args.resume_from, frozen)
    if not paths:
        parser.error("All photos were already processed.")
    args.output.mkdir(parents=True)
    options = SimpleNamespace(photos=paths, strategy="switchable", cold_detector=False,
                              request_timeout=45, job_timeout=1800)
    job = AssessmentJob(args.output, options)
    job.data["protocol_sha256"] = hash_file(frozen)
    job.run()
    return int(job.data["status"] != "completed")


if __name__ == "__main__":
    raise SystemExit(main())
