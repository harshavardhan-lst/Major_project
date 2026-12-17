"""Phase 14F semantic validation with a separate guard against copied question text."""

import argparse
from datetime import datetime, timezone
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
from threading import Thread

from experiments.phase14c.artifacts import hash_file
from experiments.phase14e.fusion import assemble
from experiments.phase14e.validate import unfinished
from experiments.phase14f.validate import OUT, POLICY_FILES as FIRST_POLICY_FILES, SemanticJob
from src.bridge_inspection.vision.inspection import ObservationAttempt

POLICY_FILES = (*FIRST_POLICY_FILES, "experiments/phase14f/criteria_v2.json", "experiments/phase14f/validate_v2.py")
FILLER = frozenset("a an the of is are that there area visible visibly".split())


def overlap(cue, prompt):
    def meaningful(text):
        return [word for word in re.findall(r"[a-z]+", text.casefold()) if word not in FILLER]
    words, question = meaningful(cue), meaningful(prompt)
    length = SequenceMatcher(None, words, question, autojunk=False).find_longest_match().size
    return {"matched_words": length, "cue_words": len(words), "fraction": length / max(1, len(words))}


def copied_prompt(cue, prompt):
    match = overlap(cue, prompt)
    return match["matched_words"] >= 7 and match["fraction"] >= 0.8


def withhold_echoes(row):
    requests = {r["stage"]: r for r in row["requests"]}
    held = set()
    for label, result in row["evidence_fusion"].items():
        if result["decision"] != "yes":
            continue
        source = ("blind_survey" if result["full_image"]["status"] == "positive_visual_support"
                  else "physical_clarification")
        if source not in requests or not copied_prompt(result["evidence"], requests[source]["prompt"]):
            continue
        result["evidence_integrity"] = {"status": "prompt_echo", "source": source,
                                        **overlap(result["evidence"], requests[source]["prompt"])}
        result.update(state="Uncertain", decision="uncertain", evidence=None,
                      reason="The cue repeats the question's generic description without an independent physical observation.")
        held.add(label)
    return held


class EchoGuardJob(SemanticJob):
    def evidence(self, server, row, image, attempts):
        vision = super().evidence(server, row, image, attempts)
        held = withhold_echoes(row)
        if not held:
            return vision
        source_attempts = tuple(
            ObservationAttempt(item.prompt_variant, item.raw_response, "fallback", "Prompt echo withheld.")
            if item.prompt_variant.removeprefix("evidence_") in held and item.prompt_variant.startswith("evidence_") else item
            for item in vision.attempts
        )
        return assemble(row["survey"], row["evidence_fusion"], source_attempts)

    def inspect(self, server, path, row, attempts):
        super().inspect(server, path, row, attempts)
        report = row["report"]
        report["inference_provenance"] = report["inference_provenance"].replace("phase14f_", "phase14f_v2_", 1)


def manifest(cohort):
    return {"cohort_sha256": hash_file(cohort), "policy_files": {name: hash_file(Path(name)) for name in POLICY_FILES}}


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
        if not options.cohort or options.photos or options.protocol:
            parser.error("Freezing requires only a cohort and a new freeze file.")
        contents = {"at_utc": datetime.now(timezone.utc).isoformat(), "digests": manifest(options.cohort),
                    "references_sha256": hash_file(options.cohort.with_name("references.json"))}
        with options.freeze.open("x", encoding="utf-8") as stream:
            json.dump(contents, stream, indent=2)
        return 0
    if options.cohort and options.protocol and not options.photos:
        frozen = json.loads(options.protocol.read_bytes())
        if frozen["digests"] != manifest(options.cohort):
            parser.error("The frozen policy or cohort changed.")
        rows = json.loads(options.cohort.read_bytes())["images"]
        paths = [options.cohort.parent / row["image_path"] for row in rows]
        if any(hash_file(path) != r["sha256"] for path, r in zip(paths, rows, strict=True)):
            parser.error("A frozen image changed.")
        options.photos = unfinished(paths, options.resume_from, options.protocol)
    elif options.cohort or options.protocol or options.resume_from:
        parser.error("Use regression photos or a frozen cohort and its protocol.")
    if not options.photos:
        parser.error("There are no photos to inspect.")
    if not (1 <= options.request_timeout <= 120 and options.request_timeout <= options.job_timeout <= 1800):
        parser.error("Use a request timeout of 1–120 seconds and a job timeout up to 1,800 seconds.")
    options.strategy, options.cold_detector = "switchable", False
    output = options.output or OUT / datetime.now(timezone.utc).strftime("v2-regression-%Y%m%d-%H%M%S-%f")
    output.mkdir(parents=True)
    print(output, flush=True)
    job = EchoGuardJob(output, options)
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
