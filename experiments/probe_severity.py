"""Targeted, local-only follow-up to replay_severity, one incomplete observation per class."""
from datetime import datetime
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import psutil

from backend.local_cpu import ATTRIBUTE_SCHEMA, attribute_prompt, encoded_image, prepared_image_with_dimensions
from experiments.replay_severity import replay
from experiments.resume_assessment import (
    CheckpointJob, MappedServer, guarded_runtime, hash_file, record_digest, write_once,
)


def main():
    base = Path("outputs/assessment-v1")
    folder = base / "independent"
    paths = {x["sha256"]: folder / x["image_path"]
             for x in json.loads((folder / "cohort.json").read_bytes())["images"]}
    audit = max(base.glob("severity-audit-*.json"))
    chosen = {}
    for case in sorted(json.loads(audit.read_bytes())["cases"], key=lambda x: len(x["findings"])):
        if case["view"] != "clear" or case["unresolved"]:
            continue
        for finding in case["findings"]:
            if finding["focused"] and finding["after"]["visual_severity"]["level"] == "Uncertain":
                chosen.setdefault(finding["after"]["damage_type"], case["sha256"])
    if not chosen:
        raise ValueError("No unresolved focused observations")
    if any(p.info["name"] == "llama-server.exe" for p in psutil.process_iter(["name"])):
        raise RuntimeError("An inference worker is already running")
    rows = {}
    for sha in chosen.values():
        source = json.loads((base / "checkpoints" / (sha + ".json")).read_bytes())
        row, = source["images"]
        if (hash_file(paths[sha]) != sha or row["sha256"] != sha or record_digest(source) != source["record_sha256"]
                or source["protocol_sha256"] != hash_file(folder / "protocol.json")):
            raise ValueError("Development input changed")
        rows[sha] = row
    directory = base / datetime.now().strftime("focused-%Y%m%d-%H%M%S")
    directory.mkdir()
    job = CheckpointJob(directory, SimpleNamespace(strategy="switchable", cold_detector=False,
                                                  job_timeout=180, request_timeout=45))
    job.data.update(audit=hash_file(audit), selected=chosen, schema=ATTRIBUTE_SCHEMA)
    try:
        with patch.object(guarded_runtime, "LocalServer", MappedServer), job.server("switchable") as server:
            job.attest_switch(server, paths[next(iter(chosen.values()))])
            for label, sha in chosen.items():
                data = {"image": sha, "requests": []}
                image, _ = prepared_image_with_dimensions(paths[sha], job.config)
                with image:
                    photo = encoded_image(image)
                job.request(server, data, photo, "attributes_" + label, attribute_prompt(label, structured=True),
                            128, schema=ATTRIBUTE_SCHEMA)
                # Replace one focused response only. No reference labels enter the worker.
                data["result"] = replay(rows[sha], {label: data["requests"][0]})[0]
                write_once(directory / (label + ".json"), data)
        job.data["status"] = "completed"
    except Exception as error:
        job.data["error"] = str(error)
        raise
    finally:
        write_once(directory / "worker.json", job.data)


if __name__ == "__main__":
    main()
