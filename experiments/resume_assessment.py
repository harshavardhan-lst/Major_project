"""Resume a frozen assessment on Windows without changing its scoring or model policy."""
import argparse
import hashlib
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from time import monotonic, sleep
from types import SimpleNamespace

from experiments.assessment import AssessmentJob, hash_file, protocol
from experiments.phase14d import validate as guarded_runtime


class MappedServer(guarded_runtime.LocalServer):
    """Select the pinned binary's explicit mmap mode, retaining the inherited guards."""

    def __init__(self, *args, mmap, arguments=(), **kwargs):
        super().__init__(*args, mmap=True, arguments=("--load-mode", "mmap", *arguments), **kwargs)


def write_once(path, data):
    data["record_sha256"] = record_digest(data)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf8") as stream:
        json.dump(data, stream, ensure_ascii=False)
        stream.flush()
        os.fsync(stream.fileno())
    # Windows rename refuses replacement of an existing checkpoint.
    temporary.rename(path)


def record_digest(record):
    content = {key: value for key, value in record.items() if key != "record_sha256"}
    return hashlib.sha256(json.dumps(content, sort_keys=True, ensure_ascii=False).encode("utf8")).hexdigest()


class CheckpointJob(AssessmentJob):
    def detect(self, server, path, row):
        self.offset = len(server.measurements["memory_samples"])
        self.started = monotonic()
        return super().detect(server, path, row)

    def inspect(self, server, path, row, attempts):
        super().inspect(server, path, row, attempts)
        samples = server.measurements["memory_samples"][self.offset:]
        row["wall_seconds"] = monotonic() - self.started
        row["peak_sampled_rss"] = max(r["working_set"] for r in samples)
        row["minimum_available"] = min(r["available_physical_bytes"] for r in samples)
        row["minimum_commit_headroom"] = min(r["commit_limit_bytes"] - r["committed_bytes"] for r in samples)
        destination = self.directory.parent / (row["sha256"] + ".json")
        record = {"protocol_sha256": self.data["protocol_sha256"], "images": [row]}
        write_once(destination, record)
        self.emit("checkpoint", sha256=row["sha256"], checksum=hash_file(destination))

    def attest_switch(self, server, path):
        import psutil
        original_sample = server.sample
        process = psutil.Process(server.process.pid)

        def sample(stage):
            row = original_sample(stage)
            row["working_set"] = process.memory_info().rss
            return row

        server.sample = sample
        super().attest_switch(server, path)


def pending(folder, output):
    frozen = folder / "protocol.json"
    if protocol(folder) != json.loads(frozen.read_bytes()):
        raise ValueError("Frozen protocol mismatch")
    digest = hash_file(frozen)
    rows = json.loads((folder / "cohort.json").read_bytes())["images"]
    hashes = {row["sha256"] for row in rows}
    if len(hashes) != len(rows):
        raise ValueError("Duplicate input")
    receipts = {}
    for log in output.glob("attempt-*/progress.jsonl"):
        for line in log.read_text(encoding="utf8").splitlines():
            event = json.loads(line)
            if event["stage"] == "checkpoint":
                receipts[event["sha256"]] = event["checksum"]
    photos = []
    for item in rows:
        path = folder / item["image_path"]
        sha = item["sha256"]
        if hash_file(path) != sha:
            raise ValueError("Input changed")
        checkpoint = output / (sha + ".json")
        if not checkpoint.exists():
            photos.append(path)
            continue
        data = json.loads(checkpoint.read_bytes())
        row, = data["images"]
        if (data["protocol_sha256"] != digest or row["sha256"] != sha or not row["report"]
                or row["image"] != path.name or row["report"]["run_kind"] != "model"
                or data.get("record_sha256") != record_digest(data)
                or (sha in receipts and hash_file(checkpoint) != receipts[sha])):
            raise ValueError("Invalid checkpoint")
    return photos, digest


def run(folder, output, load_mode="none"):
    output.mkdir(parents=True, exist_ok=True)
    for retry in range(4):
        photos, digest = pending(folder, output)
        if not photos:
            return 0
        if retry:
            sleep(45 * retry)
        if (output / "cancel").exists():
            return 1
        directory = output / datetime.now(timezone.utc).strftime("attempt-%Y%m%d-%H%M%S-%f")
        directory.mkdir()
        job = CheckpointJob(directory, SimpleNamespace(photos=photos, strategy="switchable", cold_detector=False,
                                                       compact_cpu=load_mode == "compact",
                                                       request_timeout=45, job_timeout=1800))
        job.data.update(protocol_sha256=digest, runner_sha256=hash_file(Path(__file__)), load_mode=load_mode)
        job.run()
        if job.data["status"] == "completed":
            return 0
        if not job.data.get("error", "").startswith(("MemoryError:", "TimeoutError:", "OSError:")):
            break
    return 1


if __name__ == "__main__":
    import msvcrt
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--load-mode", choices=("none", "mmap", "compact"), default="none")
    args = parser.parse_args()
    with (args.folder / ".assessment.lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        if args.load_mode == "mmap":
            guarded_runtime.LocalServer = MappedServer
        raise SystemExit(run(args.folder, args.output, args.load_mode))
