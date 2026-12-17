"""Paste this one cell into the already working Phase 13C Colab GPU runtime."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
from zipfile import ZipFile
import os
import subprocess
import sys

from google.colab import files

PACKAGE_SHA256 = "1572a05c2a8b35dda59b50475926de2f5de9eb9a216e7bf30dd342f8e018b6a4"


def existing_path(value, message):
    if isinstance(value, (str, Path)) and Path(value).exists():
        return Path(value).resolve()
    path = Path(input(message).strip()).resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def phase13d_retest():
    training = existing_path(globals().get("run"), "Path to extracted Phase 12B run under /content: ")
    latest = globals().get("report_path", "/content/phase13c_bridge_reports_9acc7736.json")
    previous_report = existing_path(latest, "Path to genuine Phase 13C report JSON: ")
    active_photos = globals().get("photos")
    if not isinstance(active_photos, (list, tuple)) or len(active_photos) != 2:
        active_photos = (None, None)
    photo_paths = [existing_path(value, f"Path to original photo {index}: ")
                   for index, value in enumerate(active_photos, 1)]
    if not (training / "training_results.json").is_file():
        raise FileNotFoundError("Select the run directory containing training_results.json and the best adapter.")

    output = Path("/content") / f"phase13d_bridge_reports_{uuid4().hex[:8]}.json"
    with TemporaryDirectory(prefix="bridge-phase13d-") as work:
        print("Upload phase13d_colab.zip.")
        previous = Path.cwd()
        try:
            os.chdir(work)
            uploads = files.upload()
        finally:
            os.chdir(previous)
        if len(uploads) != 1:
            raise ValueError("Upload the source ZIP only.")
        source = next(iter(uploads.values()))
        if sha256(source).hexdigest() != PACKAGE_SHA256:
            raise ValueError("The uploaded Phase 13D source ZIP did not match the release checksum.")
        with ZipFile(BytesIO(source)) as archive:
            archive.extractall(work)
        subprocess.run(
            [sys.executable, "-u", "-m", "experiments.cloud.phase13c.retest",
             "--training-dir", str(training), "--cache", "/content/phase11g-qwen-cache",
             "--output", str(output), "--original-export", str(previous_report), *map(str, photo_paths)],
            cwd=work, check=True,
        )
    files.download(str(output))


phase13d_retest()
