"""Paste into the active Phase 13D Colab GPU notebook and run once."""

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

PHASE13E_PACKAGE_SHA256 = "667092542c32e7c6928979f53eeda1b0a8d1e3aa54acc8c39999e5ead6fb1e55"


def existing_path(value, message):
    if isinstance(value, (str, Path)) and Path(value).exists():
        return Path(value).resolve()
    path = Path(input(message).strip()).resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def phase13e_retest():
    training = existing_path(globals().get("run"), "Extracted Phase 12B run directory under /content: ")
    if not (training / "training_results.json").is_file():
        raise FileNotFoundError("Select the directory with training_results.json and the best adapter.")
    baseline_candidates = list(Path("/content").glob("phase13d_bridge_reports_*.json"))
    baseline = existing_path(baseline_candidates[0] if len(baseline_candidates) == 1 else None,
                             "Path to the genuine Phase 13D report JSON: ")
    active_photos = globals().get("photos")
    if not isinstance(active_photos, (list, tuple)) or len(active_photos) != 2:
        active_photos = (None, None)
    photo_paths = [existing_path(value, f"Path to original photo {index}: ")
                   for index, value in enumerate(active_photos, 1)]
    output = Path("/content") / f"phase13e_bridge_reports_{uuid4().hex[:8]}.json"
    with TemporaryDirectory(prefix="bridge-phase13e-") as work:
        print("Upload phase13e_colab.zip.")
        previous = Path.cwd()
        try:
            os.chdir(work)
            uploads = files.upload()
        finally:
            os.chdir(previous)
        if len(uploads) != 1:
            raise ValueError("Upload the Phase 13E source ZIP only.")
        source = next(iter(uploads.values()))
        if sha256(source).hexdigest() != PHASE13E_PACKAGE_SHA256:
            raise ValueError("The Phase 13E ZIP did not match its release checksum.")
        with ZipFile(BytesIO(source)) as archive:
            archive.extractall(work)
        subprocess.run(
            [sys.executable, "-u", "-m", "experiments.cloud.phase13c.retest",
             "--training-dir", str(training), "--cache", "/content/phase11g-qwen-cache",
             "--output", str(output), "--original-export", str(baseline), *map(str, photo_paths)],
            cwd=work, check=True,
        )
    files.download(str(output))


phase13e_retest()
