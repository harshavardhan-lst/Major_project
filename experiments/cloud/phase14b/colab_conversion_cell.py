# Paste this cell into a private Colab notebook with the Phase 13E Python environment.
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4

from google.colab import files

vision = "q8_0"  # Use "f16" if the Q8_0 export fails or its output fails validation.
content = Path("/content")
run = Path(input("Path of the extracted training run directory: ").strip().strip("\"'")).resolve()
if not (run / "training_results.json").is_file():
    raise FileNotFoundError("Choose the directory containing training_results.json and adapter_epoch_2/.")
with TemporaryDirectory(dir=content) as directory:
    previous = Path.cwd()
    try:
        os.chdir(directory)
        uploaded = files.upload()  # Select only experiments/cloud/phase14b/convert_colab.py.
    finally:
        os.chdir(previous)
    name = "convert_colab.py"
    expected = "a640dec02d8a0af09950709bb0f059e8266c49a8f6438568451fe794938d73a4"
    if set(uploaded) != {name} or sha256(uploaded[name]).hexdigest() != expected:
        raise ValueError("Upload the exact, unmodified Phase 14B convert_colab.py from the repository.")
    script = Path(directory) / name
    output = content / f"phase14b-conversion-{uuid4().hex[:8]}"
    subprocess.run([sys.executable, "-u", str(script), str(run), "--out", str(output),
                    "--vision", vision], check=True)
print(f"Download the two final GGUF files, merge.json and conversion.json from {output}.")
