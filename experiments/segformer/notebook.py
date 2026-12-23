"""Build a portable notebook from the tested training source and development archive."""
import json
from pathlib import Path
from .segment import sha

OUT = Path("outputs/segformer")
HERE = Path(__file__).parent


def build(refined=False):
    output = Path("outputs/segformer-refined") if refined else OUT
    expected = sha(output/"development.zip")
    archive_name = "BridgeInspect-refined.zip" if refined else "BridgeInspect-candidate.zip"
    cells = []
    def add(text,kind="code"):
        cell = dict(cell_type=kind,metadata={},source=text.strip().splitlines(True))
        if kind=="code":
            cell.update(execution_count=None,outputs=[])
        cells.append(cell)
    add("""# BridgeInspect · SegFormer-B0
Private, noncommercial academic use. [dacl10k](https://github.com/phiyodr/dacl10k-toolkit) CC BY-NC 4.0, original IDs retained, derived masks. [NVIDIA weights](https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512) and [terms](https://github.com/NVlabs/SegFormer/blob/master/LICENSE).
Use a fresh free Colab GPU. In the Files pane upload development.zip to /content before Run all. No Drive mount. Only training and validation photos are included. Keep the session connected. Download the candidate before closing. Do not infer severity from these masks.""","markdown")
    add(f"""
from pathlib import Path
import torch, hashlib, sys, subprocess
if not torch.cuda.is_available():
    raise RuntimeError("Choose a free GPU under Runtime > Change runtime type")
archive = Path('/content/development.zip')
expected = '{expected}'
with archive.open('rb') as f:
    if hashlib.file_digest(f,'sha256').hexdigest()!=expected:
        raise ValueError("Check that development.zip finished uploading")
print(torch.__version__, torch.cuda.get_device_name(0))
deps = Path('/content/bridge-libs')
subprocess.run([sys.executable,'-m','pip','install','-q','--target',str(deps),'--no-deps',
    'transformers==4.57.6','huggingface-hub==0.36.0','tokenizers==0.22.2',
    'onnx==1.20.1','onnxruntime==1.23.2','coloredlogs','humanfriendly','flatbuffers',
    'safetensors>=0.4.3','ml_dtypes>=0.5.0','protobuf>=5.26.1,<7'],check=True)
""")
    add("%%writefile /content/bridge_train.py\n"+(HERE/"segment.py").read_text(encoding="utf8")+
        f"\nif __name__ == '__main__':\n    train(Path('/content/development.zip'),'{expected}',Path('/content/bridge-out'),refined={refined})")
    add("""import os
env = dict(os.environ, PYTHONPATH=str(deps), USE_TF='0',USE_FLAX='0',OMP_NUM_THREADS='2')
subprocess.run([sys.executable,'-u','/content/bridge_train.py'],env=env,check=True)""")
    add(f"""from google.colab import files
files.download('/content/bridge-out/{archive_name}')""")
    notebook = dict(nbformat=4,nbformat_minor=4,metadata=dict(accelerator="GPU",
        kernelspec=dict(display_name="Python 3",name="python3",language="python")),cells=cells)
    name = "BridgeInspect-refined.ipynb" if refined else "BridgeInspect.ipynb"
    (HERE/name).write_text(json.dumps(notebook,indent=1),encoding="utf8")


if __name__ == "__main__":
    build()
