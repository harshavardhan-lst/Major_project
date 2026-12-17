"""Check Kaggle's actual T4 runtime without loading any model."""

from shutil import which
import subprocess


def verify_t4():
    import torch

    smi = which("nvidia-smi")
    probe = subprocess.run(
        [smi, "--query-gpu=index,name,driver_version,memory.free", "--format=csv"],
        capture_output=True, text=True, timeout=15,
    ) if smi else None
    if probe is not None:
        print(probe.stdout.strip() or probe.stderr.strip(), flush=True)
    else:
        print("nvidia-smi is unavailable in this container.", flush=True)
    cuda_available = torch.cuda.is_available()
    print(f"PyTorch {torch.__version__} | CUDA build {torch.version.cuda} | CUDA available: {cuda_available}", flush=True)
    if probe is None or probe.returncode or not cuda_available:
        raise RuntimeError("Kaggle did not provide a usable NVIDIA CUDA environment.")
    name = torch.cuda.get_device_name(0)
    print(f"CUDA device 0: {name}", flush=True)
    if "T4" not in name:
        raise RuntimeError("CUDA device 0 is outside the approved T4 configuration.")
    with torch.inference_mode():
        tile = torch.ones((2, 2), dtype=torch.float16, device="cuda:0")
        if not bool(((tile @ tile) == 2).all().item()):
            raise RuntimeError("The T4 FP16 compute check failed.")
    print("T4 CUDA FP16 preflight passed.", flush=True)


if __name__ == "__main__":
    verify_t4()
