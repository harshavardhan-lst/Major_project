"""Optional Modal entry point. Deploy only from the service-only bundle after approval."""

from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
app = modal.App("bridgeinspect-private-qwen")
image = (
    modal.Image.debian_slim(python_version="3.13")
    .pip_install("torch==2.14.1", "torchvision==0.29.1", index_url="https://download.pytorch.org/whl/cu130")
    .pip_install_from_requirements(str(ROOT / "gpu_service/requirements.txt"))
    .add_local_dir(ROOT / "src", remote_path="/root/src")
    .add_local_file(ROOT / "gpu_service/main.py", remote_path="/root/gpu_service/main.py")
    .add_local_file(ROOT / "gpu_service/runtime.py", remote_path="/root/gpu_service/runtime.py")
    .add_local_file(ROOT / "experiments/cloud/phase5_5/colab_pilot.py", remote_path="/root/experiments/cloud/phase5_5/colab_pilot.py")
    .add_local_file(ROOT / "experiments/cloud/phase5_7/qwen_adapter.py", remote_path="/root/experiments/cloud/phase5_7/qwen_adapter.py")
    .env({"BRIDGE_GPU_CACHE": "/model-cache", "BRIDGE_GPU_ALLOW_DOWNLOAD": "true"})
)


@app.function(
    image=image, gpu="L4", memory=8192, cpu=2, timeout=300, max_containers=1, scaledown_window=90,
    volumes={"/model-cache": modal.Volume.from_name("bridgeinspect-qwen-cache")},
    secrets=[modal.Secret.from_name("bridgeinspect-gpu-service")],
)
@modal.concurrent(max_inputs=4)
@modal.asgi_app(requires_proxy_auth=True)
def service():
    from gpu_service.main import create_gpu_app

    return create_gpu_app()
