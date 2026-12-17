FROM python:3.13-slim
WORKDIR /srv/bridge
COPY gpu_service/requirements.txt /tmp/gpu-requirements.txt
RUN python -m pip install --no-cache-dir --only-binary=:all: --index-url https://download.pytorch.org/whl/cu130 torch==2.14.1 torchvision==0.29.1 \
 && python -m pip install --no-cache-dir --only-binary=:all: -r /tmp/gpu-requirements.txt \
 && python -m pip check
COPY gpu_service/main.py gpu_service/runtime.py ./gpu_service/
COPY src ./src
COPY experiments/cloud/phase5_5/colab_pilot.py ./experiments/cloud/phase5_5/
COPY experiments/cloud/phase5_7/qwen_adapter.py ./experiments/cloud/phase5_7/
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
RUN mkdir /model-cache && chown 10001:10001 /model-cache
USER 10001:10001
CMD ["python", "-m", "uvicorn", "gpu_service.main:create_gpu_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--no-access-log", "--no-proxy-headers"]
