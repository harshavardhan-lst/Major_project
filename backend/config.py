"""Environment-based settings for the private inspection API."""

import os
from ipaddress import ip_address
from pathlib import Path
import re
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

InferenceMode = Literal["synthetic", "hosted_cuda", "remote_gpu", "remote_finetuned", "local_cpu_validation"]
REMOTE_MODES = {"remote_gpu", "remote_finetuned"}
GOOGLE_LOCAL_ORIGIN = "http://127.0.0.1:8000"
LOCAL_ORIGINS = ("http://localhost:5173", "http://127.0.0.1:5173", "http://127.0.0.1:8000", "http://localhost:8000")
HOST_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")


def valid_host(host: str) -> bool:
    try:
        ip_address(host)
        return True
    except ValueError:
        return len(host) <= 253 and all(HOST_LABEL.fullmatch(label) for label in host.split("."))


class Settings(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True)
    inference_mode: InferenceMode = "synthetic"
    bvdi_enabled: bool = True
    cpu_load_mode: Literal["mmap", "none"] = "mmap"
    database: Path = Path("outputs/backend/inspections.sqlite3")
    qwen_cache: Path = Path(".cache/qwen")
    gpu_origin: str | None = None
    gpu_token: SecretStr | None = None
    adapter_sha256: str | None = None
    require_finetuned: bool = False
    gpu_modal_key: SecretStr | None = None
    gpu_modal_secret: SecretStr | None = None
    gpu_connect_seconds: float = Field(default=3, gt=0, le=10)
    gpu_generation_seconds: int = Field(default=40, ge=1, le=45)
    gpu_response_seconds: float = Field(default=48, gt=0, le=90)
    gpu_poll_seconds: float = Field(default=5, ge=3, le=60)
    knowledge_index: Path = Path("outputs/knowledge_index")
    embedding_cache: Path = Path(".cache/knowledge_embeddings")
    security_mode: Literal["local", "production"] = "local"
    public_origin: str | None = None
    cors_origins: tuple[str, ...] = ()
    google_client_id: str | None = None
    google_client_secret: SecretStr | None = None
    session_seconds: int = Field(default=28800, ge=60, le=86400)
    login_limit: int = Field(default=8, ge=1, le=1000)
    registration_limit: int = Field(default=6, ge=1, le=1000)
    password_change_limit: int = Field(default=5, ge=1, le=1000)
    inspection_limit: int = Field(default=30, ge=1, le=1000)
    inference_limit: int = Field(default=12, ge=1, le=1000)
    download_limit: int = Field(default=60, ge=1, le=1000)
    rate_window_seconds: int = Field(default=60, ge=1, le=3600)
    upload_max_bytes: int = Field(default=8 * 2**20, gt=0, le=32 * 2**20)
    max_image_edge: int = Field(default=8192, gt=0, le=20000)
    max_image_pixels: int = Field(default=24_000_000, gt=0, le=40_000_000)
    top_k: int = Field(default=3, ge=1, le=50)
    min_similarity: float = Field(default=0.35, ge=0, le=1)
    inspection_workers: int = Field(default=1, ge=1, le=4)
    inspection_queue: int = Field(default=2, ge=0, le=8)
    queue_timeout_seconds: float = Field(default=10, gt=0, le=180)
    inspection_timeout_seconds: float = Field(default=120, gt=0, le=600)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    @model_validator(mode="after")
    def validate_security(self):
        if self.inference_mode == "local_cpu_validation" and self.security_mode != "local":
            raise ValueError("CPU validation is restricted to the local workspace.")
        if bool(self.google_client_id) != bool(self.google_client_secret and self.google_client_secret.get_secret_value()):
            raise ValueError("Configure the Google OAuth client ID and secret together.")
        if self.require_finetuned and self.inference_mode != "remote_finetuned":
            raise ValueError("The final demonstration requires remote fine-tuned inference.")
        if self.inference_mode == "remote_finetuned":
            if not self.gpu_origin or not self.gpu_token or not re.fullmatch(r"[0-9a-f]{64}", self.adapter_sha256 or ""):
                raise ValueError("Configure the HTTPS worker, GPU token and expected adapter SHA-256.")
        elif self.adapter_sha256 is not None:
            raise ValueError("An adapter checksum requires remote_finetuned mode.")
        if bool(self.gpu_origin) != bool(self.gpu_token) or bool(self.gpu_modal_key) != bool(self.gpu_modal_secret):
            raise ValueError("Configure the GPU origin and token together, and set both provider credentials if used.")
        if self.gpu_origin:
            origin = urlsplit(self.gpu_origin)
            if (origin.scheme != "https" or not valid_host(origin.hostname or "") or origin.username is not None
                    or origin.path or origin.query or origin.fragment or origin.port == 0
                    or origin.geturl() != self.gpu_origin):
                raise ValueError("Use an exact HTTPS GPU origin without a path, query or credentials.")
            if not re.fullmatch(r"[A-Za-z0-9_-]{32,256}", self.gpu_token.get_secret_value()):
                raise ValueError("Configure the same securely generated token as the worker.")
            request_count = 1 if self.inference_mode == "remote_finetuned" else 2
            if self.gpu_response_seconds < self.gpu_generation_seconds + 3 or (
                self.inference_mode in REMOTE_MODES
                and self.queue_timeout_seconds + request_count * (self.gpu_response_seconds + self.gpu_connect_seconds)
                >= self.inspection_timeout_seconds
            ):
                raise ValueError("Allow enough time for the remote inference requests and queue.")
        if self.security_mode == "production":
            origin = self.public_origin or ""
            url = urlsplit(origin)
            port = url.port
            if (url.scheme != "https" or not valid_host(url.hostname or "") or url.username or url.password or url.path
                    or url.query or url.fragment or url.port == 443 or origin != url.geturl()
                    or origin != origin.lower() or self.cors_origins or port == 0):
                raise ValueError("Production requires an exact lowercase HTTPS origin with same-origin API access.")
        elif self.public_origin or any(origin not in LOCAL_ORIGINS for origin in self.cors_origins):
            raise ValueError("Local security permits only the documented loopback origins.")
        return self

    @property
    def browser_origins(self) -> tuple[str, ...]:
        return (self.public_origin,) if self.public_origin else self.cors_origins or LOCAL_ORIGINS

    @property
    def google_origin(self) -> str:
        return self.public_origin or GOOGLE_LOCAL_ORIGIN

    @property
    def cookie_name(self) -> str:
        return "__Host-bridge_session" if self.security_mode == "production" else "bridge_session"

    @classmethod
    def from_env(cls):
        mapping = {
            "bvdi_enabled": "BVDI_ENABLED",
            "cpu_load_mode": "CPU_LOAD_MODE",
            "inference_mode": "INFERENCE_MODE", "database": "DB_PATH", "qwen_cache": "QWEN_CACHE",
            "gpu_origin": "GPU_ORIGIN", "gpu_token": "GPU_TOKEN",
            "adapter_sha256": "ADAPTER_SHA256", "require_finetuned": "REQUIRE_FINETUNED",
            "gpu_modal_key": "GPU_MODAL_KEY", "gpu_modal_secret": "GPU_MODAL_SECRET",
            "gpu_connect_seconds": "GPU_CONNECT_SECONDS", "gpu_generation_seconds": "GPU_GENERATION_SECONDS",
            "gpu_response_seconds": "GPU_RESPONSE_SECONDS", "gpu_poll_seconds": "GPU_POLL_SECONDS",
            "knowledge_index": "KNOWLEDGE_INDEX", "embedding_cache": "EMBEDDING_CACHE",
            "google_client_id": "GOOGLE_CLIENT_ID", "google_client_secret": "GOOGLE_CLIENT_SECRET",
            "security_mode": "SECURITY_MODE", "public_origin": "PUBLIC_ORIGIN", "session_seconds": "SESSION_SECONDS",
            "login_limit": "LOGIN_LIMIT", "registration_limit": "REGISTRATION_LIMIT",
            "password_change_limit": "PASSWORD_CHANGE_LIMIT", "inspection_limit": "INSPECTION_LIMIT",
            "inference_limit": "INFERENCE_LIMIT", "download_limit": "DOWNLOAD_LIMIT", "rate_window_seconds": "RATE_WINDOW_SECONDS",
            "upload_max_bytes": "UPLOAD_MAX_BYTES", "max_image_edge": "MAX_IMAGE_EDGE",
            "max_image_pixels": "MAX_IMAGE_PIXELS", "top_k": "TOP_K", "min_similarity": "MIN_SIMILARITY",
            "inspection_workers": "INSPECTION_WORKERS", "inspection_queue": "INSPECTION_QUEUE",
            "queue_timeout_seconds": "QUEUE_TIMEOUT_SECONDS", "inspection_timeout_seconds": "INSPECTION_TIMEOUT_SECONDS",
            "log_level": "LOG_LEVEL",
        }
        values = {field: os.environ[f"BRIDGE_{name}"] for field, name in mapping.items() if f"BRIDGE_{name}" in os.environ}
        origins = os.getenv("BRIDGE_CORS_ORIGINS")
        if origins is not None:
            values["cors_origins"] = tuple(item.strip() for item in origins.split(",") if item.strip())
        return cls.model_validate(values)
