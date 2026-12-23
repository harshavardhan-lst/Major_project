"""Serve the built React app and guarded validation API in one loopback process."""

import os
from pathlib import Path

# Bound the API process's BLAS scratch buffers before NumPy / FAISS import.
# llama.cpp uses its own explicit CPU thread budget in a separate process.
if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"

from fastapi import HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

from .config import Settings
from .main import create_app


def application(settings: Settings):
    if settings.inference_mode != "local_cpu_validation":
        raise ValueError("The local validation launcher requires the trained CPU worker.")
    dist = Path(__file__).resolve().parents[1] / "frontend" / "dist"
    if not (dist / "index.html").is_file():
        raise RuntimeError("Build the frontend with npm.cmd --prefix frontend run build first.")
    app = create_app(settings)
    app.mount("/assets", StaticFiles(directory=dist / "assets"))

    @app.get("/bridge-viaduct.webp", include_in_schema=False)
    def bridge_image():
        return FileResponse(dist / "bridge-viaduct.webp", media_type="image/webp")

    @app.get("/{route:path}", include_in_schema=False)
    def workspace(route: str):
        if route.split("/", 1)[0] == "api":
            raise HTTPException(status_code=404)
        return FileResponse(dist / "index.html")

    return app


if __name__ == "__main__":
    os.environ.setdefault("BRIDGE_DB_PATH", "outputs/backend/inspections-test.sqlite3")
    os.environ["BRIDGE_INFERENCE_MODE"] = "local_cpu_validation"
    os.environ.setdefault("BRIDGE_INSPECTION_TIMEOUT_SECONDS", "200")
    uvicorn.run(application(Settings.from_env()), host="127.0.0.1", port=8000, access_log=False)
