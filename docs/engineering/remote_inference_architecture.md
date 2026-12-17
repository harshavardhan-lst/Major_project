# Phase 11G · Remote inference architecture

BridgeInspect AI keeps engineer authentication, authorization, upload validation, image preprocessing, observation validation, severity, RAG, report construction and SQLite on the local API. In `remote_gpu` mode, a standalone service performs Qwen generation. The other modes remain `synthetic` and `hosted_cuda`. A remote failure returns an error and leaves the inspection history without a new report. An unusable but successfully generated observation still follows the existing parser and uncertainty policy.

## Model and image boundary

The Phase 5.7 capture records `Qwen/Qwen3-VL-2B-Instruct` at `89644892e4d85e24eaac8bacfd4f463576704203`. The worker verifies its adapter identity before loading. It reuses the Qwen processor, checkpoint chat template, FP16 CUDA evaluation mode, eager attention and greedy generation. The two prompt selectors are bound to the existing production initial and corrective prompts, each limited to 150 new tokens. The laptop performs semantic validation and decides whether to request the one permitted corrective generation on the same prepared image. [Pinned checkpoint](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/tree/89644892e4d85e24eaac8bacfd4f463576704203)

The local worker converts the validated view to RGB, applies existing aspect-ratio-preserving resizing up to 1024 pixels per edge, and serializes fresh pixels as PNG. The GPU receives the image, approved variant, a random operation correlation ID and an absolute deadline. The sender excludes the original filename, EXIF, user credentials, cookies, notes, annotations and retrieval data. The worker accepts neither arbitrary prompts nor arbitrary model IDs. Image text may still influence the model's description. It cannot select a backend, change engineering policy, invoke tools, or bypass the local semantic parser. Render raw outputs as untrusted text.

## Worker API

| Route | Authentication and contract |
| --- | --- |
| `GET /health` | Minimal liveness with `{"status":"ok"}`. The deployment ingress can also authenticate this route. |
| `GET /v1/status` | Requires `X-Bridge-Service-Token`. Returns state, model ID, revision, FP16 precision, busy flag, server UNIX time and maximum generation seconds. |
| `POST /v1/generate` | Same token. Send one RGB PNG with `Content-Length` up to 4 MiB, `Content-Type: image/png`, `X-Request-ID` as 32 lowercase hex characters, `X-Bridge-Prompt` as `initial` or `corrective`, and `X-Bridge-Deadline` as integer UNIX seconds. |
| Successful generation | JSON includes request ID, model ID, revision, precision, raw response, CUDA generation wrapper duration and peak allocated GPU bytes. |
| Error | JSON carries a short code and request ID. Typical responses are 401 unauthorized, 413 size, 415 format, 422 validation, 503 busy/unavailable/OOM and 504 deadline. |

The worker authenticates before reading the image and admits one CUDA operation per process. It loads once during startup and reports initialization or failure. A cooperative token deadline complements the HTTP deadline. The worker keeps its reservation until native work ends, including after a timeout. The runtime releases processor/model references at shutdown.

The pooled local client connects to one operator-configured HTTPS origin, verifies TLS, disables redirects and environment proxies, and validates the response schema, checkpoint identity and request ID. No generation is retried automatically. Account authentication, owned request keys, upload/compute quotas, and concurrency are checked by the local API. Service and optional provider credentials stay server-side.

| Configuration | Purpose |
| --- | --- |
| Local `BRIDGE_INFERENCE_MODE=remote_gpu` | Select the remote integration. |
| Local `BRIDGE_GPU_ORIGIN`, `BRIDGE_GPU_TOKEN` | Approved HTTPS origin and worker token. Configure together. |
| Local `BRIDGE_GPU_MODAL_KEY`, `BRIDGE_GPU_MODAL_SECRET` | Compatibility settings for a historical integration. Paid hosting is outside the project scope. |
| Local `BRIDGE_GPU_CONNECT_SECONDS`, `BRIDGE_GPU_GENERATION_SECONDS`, `BRIDGE_GPU_RESPONSE_SECONDS`, `BRIDGE_GPU_POLL_SECONDS` | Defaults 3, 40, 48, and 5 seconds. The startup validator checks combined budget against the local queue and inspection deadline. |
| Worker `BRIDGE_GPU_SERVICE_TOKEN` | Required matching URL-safe credential with at least 32 characters. |
| Worker `BRIDGE_GPU_CACHE`, `BRIDGE_GPU_ALLOW_DOWNLOAD`, `BRIDGE_GPU_MAX_SECONDS` | Defaults `/model-cache`, false, and 45 seconds. Use a controlled cache and opt in to initial checkpoint download only on the approved GPU host. |

## Readiness and recovery

The local health route stays minimal. Authenticated system information exposes GPU connectivity, model initialization/readiness/failure and current busy or recovery state. A shared poller runs every five seconds by default. Browser polling reads local state. A configuration or identity mismatch blocks remote generation. Use **Refresh service status** after reconnecting the GPU.

Default settings allow a 10-second local queue, two generations at up to 40 seconds each, connection timeouts of 3 seconds, response timeouts of 48 seconds, and a local 120-second deadline. Operations use synchronized host clocks. When an HTTP failure leaves the GPU outcome uncertain, the local coordinator retains the reservation and request key until an authenticated status probe returned at or after the request's absolute expiry shows an idle worker. A prolonged outage can hold the slot until recovery or local shutdown. Serve exactly one replica and one GPU process for this protocol. A process crash or a later explicit retry may execute work again remotely. The local database continues to prevent duplicate saved reports for the same account and request key. Browser cancellation stops the browser's wait and does not forcibly cancel native remote CUDA work.

Inspection history records `remote_gpu` and `remote_qwen_fp16` for remote reports alongside the pinned model and raw attempts. Real vision, evidence retrieval and the provisional rubric remain separate. Inspectors control maintenance prioritisation.

## Local verification

**122 Python tests and 30 frontend tests passed.** TypeScript, ESLint, the production build, and `pip check` passed. New coverage exercises the mock HTTP contract, redaction, malformed or mismatched model responses, no redirect, no fallback, worker concurrency, OOM, remote timeout reservation, production corrective parsing, authenticated persistence, cross-account key isolation and the frontend recovery state. Both final archives passed integrity checks and imported from isolated extraction directories without loading Torch. The original database remained at version 0 with two rows. The source annotation and historical Phase 5.7 capture retained their earlier checksums.

Phase 5.7 verified standalone FP16 execution. Phase 11G also exercised the loopback worker in Colab. Its model responses triggered the old parser's uncertainty fallback. Phase 11G.1 has local regression coverage. Hosted four-image validation and the two-image dashboard workflow with RAG remain pending. [Vision output refinement](vision_output_refinement.md)

## Changed files

| Area | Created | Modified |
| --- | --- | --- |
| GPU worker | `gpu_service/main.py`, `runtime.py`, `requirements.txt`, `Dockerfile`, `Dockerfile.dockerignore`, `modal_app.py` | — |
| Application and vision | `src/bridge_inspection/vision/remote.py`, `remote_contract.py` | `backend/config.py`, `main.py`, `schemas.py`, `service.py`, `inspection_requests.py`, `src/bridge_inspection/pipeline.py` |
| Frontend | — | `frontend/src/pages/NewInspection.tsx`, `types/api.ts`, `utils/display.ts`, `App.test.tsx` |
| Verification | `tests/test_remote_gpu.py`, `experiments/cloud/phase11g/build_package.py`, `pilot.py`, `phase11g_colab.ipynb`, and ignored ZIP/reference outputs under `dist/final/` | — |
| Documentation and examples | This document, `gpu_deployment_guide.md`, `live_inference_verification.md` | `README.md`, `AGENTS.md`, `.gitignore`, `.env.example`, `docs/engineering/improvement_backlog.md` |
