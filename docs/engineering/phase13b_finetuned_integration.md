# Phase 13B · Connect the trained adapter

For the current visual evidence prompts, use the [Phase 13C retest and live acceptance runbook](phase13c_visual_evidence.md) and the same code version on FastAPI and the GPU worker.

The dashboard uses `remote_finetuned` only when FastAPI has an approved HTTPS worker, an authentication token, and the independently verified adapter SHA-256. The worker loads the pinned Qwen3-VL-2B base and the selected LoRA once. It accepts prepared PNG pixels and a fixed inspection selector. FastAPI verifies the checkpoint and adapter digest in readiness and every inference response, validates the observation trace, applies the visual rubric, retrieves engineering evidence, and saves the engineer-owned report. The four recognition questions use LoRA. Evidence, component and location prompts use pretrained Qwen with the adapter disabled. Synthetic mode is an explicit development configuration.

## 1. Verify the training export

1. In the completed Phase 12B Drive run folder `MyDrive/BridgeInspect/phase12b/<run-name>/`, open `training_results.json`. Confirm `mode` is `full`, `status` is `passed`, all three epochs exist, and `best_adapter` identifies the lowest validation loss. Review the matching `held_out_*.json` result before using the adapter in the demonstration.
2. Copy the run metadata and its named `adapter_epoch_*` directory from your own Drive to private storage, keeping the training-directory structure. The worker requires `training_results.json`, `adapter_config.json` and `adapter_model.safetensors`. Use only artifacts from your own completed run.
3. From the repository root, verify the metadata and weights locally without loading model weights. Record the printed SHA-256 for FastAPI.

   ```powershell
   .\.venv\Scripts\python.exe -m gpu_service.lora 'outputs/phase12b-trained-run'
   ```

The verifier checks the pinned revision, training recipe, best validation epoch, adapter checksum and PEFT configuration. CUDA startup also checks that PEFT loaded the selected LoRA weights and that they are frozen and resident on the GPU. [PEFT loading and adapter controls](https://huggingface.co/docs/peft/package_reference/peft_model)

## 2. Start the worker on an approved CUDA host

This route needs an existing authorized CUDA machine with a private HTTPS origin reachable from your laptop and a certificate trusted by the Python HTTP client. Use the repository checkout on that machine. Do these steps on the GPU host only. The pinned CUDA wheels are the pair used in the verified Colab environment.

```bash
python3.13 -m venv .venv-gpu
source .venv-gpu/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cu130 torch==2.14.1 torchvision==0.29.1
python -m pip install -r gpu_service/requirements.txt peft==0.22.0
export BRIDGE_GPU_ADAPTER_RUN=/private/bridge/phase12b-run
export BRIDGE_GPU_CACHE=/private/bridge/model-cache
export BRIDGE_GPU_ALLOW_DOWNLOAD=true
read -rsp 'Worker token: ' BRIDGE_GPU_SERVICE_TOKEN
export BRIDGE_GPU_SERVICE_TOKEN
python -m uvicorn gpu_service.main:create_gpu_app --factory --host 127.0.0.1 --port 8000 --workers 1 --no-access-log --no-proxy-headers
```

Set `BRIDGE_GPU_ALLOW_DOWNLOAD=false` when the GPU host already has the pinned base cached. Place the worker behind the approved HTTPS ingress on that host. Call `GET /v1/status` with the `X-Bridge-Service-Token` header. Check `state=ready`, `precision=float16`, base revision `89644892e4d85e24eaac8bacfd4f463576704203`, and the adapter SHA-256 from step 1. Use a random URL-safe worker token of at least 32 characters and share it only between the worker and FastAPI.

## 3. Start the local dashboard

In PowerShell, set the existing authenticated test database path. Substitute the approved worker's exact HTTPS origin and the verified adapter hash. Restart FastAPI if it was serving synthetic mode.

```powershell
$env:BRIDGE_DB_PATH = 'outputs/backend/inspections-test.sqlite3'
$env:BRIDGE_SECURITY_MODE = 'local'
$env:BRIDGE_INFERENCE_MODE = 'remote_finetuned'
$env:BRIDGE_REQUIRE_FINETUNED = 'true'
$env:BRIDGE_GPU_ORIGIN = 'https://your-approved-worker.example.test'
$env:BRIDGE_ADAPTER_SHA256 = 'paste-the-verified-64-character-sha256'
$gpuSecret = Read-Host 'Worker token' -AsSecureString
$env:BRIDGE_GPU_TOKEN = [System.Net.NetworkCredential]::new('', $gpuSecret).Password
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --no-access-log --no-proxy-headers
```

In another terminal, start React with `npm.cmd --prefix frontend run dev`. Open `http://127.0.0.1:5173` and sign in as an active engineer. Confirm **Remote Qwen · fine-tuned** and **Ready**. Upload each of two distinct authorized bridge images from **New inspection**. Verify two report IDs, image names and SHA-256 values, base revision, adapter digest, distinct model traces where the images support distinct findings, visual severity and any cited references. Open **Compare inspections** and select both reports. Verify the recommended order or the stated reason for abstaining. Turn off the GPU worker when the session is finished and verify a fresh upload receives an unavailable error without creating a synthetic record.

## Colab-only route when a private CUDA host is unavailable

Managed Colab supports interactive notebook inference. Its usage policy restricts unrelated web services, remote proxies and use primarily through an external web UI on the free tier. A persistent public endpoint for this dashboard has not been provisioned. [Colab policies](https://research.google.com/colaboratory/faq.html#limitations)

Use the existing Phase 12B **Photo inspection** notebook cell on an assigned GPU. Upload two authorized bridge photos and download the resulting `bridge_reports_*.json`. Keep the export private and trust only the file generated in your own notebook. Copy it into the local ignored `outputs` directory and run CPU retrieval and comparison from the repository root:

```powershell
.\.venv\Scripts\python.exe -m experiments.cloud.phase13b.compare_exports .\outputs\bridge_reports_run.json .\outputs\phase13b_comparison.json --adapter-sha256 'paste-the-verified-64-character-sha256'
```

This produces a local comparison JSON using the cached MiniLM and FAISS index. It checks the recorded base and adapter identity and processes the two exported reports through the same comparison rules. This offline route is distinct from a live upload and does not create dashboard history. Neither route authorizes maintenance work without engineer review.
