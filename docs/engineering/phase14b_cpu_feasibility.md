# Phase 14B · Local CPU inference feasibility

## What ran on Windows

On 14 December 2026, the official **pretrained base** `Qwen3-VL-2B-Instruct` Q4_K_M and matching Q8_0 projector processed one original bridge photo on the i7-12650H. The test used a 640 × 360 prepared image, six threads, one localhost slot, a 4,096-token context, CPU-only execution and greedy generation. A second pass on the same image used the official multimodal CLI to time image encoding with generation disabled. The two processes ran sequentially. Six threads completed both passes, so the 10-thread setting was unused.

| Measurement | Observed |
| --- | ---: |
| RAM available immediately before server launch | 4.33 GiB |
| Lowest available RAM while server was running | 1.98 GiB |
| Peak server working set / peak sampled private bytes | 2.69 / 1.87 GiB |
| Peak system commit / limit during server run | 17.00 / 24.70 GiB |
| Server launch to ready | 7.11 s |
| Prompt evaluation, including the image | 5.72 s |
| Generation for 24 tokens | 1.416 s |
| Total image request / cold launch through response | 7.22 / 14.33 s |
| Separate CLI image encoding measurement | 2.591 s |

The separate encoder measurement comes from the CLI's log. The server's image time is part of its prompt timing, so adding the CLI number to the server totals would double count work. The supervisor observed brief bursts of Windows page reads during model loading and the encoder probe. Neither run met the sustained paging stop condition. At the initial inspection the laptop had about 2.6 GiB available, so timing was deferred until memory recovered. The runtime also warned that this short visual token budget is below its recommendation for Qwen grounding tasks. The output is a capability check for processing an image, with no damage, severity or location claims verified by an engineer. [Pinned server implementation](https://github.com/ggml-org/llama.cpp/blob/b12977/tools/server/server-context.cpp), [multimodal support](https://github.com/ggml-org/llama.cpp/blob/b12977/docs/multimodal.md)

The combined measurement record is `%USERPROFILE%\.bridgeinspect-private\phase14b\phase14b_cpu_summary.json`. Raw responses, sample-by-sample memory readings and runtime logs are in the two `base-cpu-*` subdirectories. The original photo and model files stay outside version control. The initial server ran on a temporary loopback port. The current runner also passes a per-run API key only between the supervisor and the child process.

## Reproduce the base smoke test

The verified files are already staged on this laptop. On another Windows x64 machine, use the exact names and SHA-256 values in [pins.json](../../experiments/phase14b/pins.json). Place the two GGUFs and the official Windows CPU release ZIP in `%USERPROFILE%\.bridgeinspect-private\phase14b\cache`, then extract that ZIP to `cache\b12977-windows-cpu`. The two model files total 1.55 GB. The benchmark checks their sizes and SHA-256, along with the ZIP, before launching. The model files come from the publisher's GGUF revision `52d6c8ffea26cc873ac5ad116f8631268d7eb503`. The Windows binary and converter are llama.cpp `b12977` (`1579b02545274244eb159d204218d8dfab37baf0`). [Pinned Qwen GGUF files](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF/tree/52d6c8ffea26cc873ac5ad116f8631268d7eb503), [Windows release](https://github.com/ggml-org/llama.cpp/releases/tag/b12977)

From the project root in PowerShell, point `$bridgePhoto` at one local image. Run the second command separately only if encoder timing is needed.

```powershell
$bridgePhoto = 'C:\path\to\one-bridge-photo.jpg'
.\.venv\Scripts\python.exe -m experiments.phase14b.cpu_smoke $bridgePhoto --threads 6
.\.venv\Scripts\python.exe -m experiments.phase14b.cpu_smoke $bridgePhoto --threads 6 --encoder-only
```

The supervisor requires 3.25 GiB of both available physical RAM and commit headroom across six starting samples and at launch. It stops its own child if either falls to 1 GiB or less, or if eight consecutive samples each reach 50 hard-page reads/sec or 20 writes/sec. The Windows counters include reads of mapped files, so a short burst during GGUF loading can reflect file reads. System settings are outside this procedure.

## Trained conversion in Colab

The completed Phase 12B archive verified successfully. Its selected adapter, `adapter_epoch_2`, contains 112 tensors and 1,605,632 parameters targeting the language tower's `q_proj` and `v_proj` across 28 layers. The archived adapter SHA-256 is `c5c6442f08dd579e5f2e69486cc9db9207a16e450a3094d5673251b06a06f5a9`. The base revision is `89644892e4d85e24eaac8bacfd4f463576704203`. Its vision tower starts from the pinned base weights. [Pinned Hugging Face checkpoint](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/tree/89644892e4d85e24eaac8bacfd4f463576704203), [PEFT checkpoint merge](https://huggingface.co/docs/peft/developer_guides/checkpoint#merge-the-weights)

1. Use a private Colab notebook with the Phase 13E environment (`peft==0.22.0`, `transformers==5.24.1`) and at least 15 GiB of scratch space. Allow approximately 8–10 GiB of available system RAM as a planning estimate for the CPU merge and conversion. The cell can reuse the pinned Hugging Face cache and needs no GPU allocation or Google Drive mount.
2. Use the extracted training run directory under `/content`. It must contain `training_results.json` and `adapter_epoch_2/adapter_config.json` and `adapter_epoch_2/adapter_model.safetensors`. If the directory is absent, copy only those three files into that layout in the private runtime. The cell needs no inspection images, annotations or credentials.
3. Paste [colab_conversion_cell.py](../../experiments/cloud/phase14b/colab_conversion_cell.py) into one cell and run it. Enter the directory path and upload [convert_colab.py](../../experiments/cloud/phase14b/convert_colab.py) when prompted. The cell verifies the uploaded helper's checksum and writes to a fresh `/content/phase14b-conversion-*` directory.
4. Download the Q4_K_M language GGUF, the Q8_0 `mmproj`, `merge.json`, `conversion.json`, and `converter-requirements.freeze.txt`. Verify the GGUF checksums from `conversion.json` before using them. If Q8_0 export or projector compatibility fails, set `vision = "f16"` in the cell and run it again. That explicitly requests a larger projector and a fresh output directory.

The helper validates the original base and adapter hashes before loading. It uses PEFT's safe merge on CPU FP16, checks that the vision tensors match before and after the merge and that language targets changed, and saves the complete model and processor together. It uses a separate Colab environment for the pinned converter and downloads the matching Linux quantizer after verifying its checksum. The pinned converter supports `--mmproj --outtype q8_0` and `f16`. The helper checks actual tensor types and records output checksums. Colab conversion and loading of the resulting trained files are pending. [Pinned Qwen converter](https://github.com/ggml-org/llama.cpp/blob/b12977/conversion/qwen3vl.py), [llama.cpp conversion entry point](https://github.com/ggml-org/llama.cpp/blob/b12977/convert_hf_to_gguf.py), [Linux Python 3.13 CPU wheel](https://download.pytorch.org/whl/cpu/torch/)

## Before connecting it to the application

Budget roughly 3–4 GiB of incremental working memory for one resident quantized model plus FastAPI, retrieval and the frontend. This is an estimate based on the measured 2.69 GiB server peak. MiniLM, FAISS, browser and simultaneous workloads can move that number. Aim for at least 5 GiB available at the start of a full-app pilot to retain Windows headroom. Holding two independent quantized workers simultaneously could take roughly 6–7 GiB with application overhead, which exceeds the starting headroom seen in most samples on this laptop.

The current CUDA worker enables LoRA for damage recognition and disables it for base-model visual evidence and attributes. A merged GGUF always includes the LoRA changes. First load the trained pair under the bounded CPU supervisor, then check two independent images for damage, evidence and uncertainty behavior against the existing validated model pipeline. If preserving per-prompt adapter state is required, verify native adapter switching or the memory footprint of separate base and adapted paths before selecting a design. Then measure the full local website workflow, including saved reports, validated severity, RAG and comparison. Keep engineering decisions subject to human review. [Current GPU adapter](../../gpu_service/lora.py), [current inspection path](../../experiments/cloud/phase12b/hosted.py)
