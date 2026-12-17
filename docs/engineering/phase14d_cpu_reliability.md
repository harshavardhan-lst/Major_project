# Phase 14D · CPU inspection reliability prototype

## Model and evidence flow

The pinned llama.cpp `b12977` converter supports the Qwen3-VL text architecture and the server accepts per-request LoRA scales. The archived Phase 12B adapter has only language attention targets. The original adapter was verified before converting its 112 tensors to a 3.22 MB F16 GGUF. The prototype loads the official Q4_K_M base and its Q8_0 projector once. It explicitly disables the global LoRA, enables it for the four existing detector questions, and disables it for evidence and attributes. An off → on → off repeat of the same image question checks that activation changes the completion or its token probabilities and that deactivation restores the original result. [Pinned adapter converter](https://github.com/ggml-org/llama.cpp/blob/b12977/convert_lora_to_gguf.py), [pinned server API](https://github.com/ggml-org/llama.cpp/blob/b12977/tools/server/README.md)

The base model makes a full-frame survey without receiving the detector's answers. A positive detector result is retained as a candidate. To promote it to a draft finding, the survey must supply a physical cue and a photo band, then a separate crop of that band must supply another class-specific visible detail. Repeated wording receives no corroboration credit. The spalling screen requires visible concrete loss and a distinguishing material cue such as exposed aggregate or a broken boundary. A name, crack, stain or generic concrete-loss assertion is insufficient. Both observations still come from the same model family, and their agreement needs visual review.

The pinned server constrains the survey and crop output to JSON. Shape and semantics are checked separately. The existing rubric still assesses validated findings. The crop's reported extent applies only to that crop and is excluded from full-photo grading. Conflicting findings and incomplete support keep the overall assessment Uncertain. Detector questions and token budgets carry forward from training. The cache is enabled only between detector questions about the same pixels at the same LoRA scale. The survey and each crop use fresh image contexts.

## Local operation

The verified adapter is staged at `%USERPROFILE%\.bridgeinspect-private\phase14d\adapter_epoch_2-f16.gguf`. To recreate it with the already staged upstream converter and pinned base config, choose a fresh destination and run the converter with the original verified `adapter_epoch_2` directory.

```powershell
$phaseRoot = Join-Path $env:USERPROFILE '.bridgeinspect-private\phase14d'
.\.venv\Scripts\python.exe "$phaseRoot\converter\convert_lora_to_gguf.py" `
  --base "$phaseRoot\base-config" --outtype f16 `
  --outfile "$phaseRoot\adapter_epoch_2-rebuilt-f16.gguf" "$phaseRoot\adapter_epoch_2"
Get-FileHash "$phaseRoot\adapter_epoch_2-rebuilt-f16.gguf" -Algorithm SHA256
```

The expected digest in this environment is `8cd2bd4c3ea9ddbdd7af3c5ebccdb55be68e60f724135f9eeddc6094e365b6e1`. Original adapter and merged model files are retained separately.

Run from the project root. Photos are supplied independently. Results are private and never written to the inspection database.

```powershell
.\.venv\Scripts\python.exe -u -m experiments.phase14d.validate `
  --request-timeout 45 --job-timeout 600 'C:\path\photo1.jpg' 'C:\path\photo2.jpg'
```

The command starts one background job and prints its run directory. Follow `progress.jsonl` for worker readiness, each returned question, completed inspections and termination. Press Ctrl+C or create a file named `cancel` in the printed directory to request cancellation. The supervisor polls between requests and during generation, tears down the child process, and saves completed and partial evidence to `results.json`. The launch guard requires six quiet samples and 3.25 GiB of physical and commit headroom. The runtime stops on sustained paging or 1 GiB of remaining physical or commit headroom. The API binds to loopback and uses a per-run key. `--cold-detector` disables same-image detector cache reuse. `--strategy sequential` is the fallback design for an incompatible runtime. It finishes and releases the merged detector before starting the official base worker.

From a separate PowerShell window, use the printed directory to monitor or cancel the job.

```powershell
$phaseRun = 'C:\path\to\the\printed\validation-directory'
Get-Content -LiteralPath (Join-Path $phaseRun 'progress.jsonl') -Wait
# Cancel after finishing with the live log, or from another window.
New-Item -Path (Join-Path $phaseRun 'cancel') -ItemType File
```

## Evaluation protocol

The original two photos can be compared directly with Phase 14C by SHA-256. The additional five selections come from the frozen Phase 12A held-out split. They cover separately annotated spalling, corrosion and crack, a negative for all four target types, and a cavity with an unknown spalling reference. Check against train and validation hashes. Keep reference labels outside the inference runner. Report class errors and abstentions separately, preserving unknown reference labels. A parse or wording check is not evidence of accuracy. Two-photo comparisons and a small held-out subset cannot establish general performance.

```powershell
$photosRoot = 'C:\path\to\original-bridge-photos'
$heldOut = @('0211','0755','0493','0847','0678') | ForEach-Object { "data\phase12a\images\dacl10k_v2_validation_$_.jpg" }
.\.venv\Scripts\python.exe -u -m experiments.phase14d.validate `
  (Join-Path $photosRoot 'crack_1.jpg') (Join-Path $photosRoot 'spalling_1.jpg') @heldOut
```

## Outcome

**NO-GO for website integration.** The runtime switch passed on real pixels, and the revised detector returned No to spalling on the original crack photo. The seven-photo run reached a 2.73 GiB peak working set and a 17.63–29.67 second per-image latency range. Every report preserved Uncertain severity. The evidence gate promoted zero final damage findings, including genuine positive examples. This loss of coverage blocks integration even though the original false spalling claim was suppressed. The current gate is sensitive to region selection and rejects some legitimate co-occurring cues. The professional review requirement applies to any future draft findings.

Across the seven matched photos, Phase 14D averaged 23.88 seconds per image and Phase 14C averaged 51.35 seconds. On the five held-out photos the detectors produced identical answers, with two true positives, one false positive, one false negative and 15 true negatives over 19 known class references. All 200 backend tests and 33 frontend tests passed.
