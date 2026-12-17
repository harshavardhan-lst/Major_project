# Phase 14C · Trained Qwen validation on Windows CPU

This experiment exercises the existing Phase 13E detection questions, evidence screening, direct attribute checks, severity rubric, and report serializer against the converted trained model and the official base GGUF. The two original photographs are processed independently. Only prepared image pixels and the current question enter the local model request. Each variant uses a separate llama.cpp process, one localhost slot, six CPU threads, a 4,096-token context, greedy decoding, and no prompt-cache reuse. The CPU experiment records its own provenance and saves private results outside the application database.

## Reproduce

1. Leave `BridgeInspect-Phase14C.zip` in Downloads and the original training archive in `outputs/phase12b-trained-run/`. The staging command verifies the archive contents against both conversion manifests and checks the original trained adapter. It extracts into the ignored `models/phase14c-trained-qwen3vl-2b/` directory. The official base pair and Windows runtime remain in the Phase 14B cache.
2. In PowerShell from the project root, point `$images` at the directory containing the two original photographs. The `--no-mmap` option requests `--load-mode none` in llama.cpp `b12977`. Both variants use the same load mode. The supervisor requires 3.25 GiB of available physical memory and commit headroom, six quiet starting samples, and stops on sustained hard-page I/O or 1 GiB of remaining RAM or commit headroom.

```powershell
$images = 'C:\path\to\original-bridge-photos'
.\.venv\Scripts\python.exe -m experiments.phase14c.artifacts
.\.venv\Scripts\python.exe -u -m experiments.phase14c.validate --no-mmap `
  (Join-Path $images 'crack_1.jpg') (Join-Path $images 'spalling_1.jpg')
```

The output directory is printed at startup. Its `trained.json` and `base.json` retain generated responses, parsing outcomes, actual per-question timings, and Windows memory samples. The runtime logs contain llama.cpp timing and exit messages. `--variant trained` and `--variant base` allow an individual bounded rerun in a fresh directory. The Phase 13E GPU results serve as same-photo comparisons by SHA-256. Held-out Phase 12B detection scores provide historical context for a separate data set.

## Integration gates

- Both originals produce genuine results and both variant runs complete within the memory guard.
- The core damage findings stay distinguishable across the two images and detector answers are assessed separately from accepted observations.
- Accepted physical cues agree with the photographs. An incomplete view, unsupported location or malformed attributes preserve uncertainty. Prior GPU outputs and validator acceptance alone cannot establish physical correctness.
- The Phase 13E raw reply trace replays through the existing parser and the structured report serializes. Production transport and integration require their own verification.

Phase 13E used the original adapter only when answering the four detector questions. The merged CPU GGUF applies it on all questions, including visibility, component, location, and visual evidence. Compare those outputs separately because detection can succeed even if the evidence changes.

## Outcome

**NO-GO for website integration.** Both checkpoints completed the two-photo pilot and replayed through the parser. The trained model passed an unsupported concrete-loss claim through the existing evidence screen on one photo. Both trained severity grades remained Uncertain. Trained startup took 2.05 seconds, per-photo latency was 53.63 and 78.53 seconds, and peak worker working set was 2.12 GiB. The completed run followed an earlier launch stopped by the paging guard. Backend and frontend regressions passed (193 and 33 tests respectively). The private run directory contains the full result tables, the read-only comparison with the earlier GPU reports, and unmodified raw model responses.
