# Phase 11G.1 · Vision output refinement and validation

## What Phase 11G measured

The original `phase11g_hosted_result.json` was recovered from Downloads and read in place. Its SHA-256 is `0783ac45c4ec45e9e2252175b7bbe38e1e9c025f0d63ac32db8a0cc2758a129f`. The image was `dacl10k_v2_train_2594`, 480 × 640 before and after preprocessing, with a provisional development label of `spalling`. The run used the pinned Qwen model in FP16 on Tesla T4 and finished without a GPU execution failure. The standalone report had no RAG index.

| Measurement | Phase 11G |
| --- | ---: |
| Model load | 40.209 s |
| First generation | 4.863 s |
| Corrective generation | 6.872 s |
| End-to-end inspection pipeline | 12.053 s |
| Peak GPU allocation | 4.18 GiB |

The first response listed labels and omitted the five required fields. The old prompt presented the entire label vocabulary in one instruction, which may have encouraged enumeration. The corrective response contained all five fields but combined spalling, crack and exposed reinforcement in one evidence paragraph. The old parser rejected any declared uncertainty alongside a definite label, including a limitation about spalling extent. The resulting observation fell back to `uncertain`, with `Uncertain` visual severity. The additional crack and reinforcement claims require visual review. The two verbatim responses are available in `tests/fixtures/phase11g_hosted_responses.json`.

## Qwen observation contract

`qwen_observation_v2` uses five fields. `Damage` lists only selected labels, `Evidence` gives one `label=cue` entry per label, and `Uncertainty` uses `scope: explanation`. Separate multiple evidence or uncertainty entries with `|`. The scoped values are `identity`, `extent`, `component`, `location`, and `image_quality`. The prompt defines the four target defects and calls out straight joints, shadows and discoloration as common confounders. The model receives prepared pixels and an approved instruction. The provisional labels and image IDs are used outside generation.

The parser checks mutually exclusive labels, field structure, per-label evidence, visible-scope claims and uncertainty. Definite damage can coexist with limits on extent, component, location or image quality. If a candidate lacks a visible cue, one corrective attempt asks the model to keep only findings with evidence. A compliant correction can retain a supported subset. Doubt about damage presence or identity belongs in an `uncertain` result. If the correction still fails validation, the observation falls back to `uncertain`. Both responses and the reason for retrying remain in the report. The remote client and GPU worker share a finite list of prompt selectors. The worker reconstructs the instructions and reuses the existing request deadlines.

The provisional rubric still reports Low, Moderate, High or Uncertain. An extent or image-quality limitation can leave severity uncertain alongside a definite visible finding. Component and location uncertainty are handled separately. The existing report and retrieval interfaces use the validated labels and evidence, with raw text retained in the model trace. The hosted notebook exercises the inspection pipeline with retrieval unconfigured. Engineer review remains required for the observations, evidence, severity and maintenance decisions.

The production checkpoint is `Qwen/Qwen3-VL-2B-Instruct` at `89644892e4d85e24eaac8bacfd4f463576704203`. Settings use CUDA FP16, the checkpoint's processor and chat template, a 1024-pixel preprocessing edge limit, greedy decoding and up to 150 new tokens per attempt. A run loads the model once and handles images sequentially. The remote request sends only prepared RGB pixels and the allowlisted selector, with request authentication and provenance controls. [Pinned checkpoint](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/tree/89644892e4d85e24eaac8bacfd4f463576704203)

## Run the hosted pilot

The four project-verified development rows were matched to their original JPEG checksums in acquisition provenance. The reference labels below are provisional annotations and stay outside the inference archive. The original JPEG bytes are licensed for attributed non-commercial academic use. [dacl10k source and credit](https://github.com/phiyodr/dacl10k-toolkit#-data) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)

| Image ID | Provisional reference |
| --- | --- |
| `dacl10k_v2_train_2594` | spalling |
| `dacl10k_v2_train_3468` | corrosion |
| `dacl10k_v2_train_4728` | crack, spalling |
| `dacl10k_v2_train_1156` | no visible damage |

The prepared pilot ZIP is 1,726,741 bytes. Its SHA-256 is `8a0b2a9ead896257a41b3baf05ab58f1149108122954cdf4947ca6511805cd32`. A future rebuild writes its own checksum file.

1. Open `experiments/cloud/phase11g_1/phase11g_1_colab.ipynb` through **File → Upload notebook** in Colab. Under **Runtime → Change runtime type**, select an assigned GPU through existing access and connect. Tesla T4 is the previously verified GPU. If Colab does not assign a GPU, stop and retry later within standard resource limits. [Colab usage and limits](https://research.google.com/colaboratory/faq.html)
2. Run the first code cell. Paste the ZIP's SHA-256 from `experiments/cloud/phase11g_1/dist/SHA256SUMS.txt` and upload `experiments/cloud/phase11g_1/dist/phase11g_1_colab_pilot.zip`. Keep `phase11g_1_reference.json` on your computer. The notebook verifies the archive hash in an isolated upload directory and validates individual image hashes before opening the GPU worker.
3. Run the dependency cell, then the preflight and inference cell. The dependency cell checks the previously tested CUDA wheel pair and installs pinned hosted requirements where needed. Restart the runtime before retrying if a different imported wheel pair or an incompatible driver blocks setup. A runtime memory or worker failure ends the remaining trials and preserves completed entries in the exported capture.
4. Run the download cell to save `phase11g_1_hosted_results.json`. The JSON includes model and runtime metadata, raw responses, prepared image dimensions, parsed labels and observations, validation and retry trace, severity, synchronized generation time and peak allocated GPU memory. Review any `incomplete` run and retain its diagnostics.
5. Save the capture to `experiments/cloud/phase11g_1/results/`, then compare it locally from the repository root. The output command requires a new filename.

   ```powershell
   New-Item -ItemType Directory -Force .\experiments\cloud\phase11g_1\results
   .\.venv\Scripts\python.exe -m experiments.cloud.phase11g_1.evaluate .\experiments\cloud\phase11g_1\results\phase11g_1_hosted_results.json .\experiments\cloud\phase11g_1\dist\phase11g_1_reference.json .\experiments\cloud\phase11g_1\results\phase11g_1_comparison.json
   ```

The comparison reports matching, additional unconfirmed and missed labels for parsed answers, and records abstention, runtime failures and unprocessed images separately. Inspect the image to verify component, location, visual cues and any additional predictions. The four development cases cover spalling, corrosion, a multi-label finding and a negative case. Exposed reinforcement lacks a positive reference in this pilot. The parser evaluates text consistency and can reject valid paraphrases or accept plausible but visually wrong cues. Hosted Phase 11G.1 output quality and latency require the new run. The four cases cannot establish model accuracy or generalization.

Local verification passed 134 Python tests, 30 frontend tests, TypeScript checking, ESLint, the production build and `pip check`. Regression coverage includes the historical responses, scoped uncertainty, damage-specific evidence, the two-attempt limit, remote report and ownership compatibility, checksum validation and simulated hosted failure. Phase 11G.1 was prepared without model execution, model downloads or additional expenditure.
