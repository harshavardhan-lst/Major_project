# Explainable Multimodal AI for Bridge Damage Assessment and Maintenance Prioritisation

**BridgeInspect AI** is a final-year B.Tech project for reviewing bridge photographs. Engineers can inspect two images independently, review the visual evidence and compare saved reports to decide which site needs earlier professional attention.

## Academic demonstration

[Final working build, testing and limitations](docs/engineering/final-working-build.md)

**Current review build** · [Visual triage, measured results and limitations](docs/engineering/visual-triage.md) · [Evidence-based inspection order and source mapping](docs/engineering/evidence-priority.md)

On the prepared Windows workstation, start the built site from the project root.

```powershell
npm.cmd --prefix frontend run build
if ($LASTEXITCODE) { throw 'Frontend build failed' }
.\.venv\Scripts\python.exe -m backend.local_validation
```

Open [the engineer login](http://127.0.0.1:8000/login). Choose **New inspection** and upload two different photographs.
**Photo screening priority** opens automatically for two complete model reports. Each distinct supported
category contributes 25 points. Zero means no supported indicators, 25 is Low, 50 is Moderate, and
75 or 100 is High. Equal counts tie. Unconfirmed candidates and mask size never add points.
These educational levels describe category count only. They cannot establish physical extent, structural
condition or maintenance urgency. FHWA references explain applicable field procedures only.
Use **Print / Save PDF** or **Download comparison JSON** without filling in a form.

**Open engineering assessment** accesses the separate BVDI workspace and existing review records.
Screening never confirms observations or updates an engineering assessment.
When the overall condition order is unresolved, the portal can separately suggest where to verify possible
metal loss on exposed reinforcing bars. This experimental suggestion applies only to that field check.
An earlier review can be suggested only when the supported ranges cannot reverse or tie and all other
comparison gates pass. Matching complete reviewed grades can give comparable priority. Uncertainty remains
visible. An engineer makes the decision.

[Launch on Windows](#run-the-local-validation-website) · [Deployment and demo checklist](docs/engineering/portal-deployment.md) · [Completion report](docs/engineering/completion.md) · [Visual screening criteria](docs/engineering/visual-screening.md)

Sign in as an approved engineer, open **New inspection**, and select two different photos. The portal saves an automated report per successful upload. Compare the pair immediately or open **Compare inspections** from history. Comparison returns three sentences and one outcome — review Bridge 1 first, review Bridge 2 first, equal visual priority, or insufficient evidence.

| Evidence shown | Meaning |
| --- | --- |
| Automated assessment | Qwen findings and provisional rule-based grades. Open technical evidence for limitations and retrieved guidance. |
| Unresolved | Leave unknown fields uncertain. Missing evidence never means low severity. |
| Engineer-Assisted Assessment | A separate BVDI calculation with explicit confirmation and optional saved revisions. Editing observations clears confirmation. Original reports remain unchanged. |

## Project status

**Local validation only.** The portal and trained CPU inference path are implemented. The latest independent evaluation fell below the required finding coverage, so the system remains a research prototype. Engineers review all findings and make maintenance decisions.

| Area | Current progress |
| --- | --- |
| Portal and access | Public landing page, Google or email/password sign-in, administrator approval and separate engineer workspaces. |
| Inspection | The Windows validation workspace previews two distinct JPG or PNG files, processes them sequentially and saves each completed report in SQLite. |
| Vision | Qwen3-VL-2B-Instruct uses the trained epoch 2 LoRA adapter for detection and disables it for visual evidence extraction. SmolVLM-256M and 500M remain experimental baselines. |
| Assessment | The rubric assesses visual severity separately from damage presence. A supported finding can still have **Uncertain** severity. |
| Comparison | Local CPU mode uses verified guidelines with matching damage tags from the checked FAISS catalog to conserve memory. Other modes retain MiniLM vector search. Guidance provides context only. |

### Validation and limitations

The live website uses **Qwen** with diagnostic SegFormer overlays where available. The earlier offline Qwen + raw SegFormer experiment on 40 additional photographs recorded 84.4% image/class precision and 64.4% recall, but pooled mask IoU was 37.4%. Masks cannot establish reliable damage dimensions, grade or priority. This is a separate evaluation from the portal results below.

On 22 December 2026 the guarded worker completed 40 fresh dacl10k photos with 155 known class decisions. Final reports had 20 true positives, 4 false positives and 36 misses including abstentions. Precision was **83.33%**, recall **35.71%** and F1 **50.00%**. Median warm inspection time was 30.70 seconds. One paging interruption required automatic resume. All 40 severity assessments were **Uncertain**. No independent engineering severity grades or priority decisions were available to measure agreement.

Chromium verified fresh two-photo uploads in both orders on 24 December 2026. The comparisons took 95.91 and 93.44 seconds, including model startup and safeguards. The same photo retained its findings, references and Uncertain grade in either position. Both comparisons requested review. Reports persisted through logout and sign-in. One earlier attempt stopped under paging pressure. See the [completion report](docs/engineering/completion.md) for resource measurements and local screenshot locations.

For supported findings, use **Guided engineering confirmation**. Check the original photographs independently before selecting position, spread and material effects. Leave unclear observations unknown. Confirm only the review actually performed. **Save reviewed assessment** records a separate revision. Reopen the same ordered pair from history to see it.

Reliable automated severity and fully automated inspection priority remain open requirements. Neither screening mode establishes structural safety.

## Archived segmentation evaluation

The following material documents earlier research. No training or dataset preparation is required to run the existing portal.

**Current training package.** Use [BridgeInspect-refined.ipynb](experiments/segformer/BridgeInspect-refined.ipynb) in a fresh free Colab GPU runtime. Upload `outputs/segformer-refined/development.zip` in the Files pane and run all. Keep the resulting `BridgeInspect-refined.zip` in Downloads. Run `.\experiments\segformer\evaluate.ps1 -Refined` exactly once on the frozen candidate, resuming only if interrupted. The 80 fresh test images stay local. The previous 64 test images are excluded. Scores on these different splits are not a paired comparison.

The expanded dataset uses 1,280 training photos and the same 64 tuning photos. Keep the previously prepared private manifest and archive unchanged. If rebuilding from the original split in a fresh workspace, run `python -m experiments.segformer.expand` then `python -c "from experiments.segformer.prepare import prepare; from experiments.segformer.notebook import build; prepare(True); build(True)"` in the project environment. See the [independent review form instructions](experiments/segformer/engineering-review.md). The website continues to use the working Qwen pipeline while the new measurements await validation.

### Original benchmark

The stable portal is tagged `portal-stable-before-segformer`. The offline segmentation experiment leaves the website unchanged. Use only for private academic research under the [dacl10k terms](https://github.com/phiyodr/dacl10k-toolkit) and [NVIDIA terms](https://github.com/NVlabs/SegFormer/blob/master/LICENSE).

1. In a fresh free Colab GPU session open [BridgeInspect.ipynb](experiments/segformer/BridgeInspect.ipynb). Upload `outputs/segformer/development.zip` through the Files pane and run all cells. The notebook verifies the archive, trains four overlapping binary masks, selects by validation macro IoU and exports an ONNX candidate. Keep the session active until the download finishes. No Drive mount is used.
2. Save `BridgeInspect-candidate.zip` in Downloads. On this Windows machine run `.\experiments\segformer\evaluate.ps1` from the project root. The script uses isolated ONNX tools, locks the selection, scores the original test split once, and writes `outputs/segformer/final.json` with the saved Extra Trees comparison. Retry the same command after an interruption. Never tune on these test results.
3. If rebuilding the development package, run `.\.venv\Scripts\python.exe -m experiments.segformer.prepare` before training. This regenerates the matching notebook and archive checksum. Keep the pair unchanged after training.

The four masks describe defects only. Projected coverage requires a separately verified component mask in the same 640-edge image frame. `experiments/segformer/criteria.json` deliberately leaves each class's two coverage limits (localized upper fraction and widespread lower fraction) unset pending engineering review. Screening also requires a verified material effect, clear view and completed review. The blinded review ZIP stays separate from the training package.

## Run the local validation website

Use PowerShell from the project root. This assumes the existing Windows virtual environment, web dependencies and locally verified model artifacts. A fresh clone excludes the private dataset, adapter, model weights, runtime binaries, credentials and inspection database. See the [CPU runtime guide](docs/engineering/phase14b_cpu_feasibility.md) and [adapter validation notes](docs/engineering/phase14d_cpu_reliability.md).

The local worker detects the optional structured evidence adapter at
`%USERPROFILE%\.bridgeinspect-private\qwen-evidence-773fac4e\evidence-f16.gguf` on startup.
It is the F16 conversion of `BridgeInspect-Qwen-Evidence.zip/selected_adapter`
(safetensors SHA-256 `773fac4eb9c3a80309432193dbb0d40e76b44f9751d7e3ef3604f5a77baa67d8`)
using the same b12977 converter and pinned base config as the recognition adapter.
The GGUF hash is pinned in `backend/evidence_adapter.py`. A mismatched file blocks startup.
Without this file the prior single-adapter workflow remains available.

Recognition uses the original adapter. One separate request uses only the continued
evidence adapter, then the unadapted survey checks visual support. Inspect the
**Evidence and field checks** details for class responses and proposed image zones.
A disagreement stays unconfirmed. Agreement is correlated and cannot by itself
establish damage, extent, material effect or severity. BVDI and the separate
engineer review retain their existing criteria.

**AI photo estimate** is a separate experimental result for new local inspections.
One final Qwen call with both adapters off sees the same photo and the screened
category names. It estimates slight (Low), clear (Moderate) or pronounced (High)
visible deterioration for one finding. These are qualitative prompt labels without
independent calibration. An unclear answer, ambiguous scene, unsupported cue or
disputed finding leaves the estimate Uncertain. Old reports have no estimate.

The photo comparison uses the ordinal estimates only when both have matching
component scopes and relevant retrieved field checks without conflicting context.
Tied estimates have no preference. A difference suggests which photograph to
review first. Framing, scale and incomplete views can change this impression.
FHWA references describe field checks only. Neither the scores nor the photo order
change BVDI, establish site inspection urgency or count as engineer confirmation.

Build the portal after installing dependencies or changing frontend code. Run the first command only when installing or restoring the frontend packages.

```powershell
npm.cmd --prefix frontend ci
npm.cmd --prefix frontend run build
```

Choose **one** launcher. Each serves the built portal and API together on port 8000.

| Sign-in method | PowerShell command |
| --- | --- |
| Google or email/password | `.\backend\start_google.ps1` |
| Email/password with existing environment settings | `.\.venv\Scripts\python.exe -m backend.local_validation` |

Keep the terminal open and visit [BridgeInspect sign-in](http://127.0.0.1:8000/login). The local launcher defaults to `outputs/backend/inspections-test.sqlite3`. New engineers need administrator approval. [Account administration](docs/engineering/authentication_architecture.md)

For Google, the launcher prompts for missing OAuth settings locally. Use **Continue with Google** for Google-linked accounts. The email form expects a BridgeInspect password. The [availability endpoint](http://127.0.0.1:8000/api/auth/google/availability) confirms whether the backend received the configuration. Complete sign-in to verify the Google callback. [Google setup and redirect URI](docs/engineering/google_sign_in.md)

Open **New inspection**, select two different photographs and choose **Analyze both images**. Each successful inspection is saved independently. If processing stops during image B, check **Inspection history** for image A before retrying. Keep memory protection enabled.

## Repository layout

| Path | Purpose |
| --- | --- |
| `src/` | Application source code. |
| `src/bridge_inspection/` | Home for the project’s Python package. |
| `src/bridge_inspection/vision/` | Image processing, model inference, and visual severity assessment. |
| `src/bridge_inspection/retrieval/` | Indexing and retrieval of guideline and case evidence. |
| `src/bridge_inspection/reporting/` | Explainable draft reports with evidence and uncertainty. |
| `backend/` | FastAPI contracts, upload service and SQLite inspection history. |
| `frontend/` | React dashboard, image upload, inspection reports, history, knowledge status, and review. |
| `data/` | Local reference material. |
| `data/sample_images/` | Original local photos from the inference smoke tests. |
| `data/dataset/` | Local annotation manifest and selected evaluation images. |
| `data/guidelines/` | Engineering guidelines used for retrieval. |
| `data/historical_cases/` | Historical inspection cases used for retrieval. |
| `tests/` | Tests for the pipeline and its components. |
| `README.md` | Project scope, layout, and setup notes. |
| `AGENTS.md` | Instructions for coding agents working in this repository. |
| `.gitignore` | Excludes local environments, caches, reference data, and generated artifacts. |
| `requirements.txt` | Pins the direct dependencies for the CPU environment. |
| `.vscode/settings.json` | Sets the default interpreter for this workspace to `.venv`. |

The empty `.gitkeep` files let Git track the scaffold directories.

## Windows setup

Phase 2 was set up with 64-bit Python 3.11. Run the following from the project root in PowerShell to recreate the environment. If `py` is outside `PATH`, invoke the launcher by its full path or use the full path to a 64-bit Python 3.11 executable in place of `py -3.11`.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.15.0+cpu'
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

Install the pinned PyTorch build from the official CPU index before installing the requirements from PyPI. If VS Code already has an interpreter selected for this folder, use **Python: Select Interpreter** to select `.venv\Scripts\python.exe`.

## Run SmolVLM on a bridge photo

From the project root in PowerShell, replace the example path with a local bridge photo:

```powershell
.\.venv\Scripts\python.exe -m src.bridge_inspection.vision "C:\path\to\bridge-photo.jpg"
.\.venv\Scripts\python.exe -m src.bridge_inspection.vision --model 256m "C:\path\to\bridge-photo.jpg"
.\.venv\Scripts\python.exe -m src.bridge_inspection.vision --model 500m "C:\path\to\bridge-photo.jpg"
```

The default is `256m`. The first run for each model fetches the weights and processor files into the ignored `.cache/huggingface/hub/` directory. The official [256M checkpoint](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct) requires about 518 MB and the official [500M checkpoint](https://huggingface.co/HuggingFaceTB/SmolVLM-500M-Instruct) requires about 1.02 GB. Once cached, set `$env:HF_HUB_OFFLINE = '1'` in PowerShell to use the checkpoints offline.

The CLI prints the original oriented dimensions, the resized dimensions, model loading time, inference time, and the generated observations. It converts the image to RGB and limits the longest edge to 1024 pixels while preserving its aspect ratio. Fine details can be lost during resizing, so use a close-up when inspecting small defects. The output is a draft visual observation for inspector review.

To check model loading without a photo and run the image preprocessing tests:

```powershell
.\.venv\Scripts\python.exe -m src.bridge_inspection.vision --check-model
.\.venv\Scripts\python.exe -m src.bridge_inspection.vision --check-model --model 500m
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Prepare and validate the evaluation dataset

Keep archived source releases in `data/dataset/raw/<source>/` and selected photos in `data/dataset/images/<source>/`. Keep the four existing samples in `data/sample_images/`. The local manifest `data/dataset/annotations.csv` holds one row per image with paths relative to `data/`. The existing Git ignore rules cover all these files, including review notes and any local archives. Use the manifest labels to group photos by damage category so a photo with several defects only needs one file and one row.

Use a UTF-8, comma-separated CSV. The header below can also recreate a blank manifest in a fresh checkout.

```csv
image_id,image_path,dataset_source,source_url,license_or_permission,bridge_component,visible_damage_types,damage_location,visual_evidence_description,image_quality,verification_status,reviewer_notes,evaluation_split
```

| Field | What to enter |
| --- | --- |
| `image_id`, `image_path` | A stable unique ID and a relative path such as `dataset/images/source/photo.jpg`. Use forward slashes and a single-frame JPEG, PNG, or WebP. |
| `dataset_source`, `source_url`, `license_or_permission` | Release or collection name, source link, and the applicable license or permission reference. For a private collection with no public URL, use `n/a` in the URL field and record the permission reference locally. |
| `bridge_component`, `damage_location`, `visual_evidence_description` | Component, location within the frame, and what a reviewer can visibly support. Use `unknown` or `n/a` where appropriate after review, and explain the limitation. |
| `visible_damage_types` | `crack`, `corrosion`, `spalling`, or `exposed_reinforcement`. Join independently supported labels with a pipe, for example `spalling\|exposed_reinforcement`. Two or more defect labels place an image in the multiple-damage group. Use `no_visible_damage` or `uncertain` alone. Leave the cell blank if review is pending. |
| `image_quality` | `good`, `fair`, or `poor`. Explain visibility issues such as blur, shadows, or occlusion in the notes. |
| `verification_status`, `reviewer_notes`, `evaluation_split` | Start with `unverified` and `unassigned`. Add the reviewer initials, review date, and relevant context in the notes. After verification, use `verified` and assign `development` or `test` when appropriate. |

1. Confirm the usage terms, save the image once, and add an intake row. Record known provenance and leave unknown observations blank.
2. Review the image directly. Record visible evidence for each label and where it appears. Use `uncertain` when the image cannot support a reliable finding, and `no_visible_damage` when the relevant surface is sufficiently visible and shows no visible damage in the frame. Filenames, VLM outputs, and source labels can differ from what the photo supports. Have a second reviewer resolve ambiguous cases or confirm the uncertainty.
3. Mark the row verified after checking its provenance and annotations. Keep photos of the same bridge or original photo, including related crops and near-duplicates, in the same split. Put the four previously viewed samples in development only if subsequently verified and permission is documented.
4. Run the validator from the project root. It checks links to local image files, actual image format and decoding, duplicate IDs and byte-identical images, labels, and missing fields. Unverified intake gaps are warnings. Verified gaps and structural errors fail validation. Visually check near-duplicates and re-encoded copies when assembling the split.

```powershell
.\.venv\Scripts\python.exe -m src.bridge_inspection.dataset.validate
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

### Candidate public datasets

| Source | Relevant categories and released annotations | License and archive size |
| --- | --- | --- |
| [SDNET2018, Utah State University](https://digitalcommons.usu.edu/all_datasets/48/) | Concrete bridge decks, walls, and pavements. Image-level cracked or uncracked labels on 256 × 256 patches. The bridge-deck subset is useful for crack examples. Review uncracked patches for other defects before using `no_visible_damage`. | CC BY 4.0. The full ZIP is listed at 515,903 kB. |
| [CODEBRIM, author release](https://zenodo.org/records/2620293) | Cracks, corrosion stains, spalling, exposed reinforcement, efflorescence, and background examples. Bounding boxes on original images and multilabel class labels on extracted crops. [Dataset paper](https://openaccess.thecvf.com/content_CVPR_2019/papers/Mundt_Meta-Learning_Convolutional_Neural_Architectures_for_Multi-Target_Concrete_Defect_Classification_With_CVPR_2019_paper.pdf) | Custom terms for non-commercial research and education with redistribution restrictions and a citation requirement. Originals are 8.3 GB. The cropped archive is 7.9 GB. [License text](https://zenodo.org/records/2620293/files/license.md?download=1) |
| [dacl10k, authors' toolkit](https://github.com/phiyodr/dacl10k-toolkit) | Bridge inspection photos with multilabel polygon annotations in the labeled splits. Relevant classes include cracks, rust, spalling, exposed rebar, and co-occurring defects. Review the visible evidence before mapping source classes to project labels. | CC BY-NC 4.0. The challenge paper lists 4.8 GB for development and 0.5 GB for the separate challenge test archive. [Challenge paper](https://openaccess.thecvf.com/content/WACV2024W/DACL/papers/Flotzinger_Dacl-Challenge_Semantic_Segmentation_During_Visual_Bridge_Inspections_WACVW_2024_paper.pdf) |

### First evaluation set

Aim for **42 manually reviewed images**. Use SDNET2018 bridge-deck patches for a small portion of the crack group, CODEBRIM or labeled dacl10k photos for overlapping defects and component context, and permission-cleared photos for clear negatives and ambiguous views. These are selection targets, not existing annotations.

| Selection group | Images |
| --- | ---: |
| Crack only | 7 |
| Corrosion only | 6 |
| Spalling only | 6 |
| Exposed reinforcement only | 5 |
| No visible damage | 7 |
| Two or more visible damage types | 6 |
| Uncertain or unclear | 5 |

Aim for roughly 14 development and 28 held-out test images while keeping bridge and source-photo groups intact. Include several components and a mix of close-ups and wider shots. Freeze the test manifest before prompt tuning and evaluate uncertainty handling separately from defect-label agreement.

### Review the Phase 4.1 acquisition

The local manifest contains 42 acquired candidates in addition to the four earlier samples. Open each original image under `data/dataset/images/` and review it before consulting the source labels. The per-source `phase4_1_provenance.json` files under `data/dataset/raw/` link each manifest ID to its original identifier, proposed selection group, download URL, upstream source, license, and SHA-256.

- **SDNET2018** retains the original crack/no-crack folder labels (`D/CD` and `D/UD`) and the filename prefix for grouping patches from the same source photo. A source label of uncracked only addresses cracking.
- **dacl10k** retains each complete Voxel51-exported record, including its source polygons and upstream split. The authors link to the viewer and list CC BY-NC 4.0 for the dataset. Apply those terms even though the viewer mirror displays a broader badge. The archived LabelMe JSON and bridge IDs were unavailable through the accessible export. Review for repeated components, neighboring views, and scene overlap before assigning project splits.
- **Proposed groups** guide intake. Component-only labels and uncracked patches are candidates for the no-visible-damage group. The uncertain group contains possible visual confounders, and exposed reinforcement can co-occur with other defects. Enter labels, component, location, evidence, quality, and reviewer notes in the manifest only after inspecting each photo.

Leave each row `unverified` and `unassigned` until a reviewer completes the checks above. Group related images before assigning `development` or `test`, and rerun the validator.

### Open the manual annotation tool

From the project root in PowerShell, launch the Tkinter reviewer:

```powershell
.\.venv\Scripts\python.exe -m src.bridge_inspection.dataset.annotate
```

The tool starts at the first unverified image. **Previous** and **Next** browse the manifest in order, **Save** writes the current review, and **Skip** jumps to the next unverified image without marking the current image as verified. Navigation and closing prompt you about unsaved edits. Toggle **Full resolution (1:1)** and use the image scrollbars to inspect fine detail.

Record your observations before clicking **Reveal source labels**. The source dialog displays the original ID, known source-photo grouping, and the editable manifest URL. URLs appear there because some include the source label in the path. The tool leaves provenance files unchanged. For verification, complete the review fields, document the license or permission, and check **I confirmed permission for this evaluation**. Include your initials and review date in the notes. Use `n/a` for privately sourced images without a public URL. An evaluation split is selected manually. Check related images against their provenance or scene context before selecting a split.

Each changed save backs up the previous CSV under `data/dataset/backups/` and replaces the manifest atomically. Keep the manifest closed in other editors during review. If the tool detects a changed file, reopen it before saving. If a crash leaves `annotations.csv.lock`, confirm every review window has closed before removing the stale lock. The manifest and backups are ignored by Git.

## Structured damage identification

The optional `--structured` mode uses cached SmolVLM-256M-Instruct only. It uses a separate prompt that asks for five short lines covering component, damage, location, evidence, and uncertainty. It uses the same image preprocessing, CPU float32 checkpoint, chat template, greedy decoding, and 150-token limit as the narrative baseline. The command without `--structured` retains the original narrative prompt.

The structured command writes one JSON object to standard output and sends timing and image information to standard error.

| JSON field | Meaning |
| --- | --- |
| `bridge_component` | Model-described component, or null. |
| `damage_types` | Array of dataset labels. Multiple defects can appear together. `no_visible_damage` and `uncertain` each stand alone. |
| `damage_location` | Model-described location in the image, or null. |
| `visible_evidence` | Model-described visual cue, or null. |
| `uncertainty_reason` | A model-provided reason or the parser's reason for rejecting the answer. |
| `raw_model_response` | Decoded model text, including rejected output. |
| `response_status` | `parsed` for a definite response that passed text checks, `model_uncertain` for an answer that explains its uncertainty, or `fallback` for a rejected answer. |

The parser rejects incomplete formats, prompt echoes, unsupported labels, conflicting labels, and recognizable out-of-scope claims. It requires a location and a textual cue for every positive label. A fallback keeps the raw answer for audit but emits only `["uncertain"]` and a rejection reason, with component, location, and evidence set to null. Text checks cannot verify the underlying photo and may reject valid phrasings outside the supported vocabulary. Use human review for grounding and treat raw responses as unverified.

### Next phase: memory-supervised development comparison

Phase 5.1 verifies the workflow with mocks. For a later authorized run, use the following PowerShell selection from the project root. It reads the manifest without opening images and lists only verified development rows. Use the same selected rows for both prompts. Keep annotations available to the evaluation step only.

```powershell
$bridgeDev = @(Import-Csv .\data\dataset\annotations.csv | Where-Object {
    $_.verification_status.Trim() -eq 'verified' -and $_.evaluation_split.Trim() -eq 'development'
})
if ($bridgeDev.Count -eq 0) { throw 'No verified development images.' }
$bridgeDev | Select-Object image_id, image_path
```

For the next run, close unneeded applications and use Task Manager in a separate window to monitor available physical RAM, committed memory, and the Python worker's working set. Start with one image and at least 5 GiB available. Keep one worker active at a time. Interrupt it with Ctrl+C if available physical RAM approaches 1 GiB or the worker tree approaches 8 GiB, as in the previous supervised experiment. The CLI does not monitor memory itself. Use the same guard or operator supervision for every subsequent pair.

Once memory is ready, select a row from the filtered list. Run the two commands separately and wait for the first process to exit before starting the second. The offline setting also protects the baseline command from making network requests.

```powershell
$bridgeMemory = Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory
if ($bridgeMemory.AvailableBytes -lt 5GB) { throw 'Wait for at least 5 GiB available RAM.' }
$env:HF_HUB_OFFLINE = '1'
$bridgeImage = Join-Path 'data' $bridgeDev[0].image_path
.\.venv\Scripts\python.exe -u -m src.bridge_inspection.vision --model 256m $bridgeImage
.\.venv\Scripts\python.exe -u -m src.bridge_inspection.vision --model 256m --structured $bridgeImage
```

Record the image ID, checkpoint revision, prompt variant, raw response, structured status, loading and inference times, peak working set, and any stop reason in a new local file under ignored `outputs/`. Compare both variants against the verified development annotations only after generation. Use the same human rubric for both variants to record label agreement, unsupported findings, and abstentions. Record parser fallbacks separately from model-declared uncertainty. Report missing categories and keep any held-out test images out of prompt tuning.

## Phase 5.3: Decomposed damage questions

The Phase 5.2 pilot completed both trials on `dacl10k_v2_train_2594`. The narrative answer was “Yes.” and the structured answer was “Answer: wood.” The latter triggered a parser fallback. Neither identified the reference label `spalling`. The existing input path follows the [checkpoint's documented image-plus-text format](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct#how-to-get-started), and it removes the input prefix before decoding the generated answer. The pilot alone cannot establish why the model gave those answers.

`--decomposed` asks four independent questions, one each for cracks, corrosion, spalling, and exposed reinforcement. All four use one cached CPU float32 SmolVLM-256M model instance. They keep the existing chat template and image preprocessing and use greedy decoding with up to 12 new tokens per question. The original narrative and structured modes retain their prompts and 150-token limits.

The CLI emits JSON with `damage_types`, `uncertain_damage_types`, an overall `response_status`, and one record per question. Each question record includes the raw text, normalized answer, and whether parsing succeeded. The parser accepts a single Yes, No, or Uncertain, optionally prefixed with `Answer:`. Explanations, conflicting answers, and malformed output become `uncertain`. Four No answers are required for `no_visible_damage`. A mix of Yes and Uncertain keeps the positive labels and marks the result `partial`. The mode does not supply component, location, or evidence descriptions. A valid answer can still be visually wrong, and four separate generations may take longer than one.

### Standalone decomposed pilot

Close VS Code and Codex, then open PowerShell from the Start menu. Run from the project root:

```powershell
& .\experiments\run_phase5_2_pilot.ps1 -Decomposed -PreflightOnly
```

If preflight passes, start the single-image pilot:

```powershell
& .\experiments\run_phase5_2_pilot.ps1 -Decomposed
```

The switch uses the existing supervisor and selects only `dacl10k_v2_train_2594`, which must be verified and assigned to development. The worker uses the cached 256M model offline, with the existing 5 GiB start requirement, 1 GiB available-memory floor, and 8 GiB worker-tree limit. The supervisor writes separate timestamped `experiments/phase5_3_pilot_*_raw.jsonl` and `experiments/phase5_3_pilot_*_memory.jsonl` files. The reference annotation is for comparison after the run.

For a single local image, the direct CLI is shown below. It does not supervise memory, so use the standalone runner for the pilot.

```powershell
.\.venv\Scripts\python.exe -m src.bridge_inspection.vision --decomposed "C:\path\to\bridge-photo.jpg"
```

## Phase 5.5: Hosted Colab pilot

The isolated workspace is [`experiments/cloud/phase5_5/`](experiments/cloud/phase5_5/). Use its `phase5_5_colab.ipynb` notebook and the two files in `dist/`. The image is an attributed dacl10k development sample licensed [CC BY-NC 4.0 by the dataset authors](https://github.com/phiyodr/dacl10k-toolkit#-data). Use a private hosted runtime for this non-commercial experiment. The package preserves the original JPEG bytes and uses a neutral filename. It includes source attribution, the pinned model revision, and the necessary Python modules. The reference JSON stays outside the model package.

1. In Google Colab, choose **File → Upload notebook** and open `phase5_5_colab.ipynb`. Choose **Runtime → Change runtime type → T4 GPU** when available and connect to a hosted runtime.
2. Run the first cell to check the environment. Run the upload cell and select only `dist/phase5_5_pilot.zip`. The notebook checks the archive allowlist before extracting.
3. Run the adapter verification cell. It checks the installed APIs through imports and executes a small FP16 CUDA calculation. The notebook records actual versions and flags drift from the verified Python 3.13.16, PyTorch 2.14.1+cu130, Transformers 5.24.1, CUDA 13.0 environment. It does not install or replace dependencies.
4. Run **Capture the three modes**. The notebook downloads only `HuggingFaceTB/SmolVLM-256M-Instruct` at the local pilot revision into the hosted cache. It uses one model for the selected image and records raw and parsed outputs as the modes finish. Download `raw_results.json` using the next cell, including when the capture reports a failure.
5. For a completed run, use the optional evaluation cell and upload only `dist/phase5_5_reference.json`. Download `post_inference_evaluation.json`. Narrative results still need manual mapping under the Phase 5.2 protocol. Confirm any reported visual findings against the image. Then disconnect and delete the hosted runtime.

The hosted pilot uses CUDA **float16**, including floating image inputs. The Windows baseline uses CPU **float32**. The precision, runtime, and shared model lifetime can affect answers and timing. CUDA synchronization brackets each timed operation. Peak allocated and reserved values come from the PyTorch allocator and include resident model memory. They do not measure total GPU use. The model is released and the allocator cache is cleared when the run ends, including on a recorded failure. Each run writes to a new folder under `/content/bridge_phase5_5_results/`.

The Phase 5.5 notebook selects 256M. Both cloud notebooks use the shared capture and export interface. The local runner and its memory thresholds still apply to Windows runs.

To rebuild the ZIP and separate reference into a fresh local directory:

```powershell
.\.venv\Scripts\python.exe -m experiments.cloud.phase5_5.build_package --output .\experiments\cloud\phase5_5\dist\rebuild
```

## Phase 5.6 · SmolVLM-500M Colab comparison

The [Phase 5.6 notebook](experiments/cloud/phase5_6/phase5_6_colab.ipynb) uses the official [SmolVLM-500M-Instruct revision `753c1752602b5e739af7a7fa6947a635051897a3`](https://huggingface.co/HuggingFaceTB/SmolVLM-500M-Instruct/tree/753c1752602b5e739af7a7fa6947a635051897a3). Both checkpoints use `Idefics3ForConditionalGeneration` and `Idefics3Processor`, with matching saved chat, processor, preprocessing and generation configuration. Colab loads one 500M checkpoint in CUDA FP16 with eager attention. The experiment reuses the original image bytes, RGB and resize logic, prompts, parser, greedy decoding, and token limits of 150 per narrative or structured response and 12 per decomposed question.

The Phase 5.5 exports are preserved byte-for-byte in `experiments/cloud/phase5_5/results/`. Their recorded package checksum matches the original ZIP. Replaying the saved raw responses through the parsers reproduces the 256M results. On `dacl10k_v2_train_2594`, the narrative was “Yes.” and the structured response “Answer: wood.” fell back to uncertain. The decomposed mode proposed crack and the reference label spalling, with corrosion and exposed reinforcement uncertain. The extra crack prediction requires visual review. This was one development image.

1. Open [Google Colab](https://colab.research.google.com/). Choose **File → Upload notebook**, select `experiments/cloud/phase5_6/phase5_6_colab.ipynb`, then select **Runtime → Change runtime type → T4 GPU** and connect to a fresh hosted runtime.
2. Run the environment check, then upload only `experiments/cloud/phase5_6/dist/phase5_6_pilot.zip` in the package cell. Run the adapter check. It verifies imports and FP16 CUDA execution and records the actual runtime versions. Use the attributed [CC BY-NC 4.0 pilot image](https://github.com/phiyodr/dacl10k-toolkit#-data) in a private, non-commercial run.
3. Run **Capture the three modes**, then run the download cell to save `phase5_6_raw_results.json`, including if the capture reports an error. The notebook writes each completed mode into a new `/content/bridge_phase5_6_results/phase5_6_*/` directory and releases model memory at the end.
4. After a completed capture, run the comparison cell. Select these three files together:
   - `experiments/cloud/phase5_6/dist/phase5_6_reference.json`
   - `experiments/cloud/phase5_5/results/raw_results.json`
   - `experiments/cloud/phase5_5/results/post_inference_evaluation.json`
5. Save the downloaded `phase5_6_comparison.json`. The download files can be kept in the local ignored `experiments/cloud/phase5_6/results/` directory. Use **Runtime → Disconnect and delete runtime** after saving both exports.

The comparison records matching and extra positive labels, uncertain answers, structured field coverage, format compliance, and timing and allocator-memory deltas. Narrative claims and the visual correctness of all predictions require manual review. Format compliance is a parser check. Timing reflects single runs and model loading can include download or cache lookup. CUDA peaks measure PyTorch allocator memory. Runtime or GPU differences are flagged in the comparison and limit performance conclusions.

Rebuild the ZIP and separate reference from the project root into a fresh directory:

```powershell
.\.venv\Scripts\python.exe -m experiments.cloud.phase5_6.build_package --output .\experiments\cloud\phase5_6\dist\rebuild
```

## Phase 5.7 · Qwen3-VL-2B-Instruct Colab comparison

This single-image run uses [Qwen/Qwen3-VL-2B-Instruct at revision `89644892e4d85e24eaac8bacfd4f463576704203`](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/tree/89644892e4d85e24eaac8bacfd4f463576704203). The Phase 5.5 and 5.6 exports are verified by SHA-256, their parser results are replayed, and the earlier comparison is reproduced from the original inputs. Both SmolVLM models remain experimental baselines.

The dedicated adapter uses native `Qwen3VLForConditionalGeneration` and `AutoProcessor` resolving to `Qwen3VLProcessor`. The notebook checks the APIs and imports the torchvision image backend. It records the actual runtime and checks CUDA FP16 on the assigned GPU. The comparison target is the baseline environment of Python 3.13.16, PyTorch 2.14.1+cu130, Transformers 5.24.1, and a Tesla T4 with about 14.56 GiB total VRAM. The model loads in CUDA FP16 with eager attention and one device. The [Transformers API](https://huggingface.co/docs/transformers/v5.24.1/model_doc/qwen3_vl) supports the Qwen image-plus-text chat template. The notebook uses the installed runtime packages.

The pilot reuses the exact JPEG bytes, Pillow RGB/aspect-ratio preparation, prompts, parsers, greedy decoding and token caps. Qwen applies its own template, tokenizer, image patch grid, normalization and stop tokens. Its processor uses a bounded pixel-area resize, with the checkpoint's 65,536-pixel minimum and a 1,048,576-pixel maximum derived from the common 1024-pixel edge limit. The notebook records the actual model image dimensions and token counts for every question, and decodes only tokens after the input sequence.

The checkpoint file is about 4.26 GB and FP16 parameters account for about 3.96 GiB. Budget roughly **5–7 GiB of GPU memory** for this single image with vision and generation overhead. This is a planning estimate. The runner requires **7 GiB free before loading** and **1.5 GiB free before each generation**. A recorded memory failure preserves completed modes and includes the failing stage. The model is released and PyTorch's unused cache is cleared before export.

1. Open [Google Colab](https://colab.research.google.com/). Choose **File → Upload notebook** and open `experiments/cloud/phase5_7/phase5_7_colab.ipynb`. Select **Runtime → Change runtime type → T4 GPU** and connect to a fresh hosted runtime.
2. Run the environment check. In the next cell, upload only `experiments/cloud/phase5_7/dist/phase5_7_pilot.zip`. Run the adapter check. The package contains one attributed [CC BY-NC 4.0 dacl10k image](https://github.com/phiyodr/dacl10k-toolkit#-data) for a private, non-commercial run.
3. Run **Capture the three modes**. The checkpoint is fetched into the hosted runtime. Run the download cell and save `phase5_7_raw_results.json`, including on a recorded failure. For insufficient memory, use a fresh GPU runtime before retrying.
4. After a **completed** capture, run the comparison cell and upload only `experiments/cloud/phase5_7/dist/phase5_7_review_inputs.zip`. Each upload gets its own directory. ZIP filenames may carry browser suffixes. The review ZIP's five internal documents are checked for exact membership, duplicates and recorded SHA-256 digests before evaluation.
5. Save `phase5_7_comparison.json` alongside the raw file in the local ignored `experiments/cloud/phase5_7/results/` directory if desired. Then use **Runtime → Disconnect and delete runtime**.

The comparison reports damage-label agreement, missed or extra positive labels, parser compliance, uncertainty, structured field coverage, and timing and memory deltas against both baselines. Review narrative labels and the visual support for component, location, evidence, uncertainty and instruction compliance manually. The decomposed questions assess damage categories only. Model-loading time can include the network download, and CUDA peaks describe PyTorch allocator memory. The single development image supports case-by-case review.

Rebuild both ZIPs from the project root into a fresh directory:

```powershell
.\.venv\Scripts\python.exe -m experiments.cloud.phase5_7.build_package --output .\experiments\cloud\phase5_7\dist\rebuild
```

## Phase 5.8 · Extended development evaluation

The dataset validator found **46 registered images, 9 verified development images and 37 unverified/unassigned images**, with zero errors and 24 warnings about incomplete fields on excluded rows. There are zero assigned test images. The nine verified rows carry these labels, with one image carrying both crack and spalling.

| Reference label | Images |
| --- | ---: |
| Crack | 1 |
| Corrosion | 2 |
| Spalling | 4 |
| Exposed reinforcement | 0 |
| No visible damage | 1 |
| Uncertain | 2 |

The pilot exports and their capture-package checksums were validated and preserved. The batch builder records the Phase 5.5–5.7 hashes in `dist/phase5_8_baseline_checksums.json`. The baseline notebook uses the same three pinned checkpoints and prompting modes. Its plan contains **81 trials** across three models, nine images and three modes. The decomposed mode runs four questions per trial, so the baseline comprises **162 model generations**. The optional refined notebook adds **9 structured trials and 9 generations** under a separate Qwen-only profile. It uses the same semantic parser and asks for an explicit check that the damage list matches the evidence.

### Colab execution and resumption

1. Upload [the baseline notebook](experiments/cloud/phase5_8/phase5_8_colab.ipynb) through **File → Upload notebook** in [Colab](https://colab.research.google.com/). Select **Runtime → Change runtime type → T4 GPU** and connect. Use private storage for the attributed [CC BY-NC 4.0 development images](https://github.com/phiyodr/dacl10k-toolkit#-data).
2. Run the environment check. Upload only `experiments/cloud/phase5_8/dist/phase5_8_inference.zip` when prompted. The upload uses a unique directory and checks ZIP membership and the nine image digests. Run the next cell to verify CUDA FP16 and mount Google Drive. The default journal is `MyDrive/bridge_phase5_8/development_v1/baseline/`.
3. Run **Capture or resume**. The runner loads one model at a time, saves each completed mode to Drive, and clears GPU memory before proceeding. Checkpoint files are cached on the hosted runtime disk. After a disconnect, reconnect and repeat the setup with the same ZIP and run name. The journal validates the stored plan and skips committed trials. An interrupted trial that was never committed runs again. Keep one writer per journal directory.
4. Run the raw export cell to download a uniquely named capture. For evaluation, upload only `experiments/cloud/phase5_8/dist/phase5_8_references.zip`. The evaluation validates the reference checksum and its binding to the inference ZIP. Save the comparison alongside the raw file under the journal's `exports/` directory or locally under the ignored `experiments/cloud/phase5_8/results/`.
5. Use the [manual visual review template](experiments/cloud/phase5_8/manual_review_template.md) to review the narrative and structured outputs and assess cross-mode consistency. To compute narrative label metrics, supply independent manual judgments using the optional mapping in the evaluation cell.
6. For the optional prompt experiment, open [the Qwen refinement notebook](experiments/cloud/phase5_8/phase5_8_qwen_refined_colab.ipynb) in a fresh GPU runtime and repeat the steps with the same two ZIPs. Its results are under `development_v1/qwen_structured_refined/`. Compare it with the original Qwen structured mode case by case and report it as a separate development experiment.

Rebuild the matched ZIPs into a new directory from the repository root:

```powershell
.\.venv\Scripts\python.exe -m experiments.cloud.phase5_8.build_package --output .\experiments\cloud\phase5_8\dist\rebuild
```

### Metric definitions

- A verified `uncertain` reference stays in the capture and uncertainty review. It is excluded from label-set and confusion counts. A verified `no_visible_damage` reference is a definite negative for each defect and a positive for the no-visible-damage condition.
- Exact agreement uses eligible images with all decisions resolved. Full prediction coverage divides that scorable count by all seven definite references, including unfinished and abstained cases in the denominator. A partial decomposed output scores only definite answers at the class level. The no-visible-damage decision is positive only after four definite No answers and negative after any Yes.
- A structured response accepted with definite labels treats unlisted classes as absent. A parser fallback or an explicit uncertain label leaves all classes unresolved. Narrative labels require manual coding. An empty, ambiguous, or unaddressed narrative claim leaves its class unresolved. An unknown prediction contributes neither a false positive nor a false negative. Additional positives and missed labels count explicit positive and negative decisions against the verified reference.
- Precision is TP divided by TP plus FP. Recall is TP divided by TP plus FN over assessed positive references. F1 uses `2 TP / (2 TP + FP + FN)`. A zero denominator returns JSON `null`. Per-class F1 is also null when no positive references are assessed. Exposed reinforcement currently has zero reference support. A definite exposed-reinforcement Yes on a definite reference can still count as a false positive. Micro F1 pools the four defect classes, including such false positives. Macro F1 averages the defect classes with supported F1. The no-visible-damage condition is reported separately from defect micro and macro F1.
- Structured acceptance uses the existing parser, including accepted explicit uncertainty. Decomposed compliance reports both the fraction with four recognized answers and the fraction of recognized individual answers. A valid Uncertain answer is format-compliant. Fallback, explicit uncertainty, unresolved predictions and coverage are reported separately. Timing summaries use completed trials and include CUDA synchronization. Peak memory comes from the PyTorch allocator. Per-load records include runtime versions and can include checkpoint download time.

The earlier single-image timings imply roughly 3.7 minutes of generation across the nine images and about 55 seconds of total model loading if the earlier conditions repeat. Allow a rough **5–15 minutes on a T4**, plus any additional cold-download or Colab setup time. Longer responses and larger images can increase runtime. Prior peaks were about **1.03 GiB** for 256M, **1.50 GiB** for 500M and **4.17 GiB** for Qwen. The run requires **3 GiB free** before loading either SmolVLM and **7 GiB free** before Qwen. These remain small development-set measurements. Final selection needs coverage, visual review and a later independent evaluation.

## Application pipeline · vision, visual severity, and draft reports

`InspectionPipeline.inspect(Path(...))` validates and prepares one image with the existing Pillow preprocessing. It passes the prepared image to a `VisionBackend` and uses the Phase 5.8 refined structured prompt. The existing parser checks each label against the visible evidence text. A format or semantic failure gets one corrective generation at most, with both raw responses retained. A second invalid response becomes uncertain. A valid uncertain response is accepted without a retry. Backend failures produce an uncertain observation with a separate status.

`CachedQwenBackend` wraps the pinned Phase 5.7 Qwen model, using CUDA FP16 and an existing cache. It loads lazily and can reuse a model across single-image requests. The model receives the prepared RGB image and prompt. A future cloud client can implement the same `generate(image, prompt, *, max_new_tokens) -> str` method, expose the actual model name, revision and `run_kind`, and translate request failures to `VisionBackendError`. Keep credentials in the deployment environment and keep local filenames and verified evaluation labels out of model requests. The pipeline retains input validation, response validation, retries, severity, and report generation when the backend changes.

### Provisional severity rubric

| Result | Evidence required |
| --- | --- |
| Low | A clear view with no visible damage, or deterioration described as both localized and superficial. |
| Moderate | Distributed or repeated deterioration, widespread deterioration without a pronounced cue, or a pronounced visible material effect whose wider extent is unestablished. |
| High | Widespread deterioration together with pronounced visible material effects, such as deep cavities or visibly displaced fragments. |
| Uncertain | Missing or limited evidence, inconsistent cues, missing damage location, an invalid observation, or insufficient description of extent and appearance. |

The rules interpret qualitative descriptions of the photographed surface. Negated and hedged extent cues do not increase severity. A damage label alone cannot assign severity. Each decision records a justification, the rules that fired, and the provisional rubric version. Engineering guideline integration and inspector review are required to validate this rubric for use on real structures.

### Draft report schema

| JSON field | Contents |
| --- | --- |
| `schema_version`, `inspection_id`, `inspected_at_utc`, `run_kind` | Format version, UUID, UTC timestamp, and model or synthetic provenance. |
| `image`, `model` | Image name, oriented and processed dimensions, color mode, and model name and revision. |
| `vision.observation`, `vision.attempts` | Component, labels, location, evidence, uncertainty, validation status, and generation trace. |
| `visual_severity` | Category, justification, rules fired, and rubric version. |
| `limitations`, `suggested_inspection_follow_up` | Image and interpretation limits, plus a request for inspector confirmation or additional views. |
| `reference_status`, `retrieved_engineering_references` | Empty reference list with a pending-integration status by default. |
| `human_inspector_review_required` | Always true. |

`render_json` preserves raw model responses for audit. `render_markdown` presents the accepted observations, visual severity and limitations as a draft for human review. `KnowledgeRetriever.retrieve(observation, severity)` provides the integration point for retrieved evidence with source and section identifiers. The report keeps that evidence separate from the observation and severity fields.

### Run a synthetic inspection on Windows

From the project root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m src.bridge_inspection synthetic-demo --output-dir .\outputs\synthetic
```

This creates a labeled synthetic test image in a temporary directory and writes JSON and Markdown reports with the `synthetic_` filename prefix. Example report excerpt:

> **SYNTHETIC DEMONSTRATION — mocked output on a generated test image.**
>
> **Human inspector review required.**
>
> The synthetic concrete panel shows a localized patch of shallow chipped concrete at the lower left. Reported damage is spalling. Visual severity is **Low** under the provisional localized-and-superficial rule. An inspector would confirm the visible location and extent in an additional view. Engineering references are pending integration.

### Run Qwen inspection on a hosted CUDA runtime

Use the project root on the hosted CUDA runtime with the Phase 5.7-compatible dependencies and its pinned checkpoint cached. For the Phase 5.7 cache location:

```bash
python -m src.bridge_inspection inspect /content/bridge-photo.jpg --cache-dir /content/bridge_phase5_7_model_cache --output-dir /content/inspection_outputs
```

The application opens the checkpoint in cache-only mode. In a fresh **hosted** runtime, you can prepare that cache from a notebook cell before running the inspection command:

```python
from pathlib import Path
from huggingface_hub import snapshot_download
from experiments.cloud.phase5_7.qwen_adapter import MODEL_FILES, MODEL_SPEC

snapshot_download(
    MODEL_SPEC.repo_id,
    revision=MODEL_SPEC.revision,
    cache_dir=Path("/content/bridge_phase5_7_model_cache"),
    allow_patterns=MODEL_FILES,
    token=False,
)
```

Run the local unit tests with:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

## Phase 8 · Knowledge base, retrieval and evidence reasoning

The [starter catalog](src/bridge_inspection/retrieval/seed/catalog.json) contains attributed summaries of FHWA LTBP research protocols, NTSB investigation HIR-24-02, and an archived Government of India highway structures circular hosted by MoRTH. The US material provides research and case context. Verify the current jurisdiction, edition, and component scope before applying any source. The Indian circular is historical. Current licensed IRC guidance and owner-approved routine inspection reports are still needed. Obtain current circulars through [MoRTH](https://morth.gov.in/) and licensed publications from the [Indian Roads Congress](https://www.irc.nic.in/). Add owner-provided cases only after authorization and de-identification. The local FHWA and MoRTH links and NTSB source are recorded in the starter catalog. [FHWA LTBP protocols](https://www.fhwa.dot.gov/publications/research/infrastructure/structures/ltbp/16007/index.cfm) · [NTSB HIR-24-02](https://www.ntsb.gov/investigations/accidentreports/reports/hir2402.pdf) · [MoRTH archival circular](https://morth.nic.in/sites/default/files/comprehensive_compendium_circular/4320.3%20-%202.3.83.pdf)

The NTSB PDF is archived locally at `data/historical_cases/ntsb-hir-24-02.pdf`. Its SHA-256 is `d22ae610f11aa866ec0cf21a0a33e8885b0e77da0bbc736213e49a02556b607e`. The PDF is encrypted, so the catalog uses a verified paraphrase from the published report. The MoRTH direct download returned a non-PDF response. The catalog uses a verified paraphrase from its official published circular. Ingestion of protected or scanned PDFs requires an authorized text export or a verified excerpt.

Add optional `catalog.json` files beside local source documents under `data/guidelines/` or `data/historical_cases/`. Catalogs have a `records` array. Each entry requires `source_id`, `title`, `author`, `category` (`guideline`, `historical_case`, or `general_knowledge`), `verification_status`, `usage_terms`, a URL or catalog-local document reference, and source text. Supply `year` when known and `damage_types` from the four defect labels to scope a section. Use inline `text` with a `locator`, or provide `file` for Markdown, TXT, JSON with a `text` property, or text-based PDF. Text files need an actual section name in `locator`. PDFs derive locators from the one-based PDF page number, and optional `pages` limits the selection. Use an independently checked transcription for image-only pages. Set `verified` after checking the text against the source and its usage terms. Synthetic fixtures use separate catalogs and indexes. The production loader admits verified authentic records.

The index normalizes overlapping chunks, drops duplicate text, and uses FAISS inner product over normalized 384-dimensional MiniLM embeddings. Retrieval queries combine validated damage labels, component, location, evidence, recognized qualitative cues, and uncertainty. Search returns up to three sections by default after a cosine threshold and a damage-scope filter. Similarity measures text relevance. The deterministic reasoning links those sections and catalog excerpts to the shared observed labels or general context. The rubric keeps its image-derived level and rule IDs. When evidence is unavailable or insufficient, the report records that status with an empty reference list. If curators explicitly record differing `review_position` values for the same `review_topic`, the report flags the disagreement for engineer review.

### Install and build the index on Windows

Use the existing Python 3.11 x64 virtual environment. For a fresh environment, complete the CPU installation earlier in this README first.

```powershell
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -c requirements.txt -r requirements-web.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m src.bridge_inspection.retrieval build --allow-embedding-download
.\.venv\Scripts\python.exe -m src.bridge_inspection.retrieval inspect
```

The download flag permits only the pinned Apache-2.0 MiniLM checkpoint at revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, about 91 MB in safetensors plus configuration. The CPU loader checks for 2 GiB free RAM first. Subsequent index and query operations use the local cache. Rebuild into a new index generation after editing a reviewed catalog:

```powershell
.\.venv\Scripts\python.exe -m src.bridge_inspection.retrieval rebuild --catalog .\data\guidelines\catalog.json --catalog .\data\historical_cases\catalog.json
```

Include only the optional catalog files you have populated. The CLI exposes `--index-dir`, `--cache-dir`, `--chunk-words`, and `--overlap-words`. A successful rebuild publishes a new pointer after writing its FAISS index and checksummed metadata. Restart the API to pick up a new generation. The API can start with an empty or unavailable index.

## Phase 9 · FastAPI, SQLite and React integration

### Start the private local API

Install the web requirements into the existing virtual environment. A populated database from before authentication requires the explicit backup and migration in [Database migrations and legacy ownership](docs/engineering/database_migrations.md).

```powershell
.\.venv\Scripts\python.exe -m pip install -c requirements.txt -r requirements-web.txt
$env:BRIDGE_SECURITY_MODE = 'local'
$env:BRIDGE_INFERENCE_MODE = 'synthetic'
$env:BRIDGE_DB_PATH = 'outputs/backend/inspections.sqlite3'
.\.venv\Scripts\python.exe -m backend.admin_cli bootstrap-admin --name 'BridgeInspect Administrator' --email 'replace-with-controlled-address@example.test'
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --no-proxy-headers --no-access-log
```

Run the bootstrap command once. It prompts for a passphrase without echo. Start the frontend from `frontend` with `npm.cmd run dev` and use `http://127.0.0.1:5173/`. Register an engineer and approve the account from the administrator page. Sign in as that engineer to upload a test file. Synthetic mode validates the submitted upload and runs the pipeline against a clearly labeled generated fixture.

The local API schema is available at `http://127.0.0.1:8000/docs`. To generate a disposable PNG for browser testing, run:

```powershell
.\.venv\Scripts\python.exe -c "from pathlib import Path; from src.bridge_inspection.synthetic_demo import create_synthetic_image; p = Path('outputs/synthetic_upload.png'); p.parent.mkdir(exist_ok=True); create_synthetic_image(p)"
```

| API route | Contract |
| --- | --- |
| `GET /api/health` | Minimal liveness. HTTP 200 while the API is serving, including during warm-up. |
| `GET /api/ready` | Authenticated database, inference, and knowledge readiness. HTTP 200 when inspections can start, including explicit degraded retrieval. Otherwise HTTP 503. |
| `/api/auth/*`, `/api/admin/*` | Cookie session, profile, password and administrator APIs. See the [authentication contracts](docs/engineering/authentication_architecture.md). |
| `GET /api/system/info` | Mode, model revision, readiness, knowledge states, upload limits, and inspection deadline. |
| `POST /api/inspections` | One multipart JPG, JPEG, or PNG in `file`. Optional `Idempotency-Key`. HTTP 201 for a new result or 200 for a saved replay. |
| `GET /api/inspections?limit=20&offset=0` | Paginated summaries and matching total, newest first. Optional `search`, `run_kind`, `severity`, `inference_mode`, and `review_status`. |
| `GET /api/inspections/statistics` | Aggregate counts over all matching records plus the five newest summaries. Optional `run_kind`. |
| `GET /api/inspections/{inspection_id}` | The original report and current engineer review. |
| `GET /api/inspections/{inspection_id}/report/json` | JSON attachment with the original assessment and separate `engineer_review`. |
| `GET /api/inspections/{inspection_id}/report/markdown` | Markdown attachment with a separate engineer review section. |
| `PATCH /api/inspections/{inspection_id}/review` | JSON with `status` and/or `notes`. Status values are `pending`, `in_review`, `reviewed`, or `needs_follow_up`. Empty notes clear the notes. |
| `GET /api/knowledge/status` | Separate FAISS and MiniLM states, embedding identity, categories, and counts. |

Example excerpt from a synthetic response:

```json
{
  "report": {
    "schema_version": 2,
    "run_kind": "synthetic",
    "inference_mode": "synthetic",
    "inference_provenance": "synthetic_fixture",
    "image": {"filename": "synthetic_concrete_panel.png"},
    "model": {"name": "synthetic/scripted-fixture", "revision": "demo-v1"},
    "visual_severity": {"level": "Low"},
    "human_inspector_review_required": true
  },
  "review": {"status": "pending", "notes": "", "updated_at_utc": null}
}
```

Errors use `{"error":{"code":"invalid_image","message":"The uploaded file could not be decoded as an image."}}`. Expect 401 for missing or incorrect required authentication, 404 for unknown inspections, 411 for an upload missing Content-Length, 413 for byte or dimension limits, 415 for unsupported or mismatched formats, 422 for validation failures, and 503 for unavailable inference or storage.

### Storage, configuration and hosted inference

Each SQLite row stores its inspection UUID, UTC timestamp, inference mode, immutable JSON and Markdown snapshots, review status, reviewer notes, and review update timestamp. Genuine inspections also save an owner-protected JPEG preview in a separate SQLite table, limited to 1280 pixels on the longest edge with metadata removed. History, comparison and detail pages use these previews. Original uploads remain temporary. Synthetic reports and older records without a matched photograph have no saved preview. Keep SQLite backups private because they contain inspection photos. SQLite, generated exports, the vector index and the embedding cache stay out of version control.

| Environment variable | Default or use |
| --- | --- |
| `BRIDGE_INFERENCE_MODE` | `synthetic`, `hosted_cuda`, or `remote_gpu`. |
| `BRIDGE_DB_PATH` | `outputs/backend/inspections.sqlite3`. Keep a stable path for independent history. |
| `BRIDGE_KNOWLEDGE_INDEX`, `BRIDGE_EMBEDDING_CACHE` | `outputs/knowledge_index`, `.cache/knowledge_embeddings`. |
| `BRIDGE_TOP_K`, `BRIDGE_MIN_SIMILARITY` | 3 sections, cosine threshold 0.35. |
| `BRIDGE_UPLOAD_MAX_BYTES`, `BRIDGE_MAX_IMAGE_EDGE`, `BRIDGE_MAX_IMAGE_PIXELS` | 8 MiB, 8192 pixels, 24 million pixels. |
| `BRIDGE_SECURITY_MODE`, `BRIDGE_PUBLIC_ORIGIN` | Loopback-only `local` by default. `production` requires an exact HTTPS same-origin frontend/API origin. |
| `BRIDGE_CORS_ORIGINS` | Optional allowlist of documented loopback origins, for local mode. |
| `BRIDGE_QWEN_CACHE` | Existing pinned CUDA checkpoint cache for the private hosted runtime. |
| `BRIDGE_GPU_ORIGIN`, `BRIDGE_GPU_TOKEN` | Operator-approved HTTPS origin and private worker credential for `remote_gpu`. |
| `BRIDGE_SESSION_SECONDS` | Fixed cookie-session lifetime. Defaults to 28800 seconds. |
| `BRIDGE_*_LIMIT`, `BRIDGE_RATE_WINDOW_SECONDS` | Authentication, submission, inference and download limits. See [Security hardening](docs/engineering/security_hardening.md). |
| `BRIDGE_INSPECTION_WORKERS`, `BRIDGE_INSPECTION_QUEUE` | One active worker and two waiting uploads by default. Workers may be set to 1–4 for synthetic mode. CUDA always uses one worker. Queue limit is 0–8 per process. |
| `BRIDGE_QUEUE_TIMEOUT_SECONDS` | 10 seconds of waiting for a worker after upload validation at the multipart boundary. |
| `BRIDGE_INSPECTION_TIMEOUT_SECONDS` | 120-second response deadline including multipart upload, queue and result wait. The browser allows five extra seconds for transport. |
| `BRIDGE_LOG_LEVEL` | `DEBUG`, `INFO` (default), `WARNING`, or `ERROR`. The Uvicorn log level can further filter events. |

FastAPI owns one FAISS index and one MiniLM warm-up per process. Load the index once, then warm MiniLM in a background thread under the existing 2 GiB memory guard. **Wait for `/api/ready` before submitting the first inspection.** The browser checks readiness during startup. A missing or invalid index skips MiniLM. A failed warm-up permits clearly marked inspections without engineering references. To pick up a rebuilt index or retry failed initialization, restart the API after resolving the cause.

Run a single Uvicorn process for the current deployment shape. The API admits a bounded number of uploads and queues blocking work off the async event loop. A full queue, expired queue wait, or warming service returns 503 with `Retry-After`. A missed response deadline returns 504. **Cancel wait** and navigation cancel the browser request. Queued work can be discarded on disconnect. Once blocking inference starts it can finish and save its result, and retains its worker slot until it ends.

Retry the same selected file to reuse its `Idempotency-Key`. SQLite binds a validated key to the engineer account and the exact bytes and filename. A repeat can return 409 while active or replay the saved report and current review with HTTP 200 and `Idempotency-Replayed: true`. A different upload with the same bound key returns 409. Clients that omit the header create independent records. Keep the page open to reuse a browser key. If the page was closed after an interrupted submission, check history for the saved result.

SQLite version 2 adds accounts, sessions, engineer ownership, actor-attributed reviews and redacted events. Existing reports and reviews remain intact and unassigned until an administrator assigns ownership. Requests and worker logs share a server-generated `X-Request-ID`, with cold initialization timed separately. React history fetches one page per query. Dashboard totals and distributions use the complete selected account scope.

Run hosted CUDA only in a private environment with one application process on the assigned GPU, TLS and managed credentials. All inspection modes require a signed-in engineer. In `remote_gpu` mode, the laptop transfers only the prepared image and approved prompt selector. Local services retain validation, retrieval, the severity rubric, reports and ownership.

The final local synthetic benchmark reached readiness in **6.77 seconds**, including **6.11 seconds** of MiniLM warm-up. Its first indexed upload after readiness took **78 ms**, compared with **30.67 seconds** for the audit's first upload, which included cold initialization. Warm indexed uploads took **36–37 ms**. [Phase 11B/11C measurements and verification](docs/engineering/performance_optimization.md)

The React dashboard uses the OpenAPI contracts with multipart upload and independent report IDs. It displays observation, visual severity, sources, and reasoning separately and shows engineer review alongside the immutable assessment. The attachment routes provide report downloads. A production browser deployment needs approved service authentication with GPU credentials held server-side.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

Remaining work includes hosted live integration, broader licensed knowledge coverage, rubric validation, and independent model evaluation.

## Phase 10 · BridgeInspect AI web dashboard

For the loopback website and optional Google sign-in, see [Local Google sign-in setup](docs/engineering/google_sign_in.md).

The local full-stack application uses React, Vite, TypeScript, Tailwind CSS, React Router, Lucide React, Recharts, and a typed Fetch client. The dashboard reads inspection counts, severity, labels and review status from saved reports and distinguishes synthetic records from model inference. Local CPU validation supports paired uploads. Other modes use the single-image form. Both workflows share history, detailed reports and engineer review.

| Frontend path | Purpose |
| --- | --- |
| `frontend/src/pages/` | Dashboard, upload, results, history, knowledge, account, and administration. |
| `frontend/src/layouts/`, `frontend/src/components/` | Responsive shell, reports, status indicators, tables and charts. |
| `frontend/src/services/`, `frontend/src/types/` | Typed client for readiness, inspection, history, review, and report operations. |
| `frontend/src/hooks/`, `frontend/src/utils/` | Request state, presentation helpers, and upload validation. |
| `frontend/public/` | Local dashboard photo for illustration. |
| `frontend/package-lock.json` | Reproducible dependency tree. |

### Frontend development with Vite

Use **Node.js 22.13+ on the 22.x line, or Node.js 24 LTS, with npm 10 or newer**. The local environment was verified with Node.js 22.19.0 and npm 10.9.3. Complete the [private API startup](#start-the-private-local-api) first.

In a second PowerShell terminal at the project root:

```powershell
Set-Location .\frontend
npm.cmd ci
npm.cmd run dev
```

Open [BridgeInspect AI](http://127.0.0.1:5173/) and sign in with an approved account. For Google sign-in, use the [local validation website](#run-the-local-validation-website) on port 8000. The Vite server listens on loopback and proxies `/api` to `http://127.0.0.1:8000`. Use `frontend/.env.example` only when you need to override the development proxy target. The frontend makes same-origin API requests.

### Reports, history, and knowledge

- **Compare inspections** lets an engineer select two saved reports from their own history. The authenticated `GET /api/inspections/compare` route takes `first_id` and `second_id`, checks ownership of both reports, and retrieves current engineering context for each real assessment. It suggests an order for human follow-up when the visual grades and relevant references support one, shows similar visual priority for supported ties, and abstains for synthetic reports, uncertain grades, missing context or conflicting evidence. The comparison reuses the current browser image preview when available. Saved reports and review records are unchanged by comparison.
- In synthetic mode, the browser previews the submitted photo and the backend validates it. The returned observations describe a generated fixture. A persistent mode banner, report-specific notice, and history labels identify synthetic records.
- Inspection reports open with a concise summary. Seven expandable sections retain the observations, severity rubric, citations, uncertainty and model trace. The current browser workspace can show the latest uploaded image with its report. A refreshed workspace shows saved metadata. Review history opens under **Engineer review**.
- JSON includes the original saved assessment and the current review. Markdown uses a summary-first presentation export while the original saved Markdown remains intact. Browser print expands the technical sections and includes the saved review. [Report UX and verification](docs/engineering/report_ux_optimization.md)
- The UI reads server upload limits and embedding dimensions from `GET /api/system/info`, and saved damage labels from the owner-scoped history summaries.
- The knowledge view displays available categories and counts. Attributed source details appear in reports when retrieved. A future complete catalog browser would need a paginated, read-only `GET /api/knowledge/sources` returning public attribution metadata by source ID. It should keep private local paths and documents server-side.
- The dashboard photo is illustrative. [Babak Habibi on Unsplash](https://unsplash.com/photos/the-underside-of-a-bridge-over-a-river-L4gJ1Go7BmM) · [Unsplash License](https://unsplash.com/license)

### Verify the full stack

```powershell
# From the project root
.\.venv\Scripts\python.exe -m unittest discover -s tests
Set-Location .\frontend
npm.cmd run typecheck
npm.cmd run lint
npm.cmd test
npm.cmd run build
```

With both servers running, sign in as an active engineer and check the connected status and synthetic banner. Upload two JPG or PNG test files separately. Open both saved records, update one review, and download both report formats. Sign in as a second approved engineer to verify isolation. Restart FastAPI with the same `BRIDGE_DB_PATH` and confirm the first engineer's records and review persist.

### Hosted GPU readiness

The browser uses the same report contract for synthetic and model runs. The Phase 11G.1 Tesla T4 pilot completed, and all eight replies failed the required format. The Phase 11G.3 Colab captures verified image-specific answers from Qwen3-VL-2B and 4B, with spalling recognition still inconclusive. Phase 12A prepared the dacl10k split and training smoke test. Phase 12B completed LoRA training and held-out evaluation. Subsequent work converted the trained adapter for Windows CPU validation. See [current progress](#project-status-21-december-2026) for the latest limitations.

- [Remote inference contract, security, readiness and recovery](docs/engineering/remote_inference_architecture.md)
- [Colab package and supported GPU runtime](docs/engineering/gpu_deployment_guide.md)
- [Phase 11G.1 prompt, validation and evaluation protocol](docs/engineering/vision_output_refinement.md)
- [Phase 11G.3 diagnosis, notebook instructions and local comparison](docs/engineering/vlm_diagnosis.md)
- [Phase 12A dataset counts, LoRA smoke test and held-out evaluation](docs/engineering/phase12a_finetuning.md)
- [Phase 12B full training, severity review and adapter inference](docs/engineering/phase12b_training.md)
- [Phase 13B trained adapter verification, startup and Colab fallback](docs/engineering/phase13b_finetuned_integration.md)
- [Phase 13C evidence validation, two-photo Colab retest and live acceptance](docs/engineering/phase13c_visual_evidence.md)
- [Phase 13C private Kaggle retest from PowerShell](docs/engineering/phase13c_kaggle.md)
- [Phase 13D finding severity and active Colab retest](docs/engineering/phase13d_visual_severity.md)
- [Phase 13E direct visual attributes and website acceptance](docs/engineering/phase13e_visual_attributes.md)
- [Phase 14B Windows CPU feasibility and trained GGUF conversion](docs/engineering/phase14b_cpu_feasibility.md)
- [Phase 14C trained GGUF validation on Windows CPU](docs/engineering/phase14c_cpu_validation.md)
- [Phase 14D selective LoRA, screened evidence and supervised CPU jobs](docs/engineering/phase14d_cpu_reliability.md)
- [Phase 14E evidence fusion and frozen CPU validation](docs/engineering/phase14e_evidence_fusion.md)
- [Phase 14F semantic evidence and recall validation](docs/engineering/phase14f_semantic_evidence.md)
- [Local startup and two-image full-stack verification](docs/engineering/live_inference_verification.md)

Build the four-image pilot from the project root using a fresh output directory. Open [the Phase 11G.1 notebook](experiments/cloud/phase11g_1/phase11g_1_colab.ipynb) in Colab, select an assigned GPU, and upload only the inference ZIP when asked. Use its SHA-256 from `SHA256SUMS.txt`. Keep the separate reference file local for the post-inference comparison.

```powershell
.\.venv\Scripts\python.exe -m experiments.cloud.phase11g_1.build_package --output experiments/cloud/phase11g_1/dist/new-build
```

### Vercel frontend preview

Use `frontend/` as the Vercel project root for the static build. The checked-in `frontend/vercel.json` configures security headers and direct navigation. A standalone static preview can display the sign-in screen. An integrated workspace needs a same-origin route to FastAPI, durable storage, and an approved private inference backend. The local Vite proxy is used only in development.

## Phase 11D/11E · Identity and application security

- [Authentication architecture and administrator bootstrap](docs/engineering/authentication_architecture.md)
- [Database backup, migration, legacy assignment, and rollback](docs/engineering/database_migrations.md)
- [Security controls, dependency triage, and verification](docs/engineering/security_hardening.md)
