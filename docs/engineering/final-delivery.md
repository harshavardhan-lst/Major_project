# BridgeInspect AI | Academic delivery

Implementation frozen at `a4c417a` on `implementation/simple-screening`. The delivery commit updates documentation only. The application helps an approved engineer decide which photograph to examine first. Site inspection and maintenance decisions require professional review.

## Architecture

```mermaid
flowchart TD
    UI[React portal] --> API[Loopback FastAPI and session checks]
    API --> DB[(SQLite accounts and owned reports)]
    API --> IMG[Validate and prepare each photograph]
    IMG --> CPU[Guarded llama.cpp CPU worker]
    CPU --> E[Recognition and screened evidence]
    IMG --> MASK[SegFormer ONNX candidate overlay]
    E --> R[Component-aware local knowledge retrieval]
    E --> DB
    R --> DB
    MASK --> UI
    DB --> S[Compare two owned model reports]
    S --> C[Category count and three sentences]
    S --> F[Scope checks and FHWA catalog fallback]
    C --> OUT[Screening view, PDF and JSON]
    F --> OUT
    DB --> B[Separate BVDI and engineer review]
```

| Module | Responsibility |
| --- | --- |
| `backend/local_validation.py`, `backend/main.py` | Serve the production React build and API on one origin. Authenticate, check CSRF and account ownership, validate uploads and persist individual results. |
| `backend/local_cpu.py`, `paging.py`, `evidence_adapter.py` | Run guarded sequential Qwen analysis. Use the recognition LoRA for target decisions, the optional evidence adapter separately and the base survey for corroboration. Launch requires 3.25 GiB each of available RAM and commit headroom. Emergency protection at 1 GiB and paging supervision remain active. |
| `backend/segmentation.py` | Run refined SegFormer-B0 with ONNX Runtime on CPU. Candidate masks support interactive inspection. Pixel coverage cannot establish physical extent. |
| `src/bridge_inspection/retrieval/` | Retrieve engineering context using the local knowledge index and compatible component scope. Keep guidance separate from image evidence. |
| `backend/visual_screening.py`, `backend/bvdi_routes.py` | Compare saved reports and supply screening results to the portal. |
| `backend/photo_estimate.py`, `src/bridge_inspection/bvdi.py`, `priority.py` | Keep experimental estimates, completion intervals, evidence-based assessment and engineer confirmations separate from default screening. Missing evidence can leave a grade unresolved. |
| `frontend/src/components/bvdi/` | BvdiReview coordinates the views. Screening presents the comparison. ComparisonPrint supports print export. |

## Preliminary visual screening

For each photograph, take the set D of target categories with a detector decision of **yes**. Let F be the distinct target categories present in screened findings. The targets are crack, corrosion, spalling and exposed reinforcement.

**Score = 25 × size of (D ∩ F)** under `visual_category_count_v1`.

| Distinct matches | Score | Screening label |
| --- | --- | --- |
| 0 | 0 | No supported indicators |
| 1 | 25 | Low |
| 2 | 50 | Moderate |
| 3 or 4 | 75 or 100 | High |

The larger score selects the photo for earlier review. Matching counts tie. The three sentences describe A, describe B and explain the count comparison. A detector-only positive remains a candidate. Duplicate mentions, uncertain responses, component type, mask coverage, references and experimental grades add no points. Missing target decisions or malformed decision values block scoring. A valid report with no matches can score zero even when damage is present.

These are project-defined screening bands. A single visually extensive defect can rank below several slight defects. No physical calibration or independently established relationship to urgency exists. Never use the score to certify safety or schedule repairs.

### FHWA evidence

`retrieval/screening_references.py` checks existing authentic references and fills gaps for supported categories from the reviewed [local catalog](../../src/bridge_inspection/retrieval/seed/catalog.json). It filters incompatible scopes and flags conditional references when component identity is unknown. The view includes protocol identifiers, excerpts, applicability and source links. Reviewers should check the material and component before applying a protocol. The fallback leaves stored inspections and scores unchanged. FHWA-HRT-16-007 supplies field procedures. It does not establish this ranking.

## Training and evaluation records

Historical measurements below come from private training and evaluation records. No retraining or new benchmark was performed for this release.

**Qwen3-VL-2B-Instruct** revision `89644892e4d85e24eaac8bacfd4f463576704203`. The dacl10k split used 512 training, 64 validation and 64 test images. Training used 1,928 recognition examples per epoch, frozen vision, FP16 on a Tesla T4, AdamW at 0.0001 and rank-8 query/value LoRA with alpha 16, dropout 0.05 and 1,605,632 trainable parameters.

| Epoch | Training loss | Validation loss |
| --- | ---: | ---: |
| 1 | 0.2251 | 0.2143 |
| 2 selected | 0.1844 | 0.1785 |
| 3 | 0.1668 | 0.1846 |

The archived recognition test had 242 known decisions and 14 unknowns. Exact agreement used only the 50 fully labelled photographs.

| Recognition model | Micro precision | Recall | F1 | Exact agreement |
| --- | ---: | ---: | ---: | ---: |
| Base | 57.83% | 55.81% | 56.80% | 9/50 |
| Epoch 2 | 78.89% | 82.56% | 80.68% | 24/50 |

Source records include `training_results.json` and `held_out_7c25a191.json`. These metrics apply to recognition before local conversion and screening. The separate evidence adapter's 64-image evaluation recorded 100% valid JSON but only 23.53% zone accuracy on reference positives. Treat proposed zones as suggestions.

**Refined SegFormer-B0** used 1,280 training, 64 validation and 80 test photos. Epoch 14 had validation macro IoU 34.01%. The test record `outputs/segformer-refined/final.json` reports pooled IoU 33.89%, Dice 50.63%, pixel precision 46.81% and recall 55.12%. Macro and pooled metrics aggregate differently.

| Test class | IoU | Dice |
| --- | ---: | ---: |
| Crack | 46.21% | 63.21% |
| Corrosion | 29.58% | 45.65% |
| Spalling | 31.59% | 48.01% |
| Exposed reinforcement | 21.41% | 35.27% |

Localization did not meet the measurement gate. Masks remain diagnostic.

## Installation on Windows

Use 64-bit Windows, Python 3.11 and Node.js 22 with npm. Run PowerShell in a clean checkout. Existing installations can skip dependency setup.

```powershell
git clone --branch implementation/simple-screening https://github.com/harshavardhan-lst/Major_project.git
Set-Location Major_project
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.15.0+cpu'
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -c requirements.txt -r requirements-web.txt onnxruntime==1.23.2
.\.venv\Scripts\python.exe -m pip check
npm.cmd --prefix frontend ci
npm.cmd --prefix frontend run build
```

Restore approved artifacts separately. Keep the private folder layout and pinned files intact.

* Under `%USERPROFILE%\.bridgeinspect-private`, restore the prepared `phase14b` runtime including the cache, Windows llama.cpp b12977, Q4_K_M base and Q8_0 projector, plus `phase14d\adapter_epoch_2-f16.gguf`. See [CPU setup](phase14b_cpu_feasibility.md).
* For the tested dual-adapter setup restore `qwen-evidence-773fac4e\evidence-f16.gguf` under the same private root. Restore `BridgeInspect-refined.zip` to Downloads for overlays.
* Restore the approved local knowledge index and embedding cache at `outputs/knowledge_index` and `.cache/knowledge_embeddings`. Keep the existing SQLite database private. Never overwrite a working database during setup.

On a new, empty installation only, create the first administrator interactively.

```powershell
$env:BRIDGE_DB_PATH='outputs/backend/inspections-test.sqlite3'
$env:BRIDGE_INFERENCE_MODE='local_cpu_validation'
.\.venv\Scripts\python.exe -m backend.admin_cli bootstrap-admin --name 'BridgeInspect Administrator' --email (Read-Host 'Administrator email')
```

Start the prepared portal with one command.

```powershell
.\.venv\Scripts\python.exe -m backend.local_validation
```

Open http://127.0.0.1:8000/login. Register an engineer, approve the account as administrator, then sign in as the engineer. For optional OAuth use the [Google launcher](google_sign_in.md) instead. Follow the [demonstration steps](../../README.md#run-the-demonstration). If a memory guard interrupts analysis, let competing workloads finish and check history for completed reports before retrying.

## Verification

| Release check | Observed result |
| --- | --- |
| Python unittest discovery with private replay archive | 345 passed in 22.253 seconds |
| Frontend Vitest | 63 passed across 6 files |
| ESLint, TypeScript, production build and pip check | Passed |
| Local health and Google availability | Healthy API. Google disabled in the running environment. Live OAuth unverified. |
| Authenticated browser replay of real saved reports | Both orders rendered, including mobile width 390 px. Two-page PDFs each contained three linked protocols. |

The saved pair originally had no references. The final fallback displayed FLD-DC-VIC-005, FLD-DC-VIS-002 and FLD-DC-VIC-004 for the photo with supported cracking, corrosion and exposed reinforcement. Spalling remained unconfirmed. All three links were conditional topic guidance because component scope was unresolved. The other photo had no supported categories and no added references. Scores were 75/0 and 0/75 after reversal. The same physical photo was selected. The private reports were replayed in isolation without new model calls. Link annotations were checked locally.

Earlier live Windows CPU runs before the catalog fallback measured elapsed time from submission to screening, including worker startup and supervision.

| Pair | A / B | Selected | Elapsed |
| --- | --- | --- | ---: |
| Original | 25 / 75 | B | 104.756 s |
| Original reversed | 75 / 25 | A | 105.140 s |
| Prior test examples | 0 / 50 | B | 132.344 s |
| Prior test examples reversed | 50 / 0 | A | 126.424 s |

An earlier attempt stopped when available memory fell to 0.83 GiB. The guard remained enabled. These runs verify software behavior on two pairs. They cannot establish engineering priority accuracy or time saved by engineers.

## Limitations and future scope

Image quality, framing and correlated model errors can change the count. Missing findings can reduce it. Independent engineers should grade representative unseen pairs blind to predictions, record agreement and missed serious findings, and validate whether review order is useful. Separately validate localization, BVDI grades and real review time before field use. The private bundle contains browser captures and reports outside Git. Reproducing the full test suite requires the private replay archive through `BRIDGEINSPECT_REPLAY_ZIP`.
