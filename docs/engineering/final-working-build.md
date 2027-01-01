# BridgeInspect AI | Final working build

## Run locally on the prepared laptop

From the repository root in PowerShell, with port 8000 free, run

```powershell
.\.venv\Scripts\python.exe -m backend.local_validation
```

Open http://127.0.0.1:8000. Use an approved engineer account. After a checkout or frontend change, build once with `npm.cmd --prefix frontend run build`. The command uses the existing private database, CPU model files, knowledge index and built frontend. It does not install weights. The default DB is `outputs/backend/inspections-test.sqlite3` unless `BRIDGE_DB_PATH` is already set. Do not start a second server on the same port. See [Google sign-in](google_sign_in.md) for optional server-side setup.

Select **New inspection**, choose two distinct photographs, then **Analyze both images**. Keep the page open. If one upload fails, keep the same selections and retry the unfinished image. A cancelled browser wait can leave server work finishing, so check **Inspection history**. To reopen the pair select the same two records under **Compare inspections**. Reviewed assessments are order-specific. Use **Print report** and Save as PDF. JSON and Markdown downloads belong to each individual inspection.

## Data flow and implementation

```mermaid
flowchart TD
    A[Approved engineer and two uploads] --> B[Loopback FastAPI and upload checks]
    B --> C[One photo at a time under the Windows supervisor]
    C --> D[Qwen with trained LoRA for detection]
    D --> E[Base Qwen observations and evidence checks]
    E --> F[SegFormer diagnostic overlay]
    E --> G[Component and damage scoped FHWA guidance]
    E --> H[SQLite inspection and private preview]
    F --> H
    G --> H
    H --> I[Compare two owner-scoped reports]
    I --> J[Screened observations and unconfirmed draft]
    J --> K[Engineer checks and optional saved review]
    K --> L[BVDI completion intervals]
    I --> M[Preliminary evidence order]
    L --> M
    M --> N[Three sentences, sources and printable comparison]
```

- `LocalPair.tsx` displays the completed side's screened labels during the other upload and preserves the successful ID on retry. The API checks ownership and idempotency. No additional inference, speculative parallel workers or new caches.
- `BvdiReview.tsx` prepares screened non-conflicting rows once in the browser. It leaves the underlying initial model comparison untouched. Changing a row invalidates confirmation. Saved reviews, explicit rejections and unknowns are protected from reapplication. The first preview never creates a human record.
- `bvdi.py` uses the existing CI matrix to identify a useful clarification. Missing identity, conflicts, visibility and location take precedence. A finding whose maximum cannot exceed the leading lower bound cannot narrow the photo range. The prompt favors the highest remaining upper bound, including ties. This is a prompt choice only. The original completeness and confirmation rules still apply to grading.
- `EvidenceOrder.tsx` shows class-specific cues and gaps next to each image. Expand the field checks for protocol, locator, excerpt and source link. Local retrieval uses verified damage tags and component scope with MiniLM unloaded. FHWA LTBP protocols VIC-005, VIC-004, VIC-003 and VIS-002 describe documentation checks for applicable elements. They do not set a ranking. An unknown component can legitimately leave a finding without a match.
- `priority.py` uses existing eligibility, matched guidance and view comparability. A strictly separated range can support a provisional order. Equal priority requires complete matching reviewed grades. Missing or conflicting evidence prevents ordering. No mask percentage is a physical dimension.
- `ComparisonPrint.tsx` prints the authenticated photos and default candidate overlays, three sentences in A/B/reason order, model evidence, review state and attributable field checks independently of screen zoom. Manual observations enter the report only after confirmation. Keep reports private.

## Corrections and checks

| Problem | Change and verification |
|---|---|
| One failed guidance query blocked later photos until a restart | Reproduced the second lookup returning unavailable. `backend/service.py` permits subsequent queries after a query-level failure. Failed initialization remains blocked. `test_retrieval_failure_is_scoped_to_one_photo` checks an unavailable result and an I/O exception without exposing details. |
| A missing attribute could cause a redundant prompt even when another finding fixed the range | `test_prompt_only_for_a_field_that_can_change_photo_bounds` verifies dominated, tied and incomplete inputs. Grading still abstains when required information is missing. |
| Manual draft copy and repeated data entry | Client-side preparation with no extra preview request. Field tests check that conflict, unknown location and explicit rejection never become confirmed observations. |
| Long source links broadened a 390 px screen to 463 px after opening technical panels | Reproduced on the real saved comparison. Let source links wrap. Verified expanded mobile view and checked the comparison at 390, 768 and 1280 px. |
| Print quality depended on expanded panels | Dedicated print layout, browser PDF generation and text checks against the report IDs and three-sentence output. |

## Verification on the Windows CPU laptop

Fresh runs used the production React build, isolated loopback FastAPI, disposable approved accounts, temporary SQLite databases, trained local Qwen, SegFormer and the verified local catalog. Ten neutral upload names, ten fresh reports, zero manual damage entries. Only stored reports were reversed. No model or guard parameters changed.

| Pair | Earlier seconds | A / B seconds | New total seconds | Qwen calls A/B | Peak GiB | Draft values | Browser checks |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 97.092 | 33.954 / 45.368 | 79.961 | 7 / 8 | 2.229 | 4 | 109 |
| External | 92.263 | 50.209 / 43.894 | 94.830 | 11 / 8 | 2.242 | 4 | 113 |
| Similar deck views | 56.611 | 26.324 / 30.674 | 57.527 | 8 / 9 | 2.169 | 1 | 107 |
| Ambiguous views | 49.449 | 23.528 / 24.244 | 48.280 | 7 / 7 | 2.158 | 0 | 102 |
| Manifest target negatives | unavailable | 34.047 / 33.732 | 68.308 | 7 / 7 | 2.238 | 0 | 106 |

A and B measure upload to response headers. Total measures Analyze to the visible preliminary comparison, excluding sign-in, environment preparation and QA capture. Earlier values are historical successful hash-matched runs, not a controlled timing baseline. A more recent 82.022 s original comparison had downstream browser assertion failures. Four prior pairs are regression material. The remaining two photos came from the existing dacl10k test manifest with all four targets marked No. No independent unseen or engineering validation is claimed.

Median 68.308 s. Two of five runs finished below 60 s. Qwen calls alone took 54.766 s and 71.953 s on the first two pairs. Per-upload reference lookup took 0.033 to 0.962 ms. Skipping these lookups would not materially reduce latency. One isolated worker per upload, full-frame transport reuse and the off/on/off LoRA checks were retained. The timing variance does not demonstrate a speedup. RSS is sampled API plus worker memory, excluding the browser and potentially counting shared pages twice. Minimum available RAM was 3.644 GiB and minimum commit headroom 7.319 GiB. No guard stopped a run.

### What the system actually did

- On the original pair the model screened a crack on A and corrosion, spalling and exposed reinforcement on B. Both views were limited. The application requested clearer views. It linked applicable crack and concrete-loss protocols and did not attach a steel-girder protocol to a pillar.
- On the external pair the detector suggested all four classes on both photos. A retained cracking, corrosion and exposed bars. Concrete loss lacked corroborating physical cues. Focused responses lacked a class-specific cue or matching location evidence. A's component was unknown. B retained only cracking and needed a clearer view. The evidence engine preserved B's concrete crack reference.
- The similar pair retained one crack finding on B. Both remaining pairs lacked a screened finding. The two target negatives also received No on all detector questions. Raw mask candidates were not promoted to physical findings.
- All ten grades remained Uncertain. No case supplied enough validated observations for a defensible automatic order. Each comparison returned three sentences and the same abstention on reversal. Zero automatic grade coverage is a material limitation. Neither accuracy nor engineering time saved was measured.
- Initially, copying a draft took one action per eligible pair. Now preparation takes zero clicks. Nine of fourteen suggested rows across three eligible pairs received unconfirmed presence drafts. No location, spread or material effect was auto-filled on these cases. This saves three optional copy actions, not nine required confirmations. No engineer approvals were simulated in genuine runs. The existing photo review, comparability and final confirmation checks still apply.

### Regression scope

- `.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v` passed 314 tests. These include Google authentication contract tests, upload validation, ownership, cancellation, memory and idempotent recovery.
- `npm.cmd --prefix frontend run test` passed 61 tests in six files, including controlled partial failure, interrupted requests and same-key retry. Frontend lint, type checking and production build all passed.
- Five Chrome runs passed 537 assertions in total including registration, pending access denial, administrator approval, login, duplicate rejection, genuine progress, decoded masks, comparison, history, reversed order and logout protections. Two additional browser replays of the new original and external reports verified the authenticated JSON downloads and returned zero axe violations on the comparison at 390, 768 and 1280 CSS pixels. Chrome viewport emulation does not verify a physical phone. The resident portal reported Google sign-in disabled. No live Google login was exercised.
- In a separate browser test with controlled fixtures, all four BVDI outcomes saved and reloaded. Missing guidance still blocked the preliminary order. Segmentation failure was simulated. This verifies software behavior only. No live worker was forcibly interrupted.
- Private screenshots, print PDFs, per-photo CSV, raw model attempts and sampled performance records were kept outside the repository.
