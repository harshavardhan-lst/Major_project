# BridgeInspect implementation review

This Windows build assists an approved engineer with two independent photo reviews. It does not determine structural safety, maintenance urgency or a site inspection schedule. The inspection order is a provisional comparison of the photographed surfaces. An engineer must approve any action.

## Data flow

```mermaid
flowchart TD
    U[React · authenticated image A and image B] --> API[FastAPI · session ownership · CSRF]
    API --> Q[One guarded CPU worker per upload]
    Q --> D[Qwen epoch 2 LoRA · four class checks]
    Q --> V[Base Qwen · full view and conditional checks]
    D --> S[Screened observations and unresolved candidates]
    V --> S
    S --> R[Component and damage scoped retrieval]
    D --> M[SegFormer ONNX · diagnostic overlays]
    R --> DB[(SQLite · private reports and review history)]
    M --> DB
    S --> DB
    DB --> C[Consolidated evidence cards]
    C --> E[Engineer draft and explicit verification]
    E --> B[BVDI CI v1 · unchanged grade gates]
    B --> P[Preliminary interval comparison]
    C --> P
    R --> P
    P --> UI[Three sentences · sources · limitations · engineer approval]
```

## What the comparison means

* `backend/local_cpu.py` uses the same three cold off/on/off probes on the current photograph. The active probe asks exactly the trained spalling question. It also serves as that detector answer. Three other detector questions reuse the active image prefix. No answer is released until switch verification passes. The base survey can reuse the final off prefix. Only identical image data within one slot and adapter state are reusable. Changes of crop or adapter start cold. No cross-photo answers, background workers or retained servers. The original RAM, commit, paging, timeout and hash checks remain in force.
* `retrieval/scope.py` limits the curated FHWA protocols to compatible component descriptions. The local route uses the existing integrity-checked catalog and exact tags. A component name is a suggestion. Confirm the actual material and element before using a protocol. A match cannot establish presence, extent or priority. The source excerpt, section, link and associated check are available per screened finding. Incompatible or unknown scopes abstain. Other retrieved material is not automatically authorized for ranking.
* `priority.py` consumes the normalized per-class evidence, view, location, material cues, unresolved predictions and mask status. Candidate pixels, overlapping areas, counts, similarity scores and free-text descriptions never enter the grade matrix. Multiple findings on one image do not establish interaction. Unusable attributes remain unknown.
* `backend/bvdi_routes.py` obtains both authenticated reports and diagnostics by owner, retrieves current guidance and adds a separate `preliminary` object to the BVDI preview and saved review. BVDI grades and its original mathematical result remain separate. Earlier saved reviews retain their original format. Recalculate after any edits. The unsaved draft does not alter the source reports.
* `EvidenceOrder.tsx` presents one comparison and two evidence cards. On first load without a saved review, the unconfirmed draft automatically copies screened presence and available structured fields only into untouched unresolved rows. Visibility, conflicts, omitted candidates and each confirmation remain the engineer's responsibility. Empty fields never become positive evidence.

## Relative comparison rule

This is a project inference from the existing provisional matrix, without an agency ranking rule. For each present finding use the BVDI low and high bounds over **all** completions of missing spread or material effect. Combine findings by the maximum of their lower bounds and the maximum of their upper bounds. Other missing evidence cannot be completed mathematically.

1. Require distinct owned photographs, comparable views explicitly acknowledged, adequate visibility, located findings, resolved identities, compatible guidance covering each present class and no conflict. The automated path uses screened structured evidence on clear views only. Edits require confirmation before they can contribute. The engineer path uses confirmed observations, including any unknowns. A new reviewer-only class without applicable evidence links blocks this comparison.
2. Suggest A first only if its minimum exceeds B's maximum. Reverse the inequality for B. This result is invariant to every remaining spread or material choice. For example, widespread deterioration with unknown effect spans Moderate to High. A separate localized superficial finding spans Low to Low. This mathematical example illustrates the rule and is not a photo result.
3. Comparable priority requires two complete, equal reviewed grades. Touching or overlapping ranges alone cannot produce a tie. Withhold otherwise and identify the limiting check. When ranges overlap, highlight a missing field on a finding that can still raise its photo's upper bound.
4. The absolute BVDI grade still requires all original confirmations and attributes. No range, candidate area or preliminary order supplies a missing grade.

## Engineering source boundaries

The FHWA LTBP field documentation protocols support the checks below. They do not define the BVDI matrix, relative ordering, or automatic image reliability.

* [Concrete cracking, VIC-005 §§ 3.1–3.5.6](https://www.fhwa.dot.gov/publications/research/infrastructure/structures/ltbp/16007/049.cfm) covers location and field documentation of cracks.
* [Concrete members, VIC-004 §§ 3.4–3.6](https://www.fhwa.dot.gov/publications/research/infrastructure/structures/ltbp/16007/048.cfm) distinguishes mapping concrete loss from documenting exposed bars. Section 3.5.5 concerns field assessment of metal loss where applicable. A rust indication cannot establish loss of steel.
* [Concrete deck, VIC-003 § 1.1](https://www.fhwa.dot.gov/publications/research/infrastructure/structures/ltbp/16007/047.cfm) is deck-specific.
* [Steel superstructure, VIS-002 §§ 3.1–3.5](https://www.fhwa.dot.gov/publications/research/infrastructure/structures/ltbp/16007/042.cfm) is not a corrosion grading rule for reinforcing bars in a concrete pillar. The local catalog lacks a dedicated reinforcing-bar corrosion protocol.

## Run and demonstrate

From the repository root on the prepared Windows workstation, use the [deployment instructions](portal-deployment.md). The local checkpoint also needs the verified refined ONNX ZIP in Downloads. Authenticate as an approved engineer, choose **New inspection**, select two different images, and select **Analyze both images**. Keep the tab open through both worker runs. View the preliminary order, inspect masks with **Original** and **Overlay**, and expand **Evidence and field checks**. A request for clearer photographs is a valid outcome. If a better view is unavailable, leave the gaps open.

Use **Use screened findings as a draft** to avoid repeated entry. Verify each suggested row independently and correct or reject it. Confirm visibility and comparability only if warranted. Save a reviewed assessment to preserve a separate revision. Reopen it by comparing the saved reports in the same order. Reversing the order opens a separate review.

Private browser evidence stays under `outputs/implementation-review-1/genuine/`. Run `.\.venv\Scripts\python.exe -B tools\bvdi_browser.py` only with available memory. This launches the built site on a temporary loopback port, uses a temporary database, and performs two genuine uploads. For other local pairs append `--images DIRECTORY --pair FIRST.jpg SECOND.jpg`. The separate fixture runner tests software behavior only.

## Implementation review measurements · 29 December 2026

Windows x64, i7-12650H, 16 GB. Each fresh run processed two distinct images in sequence. Times include preflight, startup and upload. The Qwen column sums server call durations only, including probes. Memory is sampled server plus llama working set, excluding the browser. It can double count shared pages. Comparisons in reverse reused saved reports.

| Browser pair | Both reports | Comparison visible | Qwen calls | Peak RSS | Min free / commit headroom |
| --- | ---: | ---: | ---: | ---: | ---: |
| Recorded original baseline | 96.718 s | 97.092 s | 71.501 s | 2.235 GiB | 2.180 / 3.676 GiB |
| Original regression pair | 81.679 s | 82.022 s | 51.015 s | 2.233 GiB | 4.452 / 8.396 GiB |
| Similar SDNET2018 deck crops | 56.279 s | 56.611 s | 31.578 s | 2.169 GiB | 4.528 / 8.376 GiB |
| Ambiguous SDNET2018 deck crops | 49.111 s | 49.449 s | 24.639 s | 2.164 GiB | 4.541 / 8.447 GiB |

Original photo hashes and four screened classes matched the recorded baseline. The pair used 15 Qwen calls instead of 17. The change in elapsed time is a single observation under different machine load. The 60-second target remains unmet for these photos. Three later fresh starts were stopped by sustained hard-page I/O before a report was saved (28.10 and 16.55 seconds with mmap, 15.53 seconds with none). A quiet start cannot guarantee continued availability. Keep protections on and use existing saved reports to demonstrate comparison if the guard intervenes.

The original pair produced a crack indication on A and corrosion, concrete loss and exposed reinforcement on B. Neither view established adequate visibility or validated spread. The two similar crops had positive crack predictions, only one passed evidence screening. The model called a deck crop a wall, an example of uncertain component identification. The ambiguous pair had no screened target findings. Negative detector answers cannot establish low severity. All six grades remained Uncertain and all three orders were withheld. No independent severity or ordering judgments were available. The four additional local images had no name or digest matches in 713 inspected JSON, JSONL and CSV files below 50 MB or the current inspection database. They are software checks, not a certified independent split.

The initial browser harness blocked an unsaved draft after both original reports were created. Its new allowlist verifies the exact screened draft and continues to prohibit confirmation or saving. The two deck pairs passed fresh browser testing. The final UI and wording were verified using `--replay PATH_TO_GENUINE_JSON` for all three pairs, with a temporary SQLite database, matching image and adapter digests and fresh segmentations checked against the original pixel counts. No new Qwen speed claims come from replay. Checks included owner access, relogin, history, previews, mask toggles, mobile layout, three sentences and reversed evidence cards. The original draft reduced four individual presence selections to one button press if accepted. All four rows still need verification. No engineer time savings were measured.

299 Python and 50 frontend tests passed, including 144 ordered single-finding input combinations in one test. TypeScript, build and lint passed. A separate synthetic browser test exercised all four BVDI outcomes with save and reload, and verified the independent comparison withheld when protocols were unavailable. None of these checks validates engineering accuracy.

Local-only review materials are in `outputs/priority-review/BridgeInspect-review.zip`. Keep this archive out of version control. It contains private reports and screenshots.
