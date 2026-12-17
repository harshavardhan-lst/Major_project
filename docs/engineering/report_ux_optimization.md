# Phase 11F · Inspection report and workflow

## Information hierarchy

The previous report displayed the image metadata, observations, severity rationale, reference cards and reasoning as full panels on the same page. Phase 11F presents the inspection ID and date, review status, image preview, structural component, damage labels, visual severity, findings and follow-up first. The finding excerpt comes from saved visible evidence or the existing severity justification when evidence is absent. Full wording remains in the technical details. No extra generation is used.

Seven native disclosures are closed on entry. They cover detailed observations, damage location and visible evidence, severity and applied rubric, engineering references, evidence-grounded reasoning, uncertainty and limitations, and the model provenance and technical trace. Synthetic results, unavailable-reference warnings, uncertainty and the human review requirement remain visible. Severity uses text, icons and color. It describes the image area and leaves engineering decisions to the inspector.

`InspectionDetails` groups evidence and joins each available relevance explanation to its citation. Reference blocks display titles, sections, full excerpts, attribution and safe HTTP/S source links. Saved similarity is marked as text relevance. Model response traces display as plain text. Case and guideline evidence does not change observed damage or visual severity.

## Upload, review and export

- The upload form distinguishes checking the system, file validation, the outstanding browser request, a received report and a failed request. It shows no percentage or internal inference stage. Cancellation stops the browser wait. Timeouts and interrupted responses can be retried with the same selected file and idempotency key.
- The most recently submitted image can appear with its authorized report during the current signed-in browser workspace. An object URL is revoked when the preview unmounts. Refresh or sign-out clears the local preview. In synthetic mode the caption explicitly separates the uploaded image from the fixture observations. The backend does not save the image bytes.
- The summary badge updates when the review saves. Notes and status remain separate from the generated snapshot. Internal link and sign-out confirmation and browser unload protection reduce accidental draft loss. Browser history navigation and session expiration can still discard an unsaved draft. Review history loads on demand and pages through the saved edit log with the inspection ownership check.
- JSON continues to return the stored report and current review. Markdown downloads for the current schema render a summary-first presentation from saved JSON with current review, full observations, sources, severity, limitations and raw response trace. Older schemas retain the stored Markdown fallback. Neither export rewrites the original JSON or Markdown snapshot. Print uses browser print styles, opens the seven technical disclosures for printing, and restores their prior state afterward. It prints the current saved review.

## Accessibility and application boundaries

The same typography and controls are used for severity, review state, headings, empty states, errors and disclosures. Native summary controls accept keyboard interaction, show focus and expose expanded state. Inspection tables retain column headers, a caption and a focusable scrolling region. Report sections stack on narrow viewports, and long citations, raw responses and notes wrap.

Engineer and administrator roles, session and CSRF controls, and server-owned pagination remain in use. The new review history endpoint checks ownership before returning edits. Reports, their downloads, and review operations remain protected. The preview is held inside the signed-in workspace and displays only after the existing protected report request succeeds.

## Verification

**112 Python tests and 29 frontend tests passed.** TypeScript, ESLint, the production build and `pip check` passed. Tests cover a concise multi-label summary, uncertainty, missing preview and references, degraded retrieval, long cited excerpts, review history, unsaved changes, safe raw trace rendering, print expansion, immutable snapshots and cross-account history protection.

Chrome completed authenticated upload, report display, keyboard expansion, review save and history, both downloads, inspection history and sign-out with zero page errors. It also checked access with a second engineer and an administrator. Desktop and mobile viewports were 1440 × 900 and 390 × 844. The mobile report fit its viewport width. A three-page browser print PDF contained the technical sections and saved review, with collapsed sections expanded automatically. Severity badge foreground and background contrast ratios ranged from 5.86:1 to 6.07:1. Accessibility checks covered keyboard behavior and accessible names in the tested workflow.

The working database remained at schema version 0 with its two original records. The Chrome and API runs used disposable databases, synthetic vision, and cached retrieval resources when indexed.

## Performance

The indexed comparison uses the Phase 11D/11E baseline and the final Phase 11F loopback run. Both use the same sample sequence, SQLite test storage and cached MiniLM/FAISS.

| Measurement | Phase 11D/11E | Phase 11F final |
| --- | ---: | ---: |
| First indexed request after readiness | 136 ms | 102 ms |
| Subsequent indexed requests | 74–80 ms | 72.7–73.5 ms |
| Warm retrieval | 22.6–25.3 ms | 24.0–25.8 ms |
| Chrome click to visible report | 255 ms | 215 ms |
| Chrome report detail request | — | 18.6 ms |
| Detail response completion to visible summary | — | 42.3 ms |
| Main JavaScript | 331.74 kB / 103.32 kB gzip | 339.16 kB / 105.45 kB gzip |
| CSS | 24.94 kB / 6.84 kB gzip | 27.51 kB / 7.37 kB gzip |
| Markdown download, indexed synthetic fixture | 2,075 bytes | 2,662 bytes |

The final indexed run reached readiness in 21.55 s, including 19.54 s of background warm-up. FAISS and MiniLM each loaded once. Python peaked near 563 MiB, and minimum observed physical RAM available was 2.53 GiB. A separate completed indexed run measured 288 ms click to visible report. An earlier run took 116.65 s to reach readiness under different laptop conditions, while its subsequent uploads took 67–72 ms. The request path kept cold MiniLM work outside inference. Browser and startup measurements illustrate variation across local runs. The detail-to-summary interval includes client scheduling and rendering. The full Markdown export grew because it includes additional trace and preserves detail behind the shorter summary layout. The dashboard chart chunk stayed at 416.86 kB / 118.71 kB gzip.

The final timings are in `outputs/engineering-audit/phase11f-final-indexed.json`. The separate degraded capture measured 180 ms click to visible report and 46 ms from detail response to visible summary. See `outputs/engineering-audit/phase11f-verified-degraded.json`.

## Chrome captures

All files are under `outputs/frontend-screenshots/phase11f/`. The screenshots demonstrate the degraded retrieval configuration and explicitly labeled synthetic findings.

| Capture | File |
| --- | --- |
| Sign in | `01-sign-in.png` |
| Dashboard | `02-dashboard.png` |
| New inspection | `03-new-inspection.png` |
| Concise report | `04-concise-report.png` |
| Expanded technical evidence | `05-expanded-technical-evidence.png` |
| Engineer review and history | `06-engineer-review.png` |
| Mobile report | `07-mobile-report.png` |
| Print stylesheet and paginated output | `08-print-preview.png`, `08-print-report.pdf` |

## Remaining limits

Image preview is temporary and tied to the current browser workspace. New review history reflects saved edits recorded by the application. The recorded synthetic reports had no matched engineering sources. Long reference content was exercised in a frontend fixture. Real GPU latency, real model output quality, and an assistive-technology audit remain outside the verified scope. The report and ownership workflow is ready to use during Phase 11G private GPU integration, with the existing ingress and service authentication requirements.

## Changed files

| Area | Created | Modified |
| --- | --- | --- |
| API and reporting | `src/bridge_inspection/reporting/presentation.py` | `backend/database.py`, `backend/main.py`, `backend/schemas.py` |
| Frontend | `frontend/src/components/InspectionDetails.tsx`, `frontend/src/hooks/useInspectionPreview.ts` | `frontend/src/App.tsx`, `layouts/AppShell.tsx`, `pages/InspectionResult.tsx`, `pages/NewInspection.tsx`, `components/ui.tsx`, `components/ReviewForm.tsx`, `components/InspectionTable.tsx`, `services/api.ts`, `types/api.ts`, `styles.css` under `frontend/src/` |
| Verification | Local captures under `outputs/frontend-screenshots/phase11f/` and `outputs/engineering-audit/` | `frontend/src/App.test.tsx`, `tests/test_inspection_api.py`, `tests/test_auth_security.py`, `docs/engineering/tools/profile_browser.cjs`, `docs/engineering/tools/profile_inspections.py` |
| Documentation | This report | `README.md`, `docs/engineering/improvement_backlog.md` |
