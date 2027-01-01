# Phase 1 bug log

Entries 1–4 were already present at integration checkpoint `4b3ff97`. Their regression tests use temporary fixtures in `tests/test_inspection_reliability.py`. Entries 5–8 record failures reproduced during the integrated audit. Line references identify the code at the time of each investigation.

## 1. Ambiguous request identity

- **Reproduced** at `backend/main.py:189`. FastAPI bound a scalar from two different Idempotency-Key headers and the API returned 201. Header order could change which key owned the upload.
- **Fix** Reject repeated headers with 422 before admission or persistence.
- **Regression** `test_conflicting_idempotency_headers_cannot_bind_either_key` failed with 201 before the fix, then passed and verified that both keys remained available.

## 2. Corrupt PNG accepted

- **Reproduced** at `backend/service.py:69`. Pillow decoded pixels even with an invalid PNG image-data checksum. The upload returned 201 and claimed its request key.
- **Fix** Verify PNG chunks after dimension and frame checks, then reopen for full decoding. Invalid data returns the existing generic 422 error.
- **Regression** `test_corrupt_png_data_checksum_rejected_before_key_claim` failed with 201 before the fix and passed afterward, including a corrected upload with the same key.

## 3. Worker admission stuck after cleanup failure

- **Reproduced by fault injection** at `backend/inspection_requests.py:179`. A drain exception after persistence left one admission, a locked slot and an active key. It also masked the saved result.
- **Fix** Release local accounting in a nested finally block and log the error type without its message. Preserve the original result or failure and leave remote readiness and quarantine checks intact.
- **Regression** `test_drain_exception_releases_admission_and_allows_saved_replay` reproduced all three leaked resources, then passed with a 201 and identical 200 replay. No real GPU failure was induced.

## 4. Identical photos accepted for comparison

- **Reproduced with a local hosted-backend stub** at `backend/service.py:379`. Reports without an image digest bypassed the existing comparison check in `backend/main.py:231`. Hosted CUDA and the standard remote path shared this omission.
- **Fix** Fill a missing SHA-256 from the validated upload for new model reports. Preserve existing digests and leave historical reports unchanged.
- **Regression** `test_hosted_reports_for_renamed_identical_uploads_cannot_be_compared` received 200 before the fix, then 422 with duplicate_image for two distinct saved IDs. This checks byte equality only.

## 5. Progress accepted ambiguous keys

- **Reproduced** on 4b3ff97 at `backend/main.py:205`. The progress endpoint used FastAPI's scalar header binding without the upload endpoint's validation. Repeated, malformed and overlength keys returned HTTP 200.
- **Fix** Both routes apply the same header count and format checks before looking up any keys. Upload keys remain optional. Progress still requires one and is scoped to the authenticated owner.
- **Regression** `tests/test_bvdi_api.py::ReviewTests.test_progress_rejects_ambiguous_or_invalid_upload_keys` failed on all three cases before the fix and passed with 422 afterward.

## 6. Refreshing status lost a partially completed pair

- **Reproduced** in `frontend/src/pages/NewInspection.tsx:112-115` before correction. Refresh temporarily removed service info, unmounting LocalPair. After image B failed, refreshing discarded both photos, A's saved ID and B's original retry key.
- **Fix** Preserve the local workspace during a status refresh. Only fresh readiness and health enable submission. A failed refresh leaves retry disabled until recovery. No upload is sent automatically.
- **Regression** Extended `frontend/src/App.test.tsx` test `keeps completed local uploads and retries only the unfinished request with its original key`. The saved count disappeared before correction. After correction both previews and the saved ID survive failed and successful refreshes, and only B retries with its existing key.

## 7. A paging stop appeared to be pending

- **Reproduced** at `frontend/src/hooks/useSubmission.tsx:37-41` before correction. The client treated every 503 as possibly still processing. A terminal `inference_unavailable` left a pending tab marker after the worker had stopped.
- **Fix** Clear the pending marker for this explicit 503 failure. Keep the selected photo's idempotency key for an explicit retry. Cancelled waits, unknown outcomes and timeouts still trigger history recovery.
- **Regression** The partial-pair test in `frontend/src/App.test.tsx` failed on a stale marker and passed after correction. `test_paging_stop_clears_progress_and_retry_saves_once` in `tests/test_bvdi_api.py` injects the guard error in a temporary workspace and verifies the backend cleans up, hides private details and saves one report on retry. No guard changes.

## 8. Unreadable upload success discarded recovery

- **Reproduced** at `frontend/src/hooks/useSubmission.tsx:30-43` before correction. Truncated JSON with HTTP 201 cleared the recovery marker. A missing report surfaced a JavaScript property error. An invalid ID caused navigation to an invalid route.
- **Fix** Check for a report UUID before clearing the marker. Show a safe response error and offer history recovery for undecodable success responses. Do not automatically resubmit the upload.
- **Regression** All three cases in `frontend/src/App.test.tsx` test `recovers through history after an unreadable success body` failed before correction and passed afterward, with one POST per case.

## Integrated audit · 30 December 2026

Reviewed `integration/responsive-evidence-priority` from `4b3ff97` through `3ba5672`. Each new correction followed a failing regression. Commit `f2546f9` adds coverage only.

| Plan item | Disposition | Evidence |
| --- | --- | --- |
| P1-1 SQLite | Implemented, previously under-tested, now verified | Four simultaneous saves committed four distinct records. Connections used WAL and a 5,000 ms busy timeout and closed on success and rollback. |
| P1-2 Duplicate requests | Verified with one correction | Active retries, changed uploads, restart replay and owner separation passed. Entry 5 fixes the progress lookup in `a842bc3`. A fresh key can intentionally create a separate inspection. The duplicate image comparison check uses byte equality. |
| P1-3 Upload validation | Implemented, previously under-tested, now verified | Tested content and suffix checks, PNG integrity, file count, byte and edge limits, the pixel boundary and both Pillow bomb signals. Temporary test limits keep fixtures small. |
| P1-4 Error disclosure | Server sanitization verified, client defect fixed | Hosted failures and an injected local paging failure returned safe errors. Entry 8 fixes the client property error and lost recovery path in `3ba5672`. |
| P1-5 Stuck work | Server cleanup verified, client defects fixed | Queue expiry, disconnect, worker error, drain exception and deadline tests passed. Entries 6 and 7 fix lost pair state and stale pending indicators in `4089967` and `a6e7dfe`. |
| P1-6 Status persistence | Transient lifecycle verified. Durable job transitions are inapplicable to this implementation | Admission, active keys and progress are in memory. SQLite persists request fingerprints, saved reports and engineer reviews. A fingerprint without a report does not mean a worker is active. No durable failed or cancelled job, timestamp or reason is stored. Adding a job ledger would expand scope. |

**Demo recovery.** Refresh service status while staying on the upload page to keep both selections. After a known paging stop, wait for memory to recover and retry the unfinished photo. Cancel wait stops the browser waiting. A running worker can still save its report. Check history after cancellation, timeout or an unreadable response. A full browser reload loses file selections.

**Executed locally.** Python unittest discovery passed 311 tests with zero skips or failures. The private `data/dataset/annotations.csv` was available, including for the dataset-dependent package checks. The environment reported torch `2.15.0+cpu`. Frontend Vitest passed 59 tests in six files. ESLint, TypeScript and the production build passed. One additional Chrome 159 production-preview scenario with intercepted API responses verified a saved A, a paging 503 for B, a service refresh, same-key retry of B, cancellation and history recovery after reload. Only three upload requests occurred.

**Limits.** The paging exception was injected. No live pressure was induced, no photo inference was run and no remote service was called. These checks verify recovery behavior. They do not establish a successful live two-photo run or change the Windows memory limits.
