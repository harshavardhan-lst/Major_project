# Phase 1 bug log

Line numbers refer to the file in each fix commit. All regression tests below use temporary local fixtures in `tests/test_inspection_reliability.py`.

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
