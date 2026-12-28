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
