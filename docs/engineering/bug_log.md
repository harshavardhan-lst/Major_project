# Phase 1 bug log

Line numbers refer to the file in each fix commit. All regression tests below use temporary local fixtures in `tests/test_inspection_reliability.py`.

## 1. Ambiguous request identity

- **Reproduced** at `backend/main.py:189`. FastAPI bound a scalar from two different Idempotency-Key headers and the API returned 201. Header order could change which key owned the upload.
- **Fix** Reject repeated headers with 422 before admission or persistence.
- **Regression** `test_conflicting_idempotency_headers_cannot_bind_either_key` failed with 201 before the fix, then passed and verified that both keys remained available.
