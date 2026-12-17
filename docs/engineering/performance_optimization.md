# Phase 11B/11C performance and reliability

10 December 2026. The cold indexed upload previously waited for Hugging Face and Sentence Transformers imports, the MiniLM constructor, and the first embedding. FastAPI now runs these stages in a background warm-up and enables analysis after the first query vector has passed dimension and validity checks. The expensive work still occurs once for each API process. [Audit baseline](performance_baseline.md)

This report records the Phase 11B/11C baseline. Later session, ownership, and performance checks are in [Phase 11D/11E security hardening](security_hardening.md).

## Measured results

Both runs used real loopback HTTP, Python 3.11.9 on Windows, an isolated temporary SQLite database, the same three sample uploads, and synthetic vision with the existing cached CPU MiniLM model. The profiler sets offline Hugging Face and uses two OpenMP threads by default. The indexed cases used the same installed knowledge index. The no-index control leaves retrieval unavailable and discloses that in every report.

| Measurement | Audit baseline | Phase 11B/11C final run |
| --- | ---: | ---: |
| Indexed process start to HTTP listening | 6.776 s | 0.617 s |
| Indexed warm-up measured independently | Inside the first upload | 6.106 s |
| Indexed process start to observed readiness | No equivalent ready signal | 6.766 s |
| First indexed HTTP upload | 30.668 s, included MiniLM initialization | 77.9 ms, after readiness |
| Next two indexed HTTP uploads | 63.2 and 73.3 ms | 35.8 and 36.7 ms |
| Retrieval in the first indexed upload | 30.491 s, included MiniLM initialization | 9.62 ms, after readiness |
| Retrieval in the next two indexed uploads | 26.80 and 25.44 ms | 7.92 and 7.42 ms |
| First HTTP upload with no index | 97.0 ms | 54.8 ms, degraded |
| Warm Chrome click to visible report | 294 ms | 130.9 ms |
| Chrome inspection POST and detail GET | 80.5 and 14.1 ms | 39.4 and 6.7 ms |
| Indexed startup Python working set | 81 MiB | 84.2 MiB |
| Indexed peak sampled Python working set | 554 MiB | 555.9 MiB |
| No-index peak sampled Python working set | 89 MiB | 90.1 MiB |
| Minimum available physical RAM during indexed run | 2.72 GiB during cold request | 4.53 GiB across sampled stages |
| Successful index and MiniLM loads in indexed process | 1 each | 1 each |

The final warm-up spent 5.848 s importing Hugging Face and Sentence Transformers, 245 ms constructing MiniLM, and 11.8 ms in the first encoder call. It used 6.27 process CPU-seconds over approximately 6.15 seconds after listening. The next three uploads used approximately 0.141, 0.063, and 0.063 process CPU-seconds. The baseline cold upload used 19.52 CPU-seconds and included request and initialization work. These boundary differences, different available RAM, and Windows file cache and scheduling limit direct attribution of startup and CPU differences. An earlier implementation run took 18.63 s to warm MiniLM, so plan for cold-start variability.

All local latency targets were met on the final run. The first accepted and subsequent indexed requests took under 3 seconds, and warm retrieval took under 1 second. The three indexed reports returned `no_matches`, which means the retrieval service ran and found no excerpts above the configured thresholds. The three missing-index reports returned `unavailable`. The missing-index run made one failed index-open attempt and zero MiniLM loads. Chrome exercised the production build, submitted one POST, displayed the report after one detail GET, saved a review, downloaded both formats, opened history, and displayed the expected dashboard aggregate. It reported zero page errors.

A second browser smoke test exercised the degraded configuration on the rebuilt frontend. It displayed the report in 97.7 ms, completed review and downloads, and recorded zero page errors. Its capture is `outputs/engineering-audit/phase11bc-degraded-browser.json`.

## Application lifecycle and readiness

- FastAPI lifespan owns the stores, models, and worker coordinator. Startup opens SQLite and validates FAISS off the async event loop. After listening, a background thread prepares MiniLM, verifies a fixed warm-up vector against the loaded index, and, for configured hosted CUDA, warms the pinned Qwen adapter from its cache. Synthetic mode has no vision model to load. Shutdown drains running workers and waits for initialization before releasing model and index references. SQLite connections are scoped to individual operations. [FastAPI lifespan documentation](https://fastapi.tiangolo.com/advanced/events/)
- `/api/health` reports process liveness. `/api/ready` reports database, vision and retrieval state and returns HTTP 503 when new inspections cannot start. The readiness probe checks SQLite readability. Failed storage startup requires operator recovery and restart. Configured hosted inference waits for model loading. An inference execution error marks that service degraded and allows an explicit retry.
- `/api/system/info` and `/api/knowledge/status` distinguish a validated FAISS artifact from a usable MiniLM encoder. While the knowledge service is initializing, new analysis is disabled. A missing index skips MiniLM. If the index or encoder fails, the service can accept inspections without references. Such reports contain a retrieval limitation and no cited references. The existing **2 GiB available system RAM** guard remains in force. Restart after fixing a failed startup, restoring the cache or publishing a replacement index. Startup failures have no automatic load retry.
- React shows backend connection, warm-up and degraded status. Once the server reports warming, the UI checks again every two seconds for up to 90 seconds, with the current HTTP check subject to its own timeout. Navigation within the shell shares the status. Unmount cancels polling and requests. The connection control can restart status checking. No progress percentage is estimated.

## Admission, deadlines and retry

| Setting or API behavior | Default or contract |
| --- | --- |
| `BRIDGE_INSPECTION_WORKERS` | 1, with up to 4 for synthetic mode. Hosted CUDA remains limited to one active worker. |
| `BRIDGE_INSPECTION_QUEUE` | 2 additional admitted requests. Uploads occupy admission capacity while being read. |
| `BRIDGE_QUEUE_TIMEOUT_SECONDS` | 10 seconds to obtain a worker after multipart reading. |
| `BRIDGE_INSPECTION_TIMEOUT_SECONDS` | 120 seconds for the HTTP response, including upload parsing, queueing, and result wait. |
| Capacity full or queue expired | 503 with a specific error code and `Retry-After`. |
| Response deadline expired | 504. A started worker may still commit the result. |
| Same key and same in-flight upload | 409 `inspection_in_progress` when admitted. Full capacity can return 503 first. |
| Same key and same completed upload | 200, original report, current review, and `Idempotency-Replayed: true`. |
| Key reused for different bytes or filename | 409 `idempotency_conflict` once the key is active or bound. |

Authorization runs before multipart parsing with the existing bearer policy. The API caps both the multipart envelope and individual image size. The coordinator owns admission and queued waits on the event loop. Worker threads perform blocking image, vision, retrieval and SQLite operations. The upload validation lock protects Python 3.11's process-wide warning filter during image decode. A separate MiniLM lock protects encoding, and the FAISS CPU index is read-only after startup. Each save uses its own SQLite connection and transaction. [FAISS CPU threading guidance](https://github.com/facebookresearch/faiss/wiki/Threads-and-asynchronous-calls)

The browser creates one key per selected file and reuses it on an explicit retry. It cancels the fetch on **Cancel wait** or leaving the form. A disconnected upload or queued request can stop before dispatch. Already-running Python inference or database work may continue. Its worker slot remains occupied until the work ends, even after browser cancellation or an HTTP timeout. Keep the same file selection to recover its result. After navigation or reload, check history for a completed record. The browser does not automatically retry inference.

The SQLite request table binds a successfully validated upload to a fingerprint of its bytes and filename. A failed model attempt leaves that binding available for retry with the same payload. A successful inspection links the request and report in the same transaction. This design supports one private API process and a single shared local scope. A future authenticated implementation must include principal ownership in request keys, records, quotas and access checks. Multi-process execution can duplicate compute despite the database preventing a second committed record for the same key.

## Observability and history

`BRIDGE_LOG_LEVEL` controls structured events through Uvicorn logging. The API assigns `X-Request-ID` and uses the same ID for the HTTP event and the worker event. The events distinguish upload validation, queue wait, image preprocessing, vision generation, semantic validation, severity, retrieval, query embedding, FAISS search, evidence reasoning, report assembly and rendering, persistence and total duration. Cold service initialization has its own duration and state. Stage spans can overlap. The application events omit upload names and bytes, bearer tokens, request keys, raw model text, and review notes. Uvicorn's separate access logger may still include paths.

SQLite schema version 1 adds `inspection_requests` and indexes for record provenance, inference mode, severity, and review status. It preserves report and review rows. History sends 20 records at a time and applies search and filters on the server. The count and page use one read snapshot. Dashboard counts, review totals, and distributions aggregate the full selected scope in SQLite and return at most five recent summaries. Each damage category counts at most once per inspection.

## Verification and remaining work

- **101 Python tests and 21 frontend tests passed.** This includes 11 new backend tests and four new frontend tests. TypeScript, ESLint, the Vite production build, and `pip check` passed. Coverage includes one-time warm-up, degraded retrieval, liveness during blocked work, queue saturation and timeout, ASGI disconnect before and after dispatch, HTTP deadline with safe completion, retry after restart or model failure, and independent concurrent saves.
- An additive migration regression used a schema-v0 database with 1,020 fixture records and confirmed report and review preservation, filtered pages, correct full-set statistics and SQLite integrity. The existing local database was checked read-only and still reports schema version 0 and its two original rows. The first ordinary launch against that path will apply the migration. The annotation manifest and earlier experiment records remained intact.
- The existing Vercel frontend preview still requires a connected private FastAPI backend. GPU readiness, inference timing, cancellation of running GPU work, large-corpus relevance and long-duration memory were outside this synthetic verification. Substring search and dashboard aggregation can scan matching metadata. Offset pages can shift after concurrent inserts. The report route still reads the saved detail after creation.
- The project is ready to implement identity and ownership. Shared use still requires object-level authorization, a policy for legacy records, identity-scoped idempotency and quotas, review attribution, retention, dependency triage, and a verified private GPU and durable storage path. [Updated engineering backlog](improvement_backlog.md)

## Changed files

| Area | Created | Modified |
| --- | --- | --- |
| API | `backend/inspection_requests.py`, `backend/telemetry.py` | `backend/config.py`, `backend/database.py`, `backend/main.py`, `backend/schemas.py`, `backend/service.py` |
| Pipeline | `src/bridge_inspection/timing.py` | `src/bridge_inspection/pipeline.py`, `src/bridge_inspection/retrieval/vector.py`, `src/bridge_inspection/vision/inspection.py`, `src/bridge_inspection/vision/qwen.py` |
| Frontend | — | `frontend/src/App.test.tsx`, `hooks/useResource.ts`, `hooks/useSystem.ts`, `layouts/AppShell.tsx`, `pages/Dashboard.tsx`, `pages/History.tsx`, `pages/Knowledge.tsx`, `pages/NewInspection.tsx`, `services/api.ts`, `services/api.test.ts`, `types/api.ts`, `utils/display.ts` under `frontend/src/` |
| Tests and profilers | `tests/test_inspection_reliability.py` | `tests/test_inspection_api.py`, `docs/engineering/tools/profile_inspections.py`, `docs/engineering/tools/profile_browser.cjs` |
| Documentation | `docs/engineering/performance_optimization.md` | `README.md`, `docs/engineering/improvement_backlog.md` |

## Reproduce locally

Run `npm.cmd run build` inside `frontend` before the browser check. Then run from the project root, replacing the output names on subsequent runs.

```powershell
.\.venv\Scripts\python.exe -u .\docs\engineering\tools\profile_inspections.py --browser --output outputs/engineering-audit/phase11bc-index-new.json
.\.venv\Scripts\python.exe -u .\docs\engineering\tools\profile_inspections.py --no-index --output outputs/engineering-audit/phase11bc-no-index-new.json
```

The browser profiler uses the existing Playwright installation under `outputs/phase10-browser/` and local Chrome. The final raw measurements are in the ignored files `outputs/engineering-audit/phase11bc-verified-index.json` and `outputs/engineering-audit/phase11bc-verified-no-index.json`.
