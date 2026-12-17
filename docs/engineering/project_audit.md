# BridgeInspect AI technical audit

10 December 2026 · Local diagnostic review

**The first synthetic inspection is slow because the request initializes MiniLM on demand.** It took **30.67 s** on the audited run. Retrieval accounted for **30.49 s**, mostly importing Hugging Face and Sentence Transformers. The next two requests took **63–73 ms**. A fresh process without an available index took **97 ms** for its first inspection. [Performance baseline](performance_baseline.md)

## Current state

| Area | Evidence and status |
| --- | --- |
| Workspace | Reviewed repository instructions, README, dependency pins and lockfiles, React and FastAPI source, pipeline and retrieval modules, schema, tests, environment configuration keys, and experiment artifacts. This workspace has no Git metadata. Existing tracked versus untracked changes cannot be distinguished through Git. |
| Application | React production build, FastAPI upload/details/history/review/downloads, and persistent SQLite are present. Local synthetic mode works over real HTTP. The browser and API retain clear synthetic provenance, in which the result describes a generated fixture. |
| Deployment | The checked-in Vercel configuration builds the static Vite frontend. The production client distinguishes an unconnected Vercel API from actual FastAPI errors. No hosted bridge-analysis endpoint or authenticated remote GPU adapter was found in the workspace. External app endpoints were outside the audit scope. |
| AI and knowledge | Seven verified sections are available through the pinned MiniLM model and local FAISS generation. Qwen remains the provisional primary model. Phase 5.7 contains a completed standalone CUDA experiment. Phase 5.8 notebooks and evaluator exist and no Phase 5.8 result files were found. That evaluation remained deferred. |
| Production-readiness phase | Responsive reports and review flow exist. No Phase 11 user authentication, per-inspection authorization, production database migration, or verified end-to-end GPU integration was found. |

## Backend architecture

- The app factory and FastAPI lifespan own a service per process. Router/schema, service, repository, and model/retrieval ports have clear responsibilities. Pydantic contracts and vision/retrieval protocols are useful seams for tests. A modular monolith is appropriate at this size.
- `InspectionService` constructs its database, index, backend, and retriever directly. This keeps setup small and limits how easily tests can substitute alternative lifecycle policies and errors. Runtime delivery also imports an adapter from the experiment package. A stable runtime adapter with injected collaborators would help independent testing and deployment packaging. The reviewed import directions show this layer reversal and no confirmed circular import. ARC-01.
- Synchronous inference runs in FastAPI's thread pool, off the event loop. The service lock covers fixture creation, preprocessing, model work, retrieval, and report assembly. Validation happens before the lock. Contention can queue work behind a long request and still consume worker threads and upload resources. Queue latency, cancellation under load, and health responsiveness under contention were not measured. See PERF-02 and SEC-02.
- The service warms the FAISS artifact at startup and lazily initializes MiniLM at first retrieval. It reports the index as ready before the encoder is warm. Instrumentation saw one load of each on the indexed run and no warm reloads. A failed encoder initialization leaves the model unset, so later requests can retry. Failure reasons collapse to a generic retrieval status without structured telemetry. PERF-01 and PERF-03 cover this.
- Local temp directories, PIL context managers and SQLite connections are cleaned up by scope. The Qwen wrapper has an explicit close path. Short runs reveal no confirmed sustained leak. Multi-worker residency and real GPU cleanup remain unmeasured.
- Client errors have a consistent JSON envelope and typed HTTP status. Add structured events for stage duration, model readiness, queue events and safe error classes, joined by a correlation ID. Current exception handling and generic errors keep exception details out of normal responses and provide limited observability.

## Frontend and report readability

- Upload validation, provenance, accessible control labels, error states, and responsive navigation are present. The mounted upload component correctly guards against rapid duplicate clicks. The production Chrome trace showed one POST for one click and a detail GET after navigation. A warm request took 294 ms click-to-report. There was no evidence of a duplicate analysis request or frontend rendering causing the 30-second delay.
- The browser waits for a synchronous response with a 180-second POST deadline and no actual intermediate processing events. The view has no cancel signal, and a request that finishes after navigation can still try to navigate to its result. An HTTP timeout cannot reliably prevent the server from finishing and writing the report. These are concrete lifecycle concerns under WEB-01.
- The creation response already contains the report. Navigation fetches it again for the detail page. Dashboard and history fetch every page and filter in the browser. Development StrictMode can cause an initial effect setup/cleanup cycle and repeated GETs. The measured production flow made the expected requests. Add server pagination/filtering only when record volume or workflow warrants it. WEB-02 covers both.
- The production bundle measured **314.93 kB / 98.97 kB gzip** for the main JS, **416.86 kB / 118.71 kB gzip** for the lazy chart JS, and **24.04 kB / 6.61 kB gzip** for CSS. Those are build sizes, separate from network latency and compressed asset measurement in a deployment.
- The 280-word synthetic Markdown report was only 2,075 bytes and rendered in under 1 ms alongside JSON. The report experience is visually long because complete sections and repeated evidence are presented together. A summary with expandable detail can improve scanning while retaining uncertainty, citations, rules and the audit trail. REP-01.

## Database

Read-only immutable inspection of the default local database showed two rows, SQLite **3.45.1**, and `PRAGMA integrity_check = ok`. The audit profiled writes only in temporary stores. The immutable read covers the main database file, independent of any live WAL. The runtime requests WAL during service initialization.

- `inspections.inspection_id` is the primary key. The ordering index is `inspection_timestamp` on timestamp and ID. SQLite's read-only query plan used it for ordered history. The schema stores timestamp, mode, original JSON and Markdown reports, and current review status, notes, and update time. Review status has an enum CHECK.
- Connections are opened per operation, use a five-second busy timeout, and close in a context manager. SQL is parameterized. Review writes target review columns and preserve the report snapshots. Markdown rendering currently takes place within the connection scope, even though it can be prepared before opening the transaction.
- There are no foreign keys or schema version migrations in use (`user_version = 0`). Future identities and ownership need an explicit versioned migration with tested treatment of legacy unowned reports. A review update reflects the latest values and lacks an actor record or append-only review history.
- UPDATE contention and latest-write conflict handling were not tested concurrently. History list count and page are separate statements. The current two-row inventory is healthy and cannot validate large-history behavior or migration readiness. DB-01 and DB-02.

## AI and RAG

- Production asks for five structured fields and image-grounded evidence. The parser checks shape, compatible labels, and textual consistency, with one corrective generation attempt for fallback. Backend failures and unresolved outputs preserve uncertainty. The report traces model revision, prompt variants, and raw attempts. This lexical checking cannot verify truth in the image, and may accept plausible but unsupported claims.
- Qwen's pinned hosted adapter retains FP16, safe weight loading, cache-only application behavior, and GPU memory guards. Phase 5.7 is valid historical evidence for a single Colab image. Its structured result was rejected after the response mentioned an unlisted damage type. The application-specific retry path and production Qwen gateway were not run on a GPU in this audit.
- The retriever builds text from validation status, component, damage labels, location, visible evidence and rubric cues, with no query for invalid output. It searches the seven-section index and filters by relevance and optional damage tags. Evidence links are sourced and immutable report sections distinguish location and visual claims from retrieved context. Visual severity remains rule-based and separate from retrieved evidence.
- All three indexed synthetic reports returned `no_matches`. The reference corpus remains small, and similarity does not measure engineering confidence. Persist the index generation and settings in future report provenance to audit the influence of catalog changes. The simple exact search performed well at seven sections. Larger corpora and broader categories need relevance and scaling validation.
- No image damage labels, severity calibration, or structural capacity claims were inferred from these performance tests. The rubric remains provisional and human review is required. AI-01, AI-02 and DEP-01 are open.

## Verification

| Check | Result |
| --- | --- |
| Python unittest discovery | 90 passed, 0 failed, 0 reported skipped |
| Vitest | 17 passed across 2 files, 0 failed or skipped |
| TypeScript, ESLint and Vite build | Passed |
| pip check | No broken requirements |
| npm audit | 0 reported advisories in the scanned tree |
| OSV PyPI installed-distribution scan | 62 checked. Advisory matches on filelock and setuptools. Reachability remains unverified. |
| Local HTTP profile | 6 successful synthetic POSTs across two isolated temporary databases |
| Local Chrome profile | 1 successful synthetic POST, report route rendered, zero page errors |
| Independent model evaluation and live GPU API | Outside audit scope and not executed |

Current tests cover parser fallbacks, image handling and request limits, basic bearer behavior, report immutability, synthetic provenance, retrieval mocks, empty index handling, history, review and downloads. Gaps include repeatable performance budgets, independent identities and ownership, timeouts and idempotency, queue contention, long-duration memory, migration and fault recovery, and a private hosted GPU end-to-end test.

## Files and next work

- The audit added four documents in this directory and two isolated scripts in `tools/`. It used process-local instrumentation and generated measurements under the already ignored `outputs/engineering-audit/` directory. The frontend build regenerated ignored `frontend/dist/` assets. No production source, dependency pins, database schema or existing inspection records were changed.
- Unchanged artifact checksums include the Phase 5.7 capture SHA-256 `f9519d1e6bea3cd243e02c9f5e112fb2d5abe429ba034b9aa7048fa5804571b7` and annotation manifest SHA-256 `0c1f420047aba0c354684d07e60f640c54f5794c48207524a568f2a4ec023314`.
- Start with retrieval readiness and the first-request wait. Plan identity, ownership, resource limits, dependency triage and durable storage before connecting real hosted inference. See the [prioritized backlog](improvement_backlog.md) and [security audit](security_audit.md) for issue-level root causes, effort and verification criteria.
