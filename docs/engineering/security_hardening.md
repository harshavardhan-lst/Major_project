# Phase 11D/11E security hardening

10 December 2026. Authentication and account authorization govern both synthetic and model inspection routes. The application remains private and was exercised over loopback with temporary databases and generated credentials. [Authentication contracts](authentication_architecture.md) · [Database migrations](database_migrations.md)

## Controls and configuration

- Local HTTP requires a loopback client and Host. Production requires an exact configured HTTPS origin and the corresponding Host. The API disables production Swagger and OpenAPI routes. Production serves the client and API under one trusted origin. The documented direct Uvicorn command disables implicit proxy headers. Behind TLS termination, configure the intended proxy explicitly so the application observes HTTPS, forwarded addresses cannot be supplied by remote clients, and the edge is the only path to the API. The application consumes the ASGI peer address and ignores arbitrary forwarded-IP request headers.
- State-changing browser requests require an allowed Origin, and session-based mutations require a CSRF token. The existing image path validates byte limits, decoded format, extension, dimensions, pixel count, and frame count. It treats Pillow decompression warnings as rejection and uses generated temporary paths. Authentication, Origin, CSRF and submission quotas run before upload parsing. The streaming multipart envelope cap remains in place. Other state-change bodies are capped at 16 KiB.
- API responses use `Cache-Control: no-store`, MIME sniffing protection, frame denial, no-referrer, a restrictive API content security policy and production HSTS. The static Vercel configuration separately specifies a frontend content security policy. Preserve equivalent headers at the eventual same-origin frontend ingress. React renders report and account strings as text. Report links accept HTTP/S without embedded credentials, and SQL filters, identifiers and updates use bound parameters.
- Hashing concurrency is bounded to two operations. The fixed-window limiter has at most 4,096 live keys per process. Full or expired inspection queues preserve their existing behavior. A valid request must pass the submission limit even with a fresh idempotency key. A warm idempotent replay uses submission capacity, while starting new model work also uses the inference quota. HTTP 429 includes `Retry-After`. Authentication hashing saturation can return HTTP 503.

| Environment setting | Default per 60-second window |
| --- | ---: |
| `BRIDGE_LOGIN_LIMIT` | 8 per normalized account, 16 per peer IP and 128 across the process |
| `BRIDGE_REGISTRATION_LIMIT` | 6 per peer IP and 48 across the process |
| `BRIDGE_PASSWORD_CHANGE_LIMIT` | 5 per account |
| `BRIDGE_INSPECTION_LIMIT` | 30 submissions per engineer |
| `BRIDGE_INFERENCE_LIMIT` | 12 new inference attempts per engineer |
| `BRIDGE_DOWNLOAD_LIMIT` | 60 report downloads per engineer |
| `BRIDGE_RATE_WINDOW_SECONDS` | 60 seconds |

Login, registration, logout, password changes, role changes, activation/deactivation, explicit legacy assignment and denials produce audit records. Rows include timestamps, event/outcome, correlation IDs and applicable account IDs. Account assignment events also hold the inspection ID. Administrator-only audit pages expose records without passwords, session IDs, authentication tokens, raw model responses, inspection images, or review notes. Repeated authorization and quota denials are capped at 60 events per type per limiter window to bound audit writes. Routine login failures within rate limits are recorded. Audit records remain local until an operator retention policy is implemented. The database and backups contain personal data and should be kept private.

## Dependency triage

| Package | Installed before → after | Advisory evidence and applicability |
| --- | --- | --- |
| `filelock` | 4.2.4 → **4.3.3** | OSV matched 30 identifiers at 4.2.4. The recorded fixed releases were 4.2.12 for one match and 4.3.0 for the other 29. GHSA-22wc-j8c9-7gxg describes the POSIX shared-directory conditions of `ReadWriteLock` and lists 4.3.0 as fixed. Hugging Face uses `FileLock` and `SoftFileLock` on its artifact paths, so file locking is a real dependency. The example POSIX `ReadWriteLock` path has no demonstrated reachability in the tested Windows/API workflow. Keep model caches isolated from untrusted local writers. |
| `setuptools` | 78.1.0 → **84.2.1** | GHSA-5rjg-fvgr-3xxf/PYSEC-2025-49 fixed in 78.1.1, GHSA-h35f-9h28-mq5c/PYSEC-2026-3447 fixed in 83.0.0, and GHSA-xmj3-9gf7-h52w affects versions from 38.2.2 up to 84.1.0. These concern package downloading, macOS source distribution assembly, and Windows legacy wheel installation. Inspection routes use none of those packaging operations. The affected Windows case is relevant to legacy installs that run outside the application. |
| `argon2-cffi` and bindings | Added **25.1.0** and **26.2.0** | The wheel-only resolver found the matching Windows x64 CPython ABI and transitive CFFI wheels before installation. |

The two targeted upgrades satisfy PyTorch's `filelock` and `setuptools>=77.0.3` requirements and Hugging Face Hub's `filelock>=3.10.0` requirement. `pip check` passed. The final OSV query matched no entries across 66 installed Python distributions, with local version suffixes normalized for PyPI lookup. npm audit returned no advisory matches for the frontend tree. These scans cover their advisory datasets at the time of verification. Platform-only and unreported issues remain outside that evidence. [filelock advisory](https://osv.dev/vulnerability/GHSA-22wc-j8c9-7gxg) · [setuptools download advisory](https://osv.dev/vulnerability/GHSA-5rjg-fvgr-3xxf) · [setuptools macOS advisory](https://osv.dev/vulnerability/GHSA-h35f-9h28-mq5c) · [setuptools Windows advisory](https://osv.dev/vulnerability/GHSA-xmj3-9gf7-h52w) · [Argon2 wheel support](https://argon2-cffi.readthedocs.io/en/25.1.0/installation.html)

Local scan artifacts are `outputs/engineering-audit/phase11de-osv-before.json`, `phase11de-osv-after.json`, and `phase11de-npm-audit.json` in the same directory.

## Verification and performance

**111 Python tests and 26 frontend tests passed**, including the existing 101 Python and 21 frontend cases adapted to signed-in flows as needed. TypeScript, ESLint, the Vite production build and `pip check` passed. New checks cover registration, duplicate/invalid login, session expiry and rotation, passphrase changes, CSRF, role escalation, cross-account reads/writes, independent idempotency, rate limits, legacy assignment and protected UI cleanup.

The local Chrome check used two independent engineers and an administrator with separately generated temporary passphrases. Engineer A uploaded and reviewed a synthetic report, downloaded JSON and Markdown, and saw the expected history and dashboard counts. Engineer B received the same 404 as a missing ID for A's inspection, reports, and review, then created a separate inspection and saw their own counts and history. The administrator saw account and event pages and received 403 for inspection contents. Chrome verified rejected anonymous upload and server-side logout revocation. It recorded zero page errors. The first diagnostic attempt's request-count assertion included the sign-in POST. The corrected trace counts inspection POSTs and passed.

A temporary read-only-derived copy of the existing schema-v0 database migrated to v2. Both reports and review values were preserved exactly and the new ownership columns remained null. SQLite integrity returned `ok`. The actual workspace database remains at version 0. Synthetic fixture migrations and separate assignment tests exercised ownership and immutable snapshots without using the real records through the API.

| Measurement over loopback | Phase 11B/11C baseline | Phase 11D/11E |
| --- | ---: | ---: |
| API listening / observed indexed readiness | 0.62 s / 6.77 s | 2.06 s / 23.42 s |
| MiniLM warm-up, off the request path | 6.11 s | 21.30 s |
| First indexed upload after readiness | 78 ms | 136 ms |
| Subsequent indexed uploads | 35.8 and 36.7 ms | 79.9 and 73.7 ms |
| Warm retrieval for those uploads | 7.9 and 7.4 ms | 25.3 and 22.6 ms |
| Chrome click to visible report | 131 ms | 255 ms |
| Password login HTTP round trip | — | 240 ms |
| Current-session probe, median of five | — | 9.8 ms |
| Protected dashboard / history, medians of five each | — | 16.2 / 17.3 ms |
| SQLite session lookup during the three uploads | — | 4.7–5.6 ms |
| Python startup / peak indexed working set | 84 / 556 MiB | 85 / 563 MiB |
| Minimum available physical RAM during the indexed capture | 4.53 GiB | 2.40 GiB |

These are representative synthetic HTTP measurements with the same local images and cached MiniLM/FAISS, using disposable databases. Phase 11D/11E loaded FAISS and MiniLM once each and used 21.34 process CPU-seconds during the sampled after-listening warm-up. Request latency regressed on this run and stayed below the three-second target. The SQLite session lookup accounts for several milliseconds. Retrieval itself and startup also timed higher under different laptop memory, cache and scheduling conditions. The difference cannot be attributed entirely to authentication. Data is in `outputs/engineering-audit/phase11de-verified-indexed.json`.

Build the frontend with `npm.cmd run build` from `frontend`, then run the profiler from the project root with a new output path.

```powershell
.\.venv\Scripts\python.exe -u .\docs\engineering\tools\profile_inspections.py --browser --output outputs/engineering-audit/phase11de-repeat.json
```

## Remaining work

- The limiter is per process. Reverse proxy policy, shared quotas if the service scales, retention, externally protected audit storage and production operational monitoring remain deployment work.
- Email verification, account recovery, MFA, password breach screening and a formal invite process remain future identity improvements. Administrators approve pending users after checking identity through the project's approved channel.
- A private GPU gateway and remote workload credentials, live Qwen timing, deployment hardening on the intended HTTPS host, and independent inference evaluation remain open. Local benchmarks are synthetic. Report readability improvements can proceed on the current API contracts. [Engineering backlog](improvement_backlog.md)

## Changed files

| Area | Created | Modified |
| --- | --- | --- |
| Backend | `backend/accounts.py`, `backend/admin_cli.py`, `backend/auth.py`, `backend/auth_routes.py`, `backend/auth_schemas.py`, `backend/http_security.py`, `backend/migrations.py` | `backend/config.py`, `backend/database.py`, `backend/inspection_requests.py`, `backend/main.py`, `backend/schemas.py`, `backend/service.py` |
| Frontend | `frontend/src/hooks/useAuth.ts`, `frontend/src/layouts/AuthProvider.tsx`, `frontend/src/pages/Account.tsx`, `frontend/src/pages/Admin.tsx` | `frontend/src/App.tsx`, `App.test.tsx`, `layouts/AppShell.tsx`, `services/api.ts`, `services/api.test.ts`, `styles.css`, `types/api.ts` under `frontend/src/`, plus `frontend/vercel.json` and `frontend/.env.example` |
| Tests and diagnostics | `tests/test_auth_security.py`, `tests/api_fixtures.py` | `tests/test_inspection_api.py`, `tests/test_inspection_reliability.py`, `docs/engineering/tools/profile_inspections.py`, `docs/engineering/tools/profile_browser.cjs` |
| Configuration | `.env.example` | `requirements.txt`, `requirements-web.txt` |
| Documentation | `docs/engineering/authentication_architecture.md`, `docs/engineering/database_migrations.md`, `docs/engineering/security_hardening.md` | `AGENTS.md`, `README.md`, `docs/engineering/improvement_backlog.md`, `docs/engineering/performance_optimization.md` |
