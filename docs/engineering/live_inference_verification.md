# Live inference verification after endpoint approval

## Prepare the private test

Obtain approval to provision the endpoint and process two different inspection images. Use two distinct, authorized views with known components. Separately record human review criteria and expected visible evidence. Confirm that the private GPU endpoint checks both transport and access control. Verify the checkpoint revision, the worker's FP16 state and the cache status using the protected readiness path.

Keep the existing working database untouched. Bootstrap and activate a test engineer against a fresh database. From the project root in PowerShell:

```powershell
$env:BRIDGE_DB_PATH = 'outputs/backend/phase11g-live-test.sqlite3'
$env:BRIDGE_SECURITY_MODE = 'local'
$env:BRIDGE_INFERENCE_MODE = 'remote_gpu'
$env:BRIDGE_GPU_ORIGIN = 'https://replace-with-approved-worker.example.test'
# Inject BRIDGE_GPU_TOKEN from the operator's secret store.
.\.venv\Scripts\python.exe -m backend.admin_cli bootstrap-admin --name 'Pilot Administrator' --email 'replace-with-controlled-address@example.test'
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --no-proxy-headers --no-access-log
```

In a second terminal, run `npm.cmd run dev` from `frontend` and open `http://127.0.0.1:5173/`. Make the engineer account active through Administration, then sign in as that engineer. Keep session and GPU credentials separate.

## Evidence to collect

1. Confirm the backend, local knowledge index and GPU model are ready. Check that the selected mode is **Remote Qwen** and that the model and revision match. Verify that the worker rejects requests without approved credentials.
2. Upload the first authorized image. Confirm that the report is a remote Qwen observation, that its image name and dimensions match the upload, and that there is one immutable ID and one current owner. Record latency and the number of generation attempts.
3. Compare observations against the actual photograph. Verify each reported label, component, location and cue. Review uncertainties and malformed responses separately. The parser's acceptance is a text check. Confirm that the report shows the provisional visual rule and that any citations refer to relevant engineering context. A valid no-match response requires a separate suitable scenario for checking citations end to end.
4. Save engineer review notes. Download JSON and Markdown. Confirm ownership, model revision, visual severity, sources and review fields. Use a second approved account to verify that detail, evidence, review, exports, history, and key replay remain owner-scoped.
5. Upload the second, different image. Verify that it yields a distinct saved ID, that the record describes the second image, and that each report remains independent. Abort one submission under controlled test conditions and check recovery and durable replay without initiating automatic retries.
6. Exercise unavailable GPU and insufficient-memory handling in an approved test environment. Check for clear errors, safe clearing or retention of reservation, and no synthetic substitution. Record the GPU, runtime, deployment settings, image authorization, events and measured timings. Report mismatches and missing references plainly.

The local mock tests cover the worker contract and errors, the production parser and corrective attempt, authenticated report persistence and isolation. Phase 11G Colab completed the standalone inference path. The test on this page requires an approved private HTTPS worker on GPU resources already available at no additional cost. Pair Phase 11G.1 clients and workers so both recognize the versioned prompt selectors. Report approval and maintenance priority stay with the human engineer. [Hosted pilot and run constraints](vision_output_refinement.md)
