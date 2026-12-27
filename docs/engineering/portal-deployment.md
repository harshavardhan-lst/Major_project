# BridgeInspect AI local deployment

Use the prepared Windows x64 workstation from PowerShell at the repository root.
This is a loopback academic demonstration. Keep port 8000 private.

## Prerequisites

Use the existing Python 3.11 virtual environment, Node 22.13+ or 24, built React
assets, SQLite workspace, local knowledge index and verified CPU artifacts. A
source checkout alone cannot run the trained model. Preserve the original
Qwen language GGUF, matching projector, switchable epoch 2 LoRA and pinned
llama.cpp binaries. See [runtime setup](phase14b_cpu_feasibility.md) and
[adapter notes](phase14d_cpu_reliability.md). Never copy credentials or private
inspection data into Git.

## Launch

Close unused applications to leave memory for the browser, API and one worker.
Use the same terminal for database setup and startup.

```powershell
$env:BRIDGE_SECURITY_MODE = 'local'
$env:BRIDGE_INFERENCE_MODE = 'local_cpu_validation'
$env:BRIDGE_DB_PATH = 'outputs/backend/inspections-test.sqlite3'
if (!(Test-Path frontend/node_modules)) { npm.cmd --prefix frontend ci }
npm.cmd --prefix frontend run build
if ($LASTEXITCODE) { throw 'Frontend build failed' }
.\.venv\Scripts\python.exe -m backend.local_validation
```

For an **empty** workspace only, run the following before starting the server.
Supply an address you control and a private passphrase. For existing accounts,
reuse the existing administrator. Follow the [backup and migration instructions](authentication_architecture.md)
before changing a legacy database.

```powershell
.\.venv\Scripts\python.exe -m backend.admin_cli bootstrap-admin --name 'BridgeInspect Administrator' --email (Read-Host 'Administrator email')
```

For Google sign-in use `.\backend\start_google.ps1` instead of the Python
launch command. Follow [Google configuration](google_sign_in.md). Do not start a
second API or Vite server. Visit [the portal](http://127.0.0.1:8000/login).
Register an engineer and approve the account from Administration. Sign out of
the administrator role before signing in as the engineer.

## Manual QA from VS Code

Open the repository folder and choose **Terminal → Run Task**. Use these tasks one at a time. They use the project virtual environment, run steps in order and stop on the first failure. The shared task lock refuses concurrent runs. Nothing starts on folder open.

1. **BridgeInspect: Test and build** runs Python tests, frontend tests, lint, TypeScript and the production build.
2. **BridgeInspect: Auth and browser QA** checks the API and then opens the built portal in local headless Chromium. Leave loopback port 5173 free. This needs the existing Playwright installation and browser binaries.
3. **BridgeInspect: Optional guarded development pair (real CPU)** is manual only. Finish other inspections first. It submits two verified development photos sequentially to an isolated local API, checking memory before each. Replays must return the same reports without new inference. It checks logout, persistence and both comparison orders. If the guard stops a run, inspect its last stage before considering another run.

Both QA modes use disposable databases and generated accounts. Each prints a new private results path under `outputs/dot-local-check`. Keep these files local. The real pair uses local model artifacts and does not populate your portal history.

Equivalent PowerShell commands, run individually

```powershell
.\.venv\Scripts\python.exe -m experiments.portal_qa build
.\.venv\Scripts\python.exe -m experiments.portal_qa auth
# Optional real inference only
.\.venv\Scripts\python.exe -m experiments.portal_qa pair
```

## Demonstrate the workflow

1. Open **New inspection**, choose two distinct original photos and verify both previews.
2. Choose **Analyze both images**. Each successful analysis creates a separate
   record. If the second stops, check **Inspection history** before retrying.
3. Read each automated grade and the three comparison lines. Expand **Technical
   evidence and engineering references** to check limitations and guidance.
4. For supported findings, open **Engineer-Assisted Assessment**. Inspect each
   original independently. Select position, spread and the observed material
   effect. If a choice is unsupported, leave it uncertain. Never infer depth
   from an unscaled photo or select a stronger effect just to finish the form.
5. Only confirm a complete, clear view after resolving all indications. Editing
   a selection clears that bridge's confirmation. Choose **Compare engineer
   observations**. Incomplete reviews must remain unresolved. An earlier review
   recommendation requires two supported grades and relevant, consistent guidance.
6. Reopen the saved reports in **Compare inspections**, reversing A and B.
   Reports and resized photo previews persist in the private SQLite database.
   Original upload files and temporary assisted entries are discarded.
   Select a history thumbnail to open its report and click the photo to enlarge it.
   Sign out and stop the terminal with Ctrl+C.

The worker needs at least 3.25 GiB each of available physical and commit memory
at launch. Sustained paging can still stop a run. Let other workloads finish,
then retry. Never bypass these checks. If retrieval is unavailable, check
`outputs/knowledge_index` before interpreting a withheld recommendation.
