# Start from a local PowerShell terminal. Credentials stay in this process tree.
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)

if (-not $env:BRIDGE_GOOGLE_CLIENT_ID) {
    $env:BRIDGE_GOOGLE_CLIENT_ID = (Read-Host 'Paste your Google Web client ID').Trim()
}
if ($env:BRIDGE_GOOGLE_CLIENT_ID -notmatch '^[A-Za-z0-9._-]+\.apps\.googleusercontent\.com$') {
    throw 'Enter the Web application client ID ending in .apps.googleusercontent.com.'
}
if (-not $env:BRIDGE_GOOGLE_CLIENT_SECRET) {
    $secret = Read-Host 'Paste the OAuth client secret (input is hidden)' -AsSecureString
    $env:BRIDGE_GOOGLE_CLIENT_SECRET = [Net.NetworkCredential]::new('', $secret).Password.Trim()
    $secret.Dispose()
}
if (-not $env:BRIDGE_GOOGLE_CLIENT_SECRET) { throw 'The client secret is required.' }

$listener = Get-NetTCPConnection -State Listen -LocalPort 8000 -ErrorAction SilentlyContinue
if ($listener) {
    $worker = Get-CimInstance Win32_Process -Filter "ProcessId=$($listener.OwningProcess)"
    if ($worker.Name -notmatch '^python(w|[0-9.]*)?\.exe$' -or $worker.CommandLine -notmatch '\s-m\s+backend\.local_validation(?:\s|$)') {
        throw 'Another application owns port 8000. Close it before starting BridgeInspect.'
    }
    if ((Read-Host 'Restart the existing BridgeInspect backend now? [y/N]') -ne 'y') { return }
    Stop-Process -Id $worker.ProcessId -ErrorAction Stop
    Wait-Process -Id $worker.ProcessId -Timeout 10 -ErrorAction SilentlyContinue
}
Write-Host 'Open http://127.0.0.1:8000/login when startup completes. Keep this window open.'
& .\.venv\Scripts\python.exe -m backend.local_validation
