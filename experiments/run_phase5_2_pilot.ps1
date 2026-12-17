[CmdletBinding()]
param([switch]$PreflightOnly, [switch]$Decomposed)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$pilotPython = Join-Path $projectRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pilotPython -PathType Leaf)) {
    throw 'Project-local .venv Python was not found.'
}

$pilotMutex = [System.Threading.Mutex]::new($false, 'Local\BridgeInspectionPhase52Pilot')
$lockAcquired = $false
$pilotExit = 1
try {
    try {
        $lockAcquired = $pilotMutex.WaitOne(0)
    } catch [System.Threading.AbandonedMutexException] {
        $lockAcquired = $true
    }
    if (-not $lockAcquired) { throw 'Another Phase 5.2 pilot supervisor is active.' }

    $pilotWorkers = @(Get-CimInstance Win32_Process -Filter "Name LIKE 'python%' OR Name = 'py.exe'" |
        Where-Object { $_.CommandLine -match 'bridge_inspection[./\\]vision|SmolVLM|PHASE52_PILOT|run_phase5_2_pilot' })
    if ($pilotWorkers.Count) {
        throw "An existing model worker or pilot was detected. PIDs: $($pilotWorkers.ProcessId -join ', ')"
    }

    $pilotMemory = Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory
    Push-Location -LiteralPath $projectRoot
    try {
        $pilotArgs = @(
            "--windows-available=$($pilotMemory.AvailableBytes)",
            "--windows-committed=$($pilotMemory.CommittedBytes)",
            "--windows-commit-limit=$($pilotMemory.CommitLimit)"
        )
        if ($PreflightOnly) { $pilotArgs += '--preflight-only' }
        if ($Decomposed) { $pilotArgs += '--decomposed' }
        & $pilotPython -X utf8 -u -m experiments.run_phase5_2_pilot @pilotArgs
        $pilotExit = $LASTEXITCODE
    } finally {
        Pop-Location
    }
} finally {
    if ($lockAcquired) { $pilotMutex.ReleaseMutex() }
    $pilotMutex.Dispose()
}
exit $pilotExit
