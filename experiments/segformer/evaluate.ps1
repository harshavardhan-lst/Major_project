param([string] $Candidate, [switch] $Refined)
$ErrorActionPreference = 'Stop'
$previous = $env:PYTHONPATH
Push-Location (Join-Path $PSScriptRoot '..\..')
try {
    $name = if ($Refined) {'BridgeInspect-refined.zip'} else {'BridgeInspect-candidate.zip'}
    if (-not $Candidate) { $Candidate = Join-Path $HOME "Downloads\$name" }
    if (-not (Test-Path -LiteralPath $Candidate -PathType Leaf)) {
        throw "Save the private Colab candidate ZIP at $Candidate first."
    }
    $env:PYTHONPATH = "$HOME\.bridgeinspect-tools\segformer;."
    $flags = @()
    if ($Refined) { $flags += '--refined' }
    & .\.venv\Scripts\python.exe -m experiments.segformer.evaluate $Candidate @flags
    if ($LASTEXITCODE) { throw 'Evaluation stopped. Check the error before retrying.' }
} finally {
    $env:PYTHONPATH = $previous
    Pop-Location
}
