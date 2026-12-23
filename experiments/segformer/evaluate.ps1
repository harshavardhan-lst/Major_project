param(
    [string] $Candidate = (Join-Path $HOME 'Downloads\BridgeInspect-candidate.zip')
)
$ErrorActionPreference = 'Stop'
$previous = $env:PYTHONPATH
Push-Location (Join-Path $PSScriptRoot '..\..')
try {
    if (-not (Test-Path -LiteralPath $Candidate -PathType Leaf)) {
        throw "Save the private Colab candidate ZIP at $Candidate first."
    }
    $env:PYTHONPATH = "$HOME\.bridgeinspect-tools\segformer;."
    & .\.venv\Scripts\python.exe -m experiments.segformer.evaluate $Candidate
    if ($LASTEXITCODE) { throw 'Evaluation stopped. Check the error before retrying.' }
} finally {
    $env:PYTHONPATH = $previous
    Pop-Location
}
