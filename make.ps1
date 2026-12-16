<#
.SYNOPSIS
  Windows equivalent of the Makefile (no GNU make needed).
.EXAMPLE
  .\make.ps1 setup
  .\make.ps1 data
  .\make.ps1 all
#>
param(
    [Parameter(Position = 0)][string]$Target = "help",
    [string]$DataProfile = "full"
)
$ErrorActionPreference = "Stop"
$Py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

function Invoke-Step([string]$Name, [scriptblock]$Block) {
    Write-Host "==> $Name" -ForegroundColor Cyan
    & $Block
    if ($LASTEXITCODE -ne 0) { throw "Step '$Name' failed with exit code $LASTEXITCODE" }
}

$targets = [ordered]@{
    setup       = { Invoke-Step "setup" { python -m venv .venv; & $Py -m pip install --upgrade pip; & $Py -m pip install -r requirements.txt; & $Py -m pip install -e . } }
    data        = { Invoke-Step "data" { & $Py -m sutra.data_gen.generate --profile $DataProfile } }
    "data-sample" = { Invoke-Step "data-sample" { & $Py -m sutra.data_gen.generate --profile sample } }
    dq          = { Invoke-Step "dq" { & $Py -m sutra.dq.run } }
    pipeline    = { Invoke-Step "pipeline" { & $Py -m sutra.pipeline.run } }
    train       = { Invoke-Step "train" { & $Py -m sutra.forecasting.backtest } }
    risk        = { Invoke-Step "risk" { & $Py -m sutra.risk.run } }
    agent       = { Invoke-Step "agent" { & $Py -m sutra.agent.run --top 10 } }
    whatif      = { Invoke-Step "whatif" { & $Py -m sutra.simulate.whatif --all } }
    test        = { Invoke-Step "test" { & $Py -m pytest } }
    lint        = { Invoke-Step "lint" { & $Py -m ruff check src tests app; & $Py -m ruff format --check src tests app } }
    format      = { Invoke-Step "format" { & $Py -m ruff check --fix src tests app; & $Py -m ruff format src tests app } }
    all         = { & $targets["data"]; & $targets["dq"]; & $targets["pipeline"]; & $targets["train"]; & $targets["risk"]; & $targets["agent"]; & $targets["whatif"]; & $targets["test"] }
}

if ($Target -eq "help" -or -not $targets.Contains($Target)) {
    Write-Host "Targets: $($targets.Keys -join ', ')"
    exit 0
}
& $targets[$Target]
