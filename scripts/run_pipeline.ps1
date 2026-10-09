<#
.SYNOPSIS
  One command for the whole RareCandyRL pipeline (PowerShell, Windows / Linux / macOS).
.EXAMPLE
  .\scripts\run_pipeline.ps1 -Profile smoke                  # 5-10 min: checks that every stage runs
.EXAMPLE
  .\scripts\run_pipeline.ps1 -Profile full -Background       # overnight; keeps running after you close the window
.EXAMPLE
  .\scripts\run_pipeline.ps1 -Profile full -Phase1 -Name phase1 -Background   # Phase 1: does the learned judge help?
.EXAMPLE
  .\scripts\run_pipeline.ps1 -Profile full -Extra "--only judge_loop --force"
.NOTES
  Safe to stop (Ctrl+C / Stop-Process) and run again with the same arguments: finished steps are skipped.
#>
param(
    [ValidateSet("smoke", "quick", "full")][string]$Profile = "quick",
    [string]$Name = "main",
    [int]$Workers = 0,                 # 0 = automatic (CPU cores - 1, at most 8)
    [string]$Device = "auto",          # auto | cuda | cpu
    [switch]$WithNet,                  # also train a policy network by imitating the search (hours more)
    [switch]$Phase1,                   # only the Phase 1 stages: judge0, hp_eval, base_eval, judge_loop, judge_gate
    [switch]$DryRun,                   # print the commands, run nothing
    [switch]$Background,               # detach; follow with Get-Content runs\<Name>\console.log -Wait
    [string]$Extra = ""                # more battle_bot.pipeline arguments, e.g. "--only judge_loop --force"
)
$ErrorActionPreference = "Continue"    # python writes warnings to stderr; they must not abort the run
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$env:KMP_DUPLICATE_LIB_OK = "TRUE"     # Windows + Anaconda: numpy's MKL and PyTorch each load an OpenMP runtime
$env:PYTHONUNBUFFERED = "1"

$pyArgs = @("-u", "-m", "battle_bot.pipeline", "--profile", $Profile, "--name", $Name, "--device", $Device)
if ($Workers -gt 0) { $pyArgs += @("--workers", $Workers) }
if ($WithNet) { $pyArgs += "--with-net" }
if ($Phase1) { $pyArgs += "--phase1" }
if ($DryRun) { $pyArgs += "--dry-run" }
if ($Extra) { $pyArgs += ($Extra -split "\s+" | Where-Object { $_ }) }

$runDir = Join-Path $Root "runs\$Name"
New-Item -ItemType Directory -Force $runDir | Out-Null
$console = Join-Path $runDir "console.log"

if ($Background) {
    $p = Start-Process python -ArgumentList $pyArgs -WorkingDirectory $Root -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput $console -RedirectStandardError "$console.err"
    Write-Host "started (pid $($p.Id))"
    Write-Host "follow it : Get-Content `"$console`" -Wait -Tail 30"
    Write-Host "stop it   : Stop-Process -Id $($p.Id)      (run the same command again later to continue)"
}
else {
    python @pyArgs 2>&1 | Tee-Object -FilePath $console -Append
    exit $LASTEXITCODE
}
