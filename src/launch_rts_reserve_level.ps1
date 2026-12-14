param(
    [switch]$Smoke,
    [switch]$Resume,
    [string[]]$Policies = @(),
    [double]$TimeLimit = 300,
    [double]$ErrorScale = 1.0,
    [int]$Threads = 0,
    [string]$Python = "python"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$script = Join-Path $PSScriptRoot "run_rts_reserve_level.py"
$mode = if ($Smoke) { "smoke" } else { "full" }
if ($ErrorScale -ne 1.0) { $mode = "{0}_err{1:000}" -f $mode, [int][Math]::Round($ErrorScale * 100) }
$folder = Join-Path $root "results\highs\reserve_level\$mode"
$logs = Join-Path $folder "logs"
New-Item -ItemType Directory -Force -Path $logs | Out-Null
$common = @("-u", "`"$script`"", "--time-limit", "$TimeLimit", "--error-scale", "$ErrorScale")
if ($Smoke) { $common += "--smoke" }

if (-not (Test-Path (Join-Path $folder "initial_state.json"))) {
    & $Python @("-u", $script, "--initialize", "--time-limit", "$TimeLimit", "--error-scale", "$ErrorScale") @(if ($Smoke) { "--smoke" })
    if ($LASTEXITCODE -ne 0) { throw "Initialization failed" }
}
if ($Policies.Count -eq 0) {
    $Policies = (& $Python $script --list --error-scale $ErrorScale).Trim().Split(" ")
}
if ($Threads -le 0) {
    $Threads = [Math]::Max(1, [Math]::Min(4, [Math]::Floor(0.85 * [Environment]::ProcessorCount / $Policies.Count)))
}
$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$launched = @()
foreach ($policy in $Policies) {
    $arguments = $common + @("--policy", $policy)
    if ($Resume) { $arguments += "--resume" }
    $env:HIGHS_THREADS = "$Threads"
    $process = Start-Process -FilePath $Python -ArgumentList $arguments -WorkingDirectory (Join-Path $root "src") `
        -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput (Join-Path $logs "$($policy)_$stamp.log") `
        -RedirectStandardError (Join-Path $logs "$($policy)_$stamp.err.log")
    $launched += [pscustomobject]@{ policy = $policy; pid = $process.Id; threads = $Threads; started = $stamp }
}
$launched | ConvertTo-Json | Set-Content -Encoding UTF8 (Join-Path $logs "launched_$stamp.json")
$launched | Format-Table -AutoSize
