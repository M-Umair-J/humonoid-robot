# Hyperparameter sensitivity sweeps for our SAC (300k steps each).
# Runs $Parallel sweeps at a time (each needs ~0.45 GB GPU memory and ~1.5 GB RAM).
# Usage (from the project root):
#   .\scripts\run_sweeps.ps1                         # seed 0, 4 at a time
#   .\scripts\run_sweeps.ps1 -Seeds "1,12" -Parallel 2  # extra seeds (comma-separated string)
# The 300k reference ("sweepbase") is skipped for seeds that have a main run
# (results\sac_default_seed<k>): training is deterministic, so its first 300k steps are identical.

# Seeds is a string because "powershell -File script.ps1 -Seeds 1,2" passes "1,2" as one string
# (an [int[]] parameter silently turned it into the single seed 12).
param([int]$Parallel = 4, [string]$Seeds = "0")
$Seeds = @($Seeds -split ',' | ForEach-Object { [int]$_.Trim() })
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root ".venv\Scripts\python.exe"
Set-Location $root

$configs = Get-ChildItem "configs\sweeps\*.yaml" | Sort-Object Name
$running = @()
foreach ($seed in $Seeds) {
    foreach ($cfg in $configs) {
        $variant = (Select-String -Path $cfg.FullName -Pattern '^variant:\s*(\S+)').Matches[0].Groups[1].Value
        if ($variant -eq "sweepbase" -and (Test-Path "results\sac_default_seed$seed\checkpoints\step_300000.pt")) { continue }
        $run = "sac_${variant}_seed$seed"
        if (Test-Path "results\$run\checkpoints\step_300000.pt") { Write-Host "Skip $run (done)"; continue }
        while (($running | Where-Object { -not $_.HasExited }).Count -ge $Parallel) { Start-Sleep -Seconds 30 }
        New-Item -ItemType Directory -Force "results\$run" | Out-Null
        $running += Start-Process -FilePath $python -WorkingDirectory $root -NoNewWindow -PassThru `
            -ArgumentList "-u", "-m", "src.train_sac", "--config", "configs/sweeps/$($cfg.Name)", "--set", "seed=$seed" `
            -RedirectStandardOutput "results\$run\stdout.log" -RedirectStandardError "results\$run\stderr.log"
        Write-Host "Started $run"
    }
}
$running | Wait-Process
Write-Host "All sweeps finished."
