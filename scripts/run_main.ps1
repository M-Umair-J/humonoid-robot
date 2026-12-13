# Main experiment: our SAC on Humanoid, 3 seeds x 1M steps, run in parallel on one GPU.
# Each run uses ~1.5 GB of GPU memory for its replay buffer, so 3 runs fit in 8 GB.
# Usage (from the project root):   .\scripts\run_main.ps1
# Console output of each run goes to results\<run>\stdout.log

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root ".venv\Scripts\python.exe"
Set-Location $root

foreach ($seed in 0, 1, 2) {
    $run = "sac_default_seed$seed"
    New-Item -ItemType Directory -Force "results\$run" | Out-Null
    Start-Process -FilePath $python -WorkingDirectory $root -NoNewWindow `
        -ArgumentList "-u", "-m", "src.train_sac", "--config", "configs/sac_default.yaml", "--set", "seed=$seed" `
        -RedirectStandardOutput "results\$run\stdout.log" -RedirectStandardError "results\$run\stderr.log"
    Write-Host "Started $run"
}
Write-Host "Watch progress:  Get-Content results\sac_default_seed0\stdout.log -Wait -Tail 5"
Write-Host "Live curves:     .venv\Scripts\tensorboard.exe --logdir results"
