# Hyperparameter sweep configs

Each file inherits `../sac_default.yaml` (via `base:`) and changes **one** hyperparameter.
All sweeps run for **300k steps** with seed 0, so they finish in a reasonable time. The
`sac_sweepbase` config is the matching default run at 300k steps, used as the reference curve.

| Config | Changed value | Default |
|--------|---------------|---------|
| `sac_sweepbase.yaml` | none (300k reference) | — |
| `sac_lr1e-4.yaml` | actor/critic/alpha lr = 1e-4 | 3e-4 |
| `sac_lr1e-3.yaml` | actor/critic/alpha lr = 1e-3 | 3e-4 |
| `sac_alpha0.05.yaml` | fixed alpha = 0.05 | auto |
| `sac_alpha0.2.yaml` | fixed alpha = 0.2 | auto |
| `sac_bs128.yaml` | batch size = 128 | 256 |
| `sac_bs512.yaml` | batch size = 512 | 256 |
| `sac_obsnorm.yaml` | observation normalization on (ablation) | off |

Run them all with `scripts/run_sweeps.ps1`.
