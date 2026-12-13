"""Export small, shareable policy files from the full training checkpoints.

    .venv\\Scripts\\python.exe -m scripts.export_policies

Full SAC checkpoints (~3.3 MB) contain the critics and target critics, which are only needed
to continue training. For evaluation, robustness tests and videos, Member B only needs the
actor (+ observation normalizer), ~0.7 MB. This script writes those to
``results/<run>/policies/`` (committed to git); ``checkpoints/`` stays local.

Which steps are exported
    1M-step SAC runs  : every 100k steps + best      (progression videos, learning analysis)
    300k sweep runs   : final step only              (enough for any extra comparison)
    PPO / SB3-SAC     : a few milestones + best      (``.zip`` copied with its VecNormalize file)
"""

from __future__ import annotations

import re
import shutil

import torch

from src.utils import RESULTS_DIR

POLICY_KEYS = ("actor", "obs_rms", "config", "step", "meta")


def wanted_steps(run: str, total: int) -> set[int]:
    if run.startswith("sac_") and total >= 1_000_000:
        return set(range(100_000, total + 1, 100_000))
    if run.startswith("ppo_"):
        return {500_000, 1_000_000, 1_500_000, total}
    if run.startswith("sb3sac_"):
        return {250_000, 500_000, total}
    return {total}


def export_run(run_dir) -> list[str]:
    ckpt_dir, out_dir = run_dir / "checkpoints", run_dir / "policies"
    if not ckpt_dir.exists():
        return []
    files = list(ckpt_dir.glob("step_*.pt")) + list(ckpt_dir.glob("step_*.zip"))
    steps = {int(re.search(r"step_(\d+)", f.stem).group(1)): f for f in files}
    if not steps:
        return []
    keep = [steps[s] for s in sorted(wanted_steps(run_dir.name, max(steps))) if s in steps]
    for best in ("best.pt", "best.zip"):
        if (ckpt_dir / best).exists():
            keep.append(ckpt_dir / best)
    out_dir.mkdir(exist_ok=True)
    written = []
    for src in keep:
        dst = out_dir / src.name
        if src.suffix == ".pt":
            ckpt = torch.load(src, map_location="cpu", weights_only=False)
            torch.save({k: ckpt[k] for k in POLICY_KEYS if k in ckpt}, dst)
        else:
            shutil.copy2(src, dst)
            norm = src.with_name(src.stem + "_vecnormalize.pkl")
            if norm.exists():
                shutil.copy2(norm, out_dir / norm.name)
        written.append(dst.name)
    return written


def main() -> None:
    total_mb = 0.0
    for run_dir in sorted(p for p in RESULTS_DIR.iterdir() if p.is_dir()):
        written = export_run(run_dir)
        if written:
            mb = sum(f.stat().st_size for f in (run_dir / "policies").iterdir()) / 2**20
            total_mb += mb
            print(f"{run_dir.name:<24s} {len(written):>3d} policies  {mb:6.1f} MB")
    print(f"Total: {total_mb:.1f} MB")


if __name__ == "__main__":
    main()
