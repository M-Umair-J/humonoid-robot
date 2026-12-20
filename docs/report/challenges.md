# Report: Discussion, Challenges part (Member A)

*Details and numbers: `docs/PROGRESS.md`.*

---

## 5. Discussion

### 5.1 Challenges and trade-offs

**Compute budget.** At the initial 43 steps/s, one run of a million steps took about 7 hours, which ruled out a study with several seeds. Profiling identified kernel launches, not GPU arithmetic, as the bottleneck. CUDA graphs solved this, but forbid any synchronization between GPU and CPU, so hidden synchronizations had to be found and removed, for example in the `Normal` distribution of PyTorch.

**Seed variance.** At 300k steps the default seeds differ by almost a factor of two, and a batch size of 512 beats the default on one seed but loses on the other two. Every variant was therefore run on three seeds and compared with the default on the same seed. A launcher error ran seed 12 in place of seed 2 in the sweeps; because training is deterministic, these runs are valid and were retained.

Table 7 summarizes the conflicting requirements of the project and how each was resolved.

**Table 7. Conflicting requirements and design decisions (CEP attribute WP-2).**

| Conflicting requirements | Decision |
|--------------------------|-----------|
| Sample efficiency and stability | Off-policy SAC with twin critics and slow target networks |
| Exploration and exploitation | Learned temperature instead of a fixed one |
| Experiment coverage and compute time | CUDA graphs; sweeps of 300k steps instead of 1M |
| Memory and parallel seeds | GPU replay buffer with shared observations |
| Reward maximization and intended behavior | Velocity and distance reported; reward-shaping experiment |
