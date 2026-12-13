# Report draft: Discussion, Challenges part (Member A)

*Target length: about half a page. Member B writes the "Insights" and "Improvements" parts of
the Discussion. Details and numbers: `docs/PROGRESS.md`.*

---

### 5.1 Challenges encountered

**Compute budget vs. number of experiments.** A rigorous study needs several seeds per
configuration, but our first working implementation trained at only 43 steps/s, about 7 hours
per 1M-step run. Three main seeds plus a hyperparameter study would not have fit in the
project time. Profiling showed the GPU was not the bottleneck: launching each small kernel took
~44 µs under the Windows display driver, and one update is several hundred kernels. Recording
the update and action selection as **CUDA graphs** removed this overhead (~19× faster, 805
steps/s). Capturing a graph forbids anything that synchronizes the GPU with the CPU, so we had
to find and remove hidden syncs, for example the argument validation inside PyTorch's `Normal`
distribution.

**Memory vs. parallelism.** The laptop has 15 GB of RAM and an 8 GB GPU. A standard 1M-step
replay buffer for Humanoid needs ~3 GB, and each training process needs another ~1.5 GB for
the CUDA libraries. Storing each observation only once halved the buffer and moved it onto the
GPU, which let up to four runs train at the same time. Memory still dictated the schedule: SB3's
SAC keeps its buffer in RAM, so it had to wait until the sweeps had finished.

**Seed variance hides hyperparameter effects.** At 300k steps the three default seeds scored
between 1213 and 4053. With one seed per variant, half of the sweep conclusions would have been
unreliable (e.g. batch size 512 is *better* than the default on one seed and worse on the
others). We ran 3 seeds per variant and compared each variant with the default on the same seed.

**A high return is not walking.** All default SAC runs reach ~5000–5700, which looks like
solving the task. Their forward velocity is only ~0.45 m/s, because ~5000 of the return is the
"healthy" bonus for not falling. The agent found a safe, slow shuffle. We only noticed this
because we logged velocity and distance next to the return. Doubling the forward-reward weight
during training produced a real walking gait (1.06 m/s), which scored higher even on the
original reward.

**Smaller pitfalls.**
- Treating the 1000-step time limit as a terminal state would bias the critic. We bootstrap
  through truncations.
- The naive tanh log-probability correction underflows when actions saturate. We use a stable
  form.
- A PowerShell launcher quietly turned the seed list `1,2` into seed `12`. Because training is
  deterministic, those runs were still valid, and we kept them as a third seed.

### Trade-offs (CEP attribute WP-2)

| Conflicting requirements | Our choice |
|--------------------------|-----------|
| Sample efficiency vs. stability | Off-policy SAC with twin critics and slow target networks |
| Exploration vs. exploitation | Learned α instead of a fixed one (fixed α was worse on every seed) |
| Experiment coverage vs. compute time | CUDA graphs; 300k-step sweeps instead of 1M |
| Memory vs. parallel seeds | Shared-observation GPU replay buffer |
| Reward maximization vs. intended behavior (walking) | Report velocity and distance; reward-shaping experiment |
