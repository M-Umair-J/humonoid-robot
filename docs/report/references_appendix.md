# Report: Contributions, references and appendix (not counted in the 8 pages)

---

## Author Contributions

**Umair Javed Khawaja** implemented SAC (networks, replay buffer, update rules and training loop), ran all training experiments (main runs, PPO and SB3 baselines, sweeps and reward shaping), and wrote the methodology and challenges sections. **Adeel Tahir** implemented the wrappers, baselines, evaluation, robustness and plotting code, ran the final evaluation, the robustness study and the literature comparison, and wrote the introduction, results, insights and conclusion. Both authors reviewed each other's work and prepared the presentation together.

## References

1. M. Towers et al. *Gymnasium: A Standard Interface for Reinforcement Learning Environments.* arXiv:2407.17032, 2024.
2. E. Todorov, T. Erez, Y. Tassa. *MuJoCo: A physics engine for model-based control.* IROS, 2012.
3. T. Haarnoja, A. Zhou, P. Abbeel, S. Levine. *Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor.* ICML, 2018. arXiv:1801.01290.
4. T. Haarnoja et al. *Soft Actor-Critic Algorithms and Applications.* arXiv:1812.05905, 2018.
5. S. Fujimoto, H. van Hoof, D. Meger. *Addressing Function Approximation Error in Actor-Critic Methods.* ICML, 2018. arXiv:1802.09477.
6. J. Schulman et al. *Proximal Policy Optimization Algorithms.* arXiv:1707.06347, 2017.
7. V. Mnih et al. *Human-level control through deep reinforcement learning.* Nature 518, 2015. (DQN)
8. A. Raffin et al. *Stable-Baselines3: Reliable Reinforcement Learning Implementations.* JMLR 22(268), 2021.
9. S. Huang et al. *CleanRL: High-quality Single-file Implementations of Deep Reinforcement Learning Algorithms.* JMLR 23(274), 2022. Benchmark tables: docs.cleanrl.dev/rl-algorithms/sac and /td3 (accessed Dec 2026).
10. J. Weng et al. *Tianshou: A Highly Modularized Deep Reinforcement Learning Library.* JMLR 23(267), 2022. MuJoCo benchmark: github.com/thu-ml/tianshou, examples/mujoco (accessed Dec 2026).
11. A. Raffin. *RL Baselines3 Zoo*, 2020. Results: github.com/DLR-RM/rl-baselines3-zoo, benchmark.md (accessed Dec 2026).
12. X. Chen, C. Wang, Z. Zhou, K. Ross. *Randomized Ensembled Double Q-Learning: Learning Fast Without a Model.* ICLR, 2021.
13. T. Hiraoka et al. *Dropout Q-Functions for Doubly Efficient Reinforcement Learning.* ICLR, 2022.

## Appendix: Supplementary Results

![Figure A1. Evaluation return against training time. The three SAC seeds shared one GPU, so each took about three times longer than it would alone (about 25 minutes).](../../analysis/figures/report/wall_clock.svg)

![Figure A2. Final performance on the original reward. Bars are means; each dot is one evaluation episode.](../../analysis/figures/report/final_bars.svg)

![Figure A3. Share of episodes that end in a fall, for the conditions of Figure 6.](../../analysis/figures/report/robustness_falls.svg)

**Table A1. Final evaluation of every policy (20 episodes each): last policy and best checkpoint during training.**

| Run | Last: return | Falls | Distance (m) | Best: return | Falls | Distance (m) |
|-----|---:|---:|---:|---:|---:|---:|
| SAC (ours), seed 0 | 5143 ± 1057 | 20% | 7.8 | 5693 ± 52 | 0% | 9.4 |
| SAC (ours), seed 1 | 5598 ± 108 | 0% | 8.2 | 5217 ± 1036 | 20% | 8.7 |
| SAC (ours), seed 2 | 4433 ± 1517 | 30% | 4.5 | 5450 ± 35 | 0% | 6.5 |
| SAC (ours), forward reward ×2 | 6226 ± 47 | 0% | 16.2 | 6264 ± 29 | 0% | 16.7 |
| SAC (SB3 reference) | 5020 ± 1183 | 20% | 7.3 | 5434 ± 642 | 10% | 8.7 |
| PPO (2M steps) | 2905 ± 1198 | 100% | 4.1 | 2201 ± 1241 | 95% | 3.2 |

**Table A2. Operating range of the default SAC agent.**

| Category | Tolerated (return within 10% of nominal) | Breakdown (return below half of nominal) |
|---|---|---|
| Physics | mass ×0.7–1.0, friction ×0.5–1.25, gravity ×0.8–1.1 | friction ×0.25 |
| Sensors and motors | observation noise up to 20%, action noise up to 40% | motor strength ×0.7 or less |
| Disturbances | pushes of 50 N, initial noise ×5 | pushes of 200 N, initial noise ×15 |

![Figure A4. Behavior at different stages of training (SAC seed 1, same initial state in every row). Videos are provided in the videos folder.](../../analysis/figures/report/filmstrip.png)
