# Report: References and appendix (not counted in the 8 pages)

---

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

## Appendix

![Figure A1. Evaluation return against training time. The three SAC seeds shared one GPU, so each took about 3× longer than it would alone (about 25 minutes).](../../analysis/figures/wall_clock.png)

![Figure A2. Share of episodes that end in a fall, for the conditions of Figure 7.](../../analysis/figures/robustness_falls.png)

![Figure A3. Behavior at different training stages (SAC seed 1, the same initial state in every row). Videos: videos/ folder.](../../analysis/figures/filmstrip.png)

**Table A1. Final evaluation of every policy (20 episodes each): last policy and "best" checkpoint.**

| Run | Last: return | Falls | Distance (m) | Best: return | Falls | Distance (m) |
|-----|---:|---:|---:|---:|---:|---:|
| SAC (ours), seed 0 | 5143 ± 1057 | 20% | 7.8 | 5693 ± 52 | 0% | 9.4 |
| SAC (ours), seed 1 | 5598 ± 108 | 0% | 8.2 | 5217 ± 1036 | 20% | 8.7 |
| SAC (ours), seed 2 | 4433 ± 1517 | 30% | 4.5 | 5450 ± 35 | 0% | 6.5 |
| SAC (ours), forward ×2 | 6226 ± 47 | 0% | 16.2 | 6264 ± 29 | 0% | 16.7 |
| SAC (SB3 reference) | 5020 ± 1183 | 20% | 7.3 | 5434 ± 642 | 10% | 8.7 |
| PPO (2M steps) | 2905 ± 1198 | 100% | 4.1 | 2201 ± 1241 | 95% | 3.2 |
