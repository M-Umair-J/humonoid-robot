"""Measure where SAC training time goes on this machine (env step, acting, buffer, update).

    .venv\\Scripts\\python.exe -m scripts.benchmark_speed --device cuda
    .venv\\Scripts\\python.exe -m scripts.benchmark_speed --device cpu
"""

import argparse
import time

import numpy as np
import torch

from src.sac import ReplayBuffer, SACAgent
from src.utils import get_device, load_config, make_env


def timed(fn, n, sync):
    fn()
    if sync:
        torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    if sync:
        torch.cuda.synchronize()
    return (time.perf_counter() - t) / n * 1000  # ms per call


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="auto")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--n", type=int, default=500)
    p.add_argument("--graphs", action="store_true", help="use CUDA graphs")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    cfg = load_config("configs/sac_default.yaml", [f"device={a.device}", f"buffer_device={a.device}",
                                                   f"cuda_graphs={a.graphs}"])
    dev = get_device(a.device)
    sync = dev.type == "cuda"
    env = make_env(cfg["env_id"], 0)
    od, ad = env.observation_space.shape[0], env.action_space.shape[0]
    agent = SACAgent(od, ad, env.action_space.low, env.action_space.high, cfg, dev)
    buf = ReplayBuffer(od, ad, 20000, dev)
    obs, _ = env.reset(seed=0)
    for _ in range(5000):
        act = env.action_space.sample()
        nxt, r, te, tr, _ = env.step(act)
        buf.add(obs, act, r, nxt, te, tr)
        obs = env.reset()[0] if (te or tr) else nxt

    agent.capture_graphs(buf, 256)

    def env_step():
        nonlocal obs
        o, _, te, tr, _ = env.step(env.action_space.sample())
        obs = env.reset()[0] if (te or tr) else o

    res = {
        "env.step": timed(env_step, a.n, False),
        "agent.act": timed(lambda: agent.act(obs), a.n, sync),
        "buffer.add": timed(lambda: buf.add(obs, np.zeros(ad), 0.0, obs, False, False), a.n, sync),
        "update (sample+learn)": timed(lambda: agent.learn(buf, 256), a.n, sync),
    }
    total = sum(res.values())
    print(f"device={dev} threads={a.threads} cuda_graphs={agent.cuda_graphs}")
    for k, v in res.items():
        print(f"  {k:<24s} {v:7.3f} ms")
    print(f"  => about {1000 / total:.0f} steps/s for one run")


if __name__ == "__main__":
    main()
