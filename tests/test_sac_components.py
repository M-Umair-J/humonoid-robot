"""Quick correctness checks for the SAC building blocks.

Run from the project root:   python -m tests.test_sac_components
(also works with pytest).  Takes a few seconds on CPU.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from src.sac.networks import Actor
from src.sac.normalizer import RunningMeanStd
from src.sac.replay_buffer import ReplayBuffer


def test_replay_buffer_next_obs():
    """next_obs returned by the shared-storage buffer must equal the real next observation."""
    rng = np.random.default_rng(0)
    cap, obs_dim = 50, 3
    buf = ReplayBuffer(obs_dim, 2, cap, torch.device("cpu"), extra_slots=20)
    truth = {}  # slot -> (obs, next_obs, terminated)
    obs = rng.normal(size=obs_dim)
    for t in range(170):  # wraps around the ring several times
        nxt = rng.normal(size=obs_dim)
        terminated = rng.random() < 0.05
        truncated = (not terminated) and rng.random() < 0.05
        buf.add(obs, np.zeros(2), 1.0, nxt, terminated, truncated)
        truth[(buf.ptr - 1) % cap] = (obs.copy(), nxt.copy(), terminated)
        obs = rng.normal(size=obs_dim) if (terminated or truncated) else nxt
    o, _, _, no, d = buf.sample(4000)
    for k in range(o.shape[0]):
        slot = next(s for s, (to, _, _) in truth.items() if np.allclose(to, o[k].numpy(), atol=1e-6))
        t_obs, t_next, t_term = truth[slot]
        assert bool(d[k]) == t_term
        if not t_term:  # next obs of terminal transitions is masked out, so it is not checked
            assert np.allclose(no[k].numpy(), t_next, atol=1e-6), "wrong next observation"


def test_replay_buffer_excludes_open_transition():
    buf = ReplayBuffer(2, 1, 10, torch.device("cpu"))
    buf.add(np.ones(2), np.zeros(1), 0.0, 2 * np.ones(2), False, False)
    try:
        buf.sample(1)
        raise AssertionError("should not sample a transition whose next obs is unknown")
    except RuntimeError:
        pass


def test_actor_log_prob_matches_change_of_variables():
    """Squashed-Gaussian log-prob vs a direct numerical formula."""
    torch.manual_seed(0)
    actor = Actor(5, 3, [32, 32], [-0.4] * 3, [0.4] * 3)
    obs = torch.randn(1000, 5)
    action, logp = actor.sample(obs)
    assert action.abs().max() <= 0.4 + 1e-6
    mean, log_std = actor(obs)
    y = (action / 0.4).clamp(-1 + 1e-6, 1 - 1e-6)
    u = torch.atanh(y)
    normal = torch.distributions.Normal(mean, log_std.exp())
    direct = (normal.log_prob(u) - torch.log(0.4 * (1 - y.pow(2)))).sum(-1)
    ok = (direct - logp).abs() < 1e-2
    assert ok.float().mean() > 0.99, "log-prob correction is wrong"


def test_running_mean_std():
    rng = np.random.default_rng(1)
    data = rng.normal(loc=3.0, scale=2.0, size=(5000, 4))
    rms = RunningMeanStd(4)
    for chunk in np.array_split(data, 37):
        rms.update(chunk)
    assert np.allclose(rms.mean, data.mean(0), atol=1e-3)
    assert np.allclose(rms.var, data.var(0), rtol=1e-2)
    z = rms.normalize(torch.as_tensor(data, dtype=torch.float32))
    assert abs(float(z.mean())) < 1e-2 and math.isclose(float(z.std()), 1.0, rel_tol=2e-2)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
