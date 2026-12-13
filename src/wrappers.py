"""Environment wrappers: observation normalization and test-time perturbations.

``NormalizeObservation``   running mean/std normalization as a wrapper
``ObservationNoise``       Gaussian sensor noise
``ActionNoise``            Gaussian noise on the torques
``ActionScale``            weaker (or stronger) motors
``RandomPush``             short random horizontal shoves on the torso
``perturb_physics``        (function) change body mass, friction and gravity in place

The perturbations are used by ``src/robustness.py``. They change what the *policy* experiences and
never the reward formula, so returns stay comparable with the unperturbed environment. Every
wrapper has its own random generator, seeded from the ``seed`` given to ``reset``: the same
episode seed always gives the same noise and the same pushes, for every policy.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np

from src.sac.normalizer import RunningMeanStd

TORSO_BODY = 1  # index of the torso in humanoid.xml (0 is the world)


class NormalizeObservation(gym.ObservationWrapper):
    """Scale every observation dimension to about zero mean and unit variance.

    It reuses the ``RunningMeanStd`` of our SAC, so wrapper and agent share one formula. Set
    ``training = False`` (or pass ``rms`` with ``training=False``) to freeze the statistics
    for evaluation.

    The trained policies in ``results/`` already contain their own statistics
    (``load_any_policy`` applies them) and must get raw observations. Do not combine the two.
    """

    def __init__(self, env: gym.Env, rms: RunningMeanStd | None = None, training: bool = True):
        super().__init__(env)
        shape = env.observation_space.shape
        self.rms = rms if rms is not None else RunningMeanStd(shape)
        self.training = training
        self.observation_space = gym.spaces.Box(-self.rms.clip, self.rms.clip, shape, np.float64)

    def observation(self, obs: np.ndarray) -> np.ndarray:
        if self.training:
            self.rms.update(obs)
        return self.rms.normalize_np(obs)


class _SeededWrapper(gym.Wrapper):
    """Base class: a private random generator that is re-seeded whenever ``reset`` gets a seed."""

    stream = 0  # different per subclass, so stacked wrappers draw independent numbers

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self.rng = np.random.default_rng([self.stream, 0])

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self.rng = np.random.default_rng([self.stream, seed])
        return self.env.reset(seed=seed, options=options)


class ObservationNoise(_SeededWrapper):
    """Add Gaussian noise with standard deviation ``sigma * scale`` to every observation.

    Humanoid's observations mix very different scales (joint angles ~0.1, contact forces up to
    ~1000), so one absolute noise level would be huge for some sensors and invisible for others.
    ``scale`` (one value per dimension) makes ``sigma`` relative: 0.1 means "10% of the normal
    variation of that sensor". With ``scale=None`` the noise is absolute.
    """

    stream = 1

    def __init__(self, env: gym.Env, sigma: float, scale: np.ndarray | None = None):
        super().__init__(env)
        self.sigma = float(sigma)
        self.scale = 1.0 if scale is None else np.asarray(scale)

    def _noisy(self, obs: np.ndarray) -> np.ndarray:
        return obs + self.sigma * self.scale * self.rng.standard_normal(obs.shape)

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        return self._noisy(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self._noisy(obs), reward, terminated, truncated, info


class ActionNoise(_SeededWrapper):
    """Add Gaussian noise to the action. ``sigma`` is a fraction of the torque limit (0.4)."""

    stream = 2

    def __init__(self, env: gym.Env, sigma: float):
        super().__init__(env)
        self.sigma = float(sigma)

    def step(self, action):
        space = self.env.action_space
        noise = self.sigma * space.high * self.rng.standard_normal(space.shape)
        return self.env.step(np.clip(action + noise, space.low, space.high))


class ActionScale(gym.ActionWrapper):
    """Multiply every torque by ``factor`` (0.8 = motors with 80% of their strength)."""

    def __init__(self, env: gym.Env, factor: float):
        super().__init__(env)
        self.factor = float(factor)

    def action(self, action: np.ndarray) -> np.ndarray:
        space = self.env.action_space
        return np.clip(np.asarray(action) * self.factor, space.low, space.high)


class RandomPush(_SeededWrapper):
    """Push the torso with a constant horizontal force in a random direction.

    Every ``interval`` steps a force of ``force`` newtons acts for ``duration`` steps. The
    defaults push every 3 s for 0.15 s (one step is 0.015 s). On the 42 kg humanoid, 100 N for
    0.15 s is an impulse of 15 N·s, i.e. a velocity change of about 0.36 m/s.
    """

    stream = 3

    def __init__(self, env: gym.Env, force: float, interval: int = 200, duration: int = 10):
        super().__init__(env)
        self.force, self.interval, self.duration = float(force), int(interval), int(duration)
        self.t = 0
        self._push = np.zeros(3)

    def reset(self, **kwargs):
        self.t = 0
        self.env.unwrapped.data.xfrc_applied[TORSO_BODY, :3] = 0.0
        return super().reset(**kwargs)

    def step(self, action):
        phase = self.t % self.interval
        if self.t >= self.interval and phase == 0:
            angle = self.rng.uniform(0.0, 2.0 * np.pi)
            self._push = self.force * np.array([np.cos(angle), np.sin(angle), 0.0])
        pushing = self.t >= self.interval and phase < self.duration
        self.env.unwrapped.data.xfrc_applied[TORSO_BODY, :3] = self._push if pushing else 0.0
        self.t += 1
        return self.env.step(action)


def perturb_physics(env: gym.Env, mass: float = 1.0, friction: float = 1.0,
                    gravity: float = 1.0) -> gym.Env:
    """Multiply body masses (with inertias), sliding friction and gravity. Returns the same env.

    Call it once, right after creating the environment: the factors multiply the current values.
    """
    model = env.unwrapped.model
    model.body_mass[:] *= mass
    model.body_inertia[:] *= mass  # same shape, higher density: inertia grows with the mass
    model.geom_friction[:, 0] *= friction
    model.opt.gravity[2] *= gravity
    if mass != 1.0:
        # Recompute the constants MuJoCo derives from the masses (e.g. total subtree mass).
        # mj_setConst overwrites the simulation state, so reset the environment before stepping.
        import mujoco

        mujoco.mj_setConst(model, env.unwrapped.data)
    return env
