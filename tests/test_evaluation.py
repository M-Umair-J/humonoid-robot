"""Tests for the evaluation side: wrappers, physics perturbations, baselines and determinism."""

import warnings

import numpy as np
import pytest

from src.evaluate import ENV_ID, evaluate
from src.robustness import MASS_DIMS, PERTURBATIONS, make_perturbed_env
from src.utils import make_env
from src.wrappers import (ActionNoise, ActionScale, NormalizeObservation, ObservationNoise,
                          RandomPush, perturb_physics)

warnings.filterwarnings("ignore", category=DeprecationWarning)


def rollout(env, steps=15, seed=3):
    """Observations and rewards under zero torques."""
    obs, _ = env.reset(seed=seed)
    out, rewards = [obs], []
    for _ in range(steps):
        obs, reward, *_ = env.step(np.zeros(17))
        out.append(obs)
        rewards.append(reward)
    return np.array(out), np.array(rewards)


def test_normalize_observation_matches_numpy_and_can_freeze():
    env = NormalizeObservation(make_env(ENV_ID, 0))
    raw, _ = rollout(make_env(ENV_ID, 0))
    rollout(env)
    np.testing.assert_allclose(env.rms.mean, raw.mean(axis=0), atol=1e-2, rtol=1e-3)
    env.training = False
    before = env.rms.mean.copy()
    normalized, _ = rollout(env)
    np.testing.assert_array_equal(env.rms.mean, before)
    assert np.abs(normalized).max() <= env.rms.clip


def test_observation_noise_is_seeded_and_does_not_touch_physics():
    clean, clean_rewards = rollout(make_env(ENV_ID, 0))
    scale = np.full(376, 2.0)
    a, rewards = rollout(ObservationNoise(make_env(ENV_ID, 0), 0.1, scale))
    b, _ = rollout(ObservationNoise(make_env(ENV_ID, 0), 0.1, scale))
    np.testing.assert_array_equal(a, b)
    np.testing.assert_allclose(rewards, clean_rewards)
    assert (a - clean).std() == pytest.approx(0.2, rel=0.05)


def test_action_wrappers_change_the_applied_torque_and_stay_in_bounds():
    env = ActionScale(make_env(ENV_ID, 0), 0.5)
    env.reset(seed=0)
    env.step(np.full(17, 0.4))
    np.testing.assert_allclose(env.unwrapped.data.ctrl, 0.2)

    env = ActionNoise(make_env(ENV_ID, 0), 1.0)
    env.reset(seed=0)
    env.step(np.zeros(17))
    ctrl = env.unwrapped.data.ctrl
    assert np.any(ctrl != 0) and np.all(np.abs(ctrl) <= 0.4 + 1e-6)


def test_push_is_horizontal_has_the_right_size_and_timing():
    env = RandomPush(make_env(ENV_ID, 0), force=100, interval=5, duration=2)
    env.reset(seed=0)
    sizes = []
    for _ in range(10):
        env.step(np.zeros(17))
        force = env.unwrapped.data.xfrc_applied[1, :3]
        assert force[2] == 0
        sizes.append(round(float(np.linalg.norm(force)), 6))
    assert sizes == [0] * 5 + [100, 100] + [0] * 3
    env.reset(seed=0)
    assert not env.unwrapped.data.xfrc_applied.any()


def test_perturb_physics_scales_the_model():
    base = make_env(ENV_ID, 0).unwrapped.model
    model = perturb_physics(make_env(ENV_ID, 0), mass=1.2, friction=0.5, gravity=1.1).unwrapped.model
    np.testing.assert_allclose(model.body_mass, 1.2 * base.body_mass)
    np.testing.assert_allclose(model.body_subtreemass, 1.2 * base.body_subtreemass)
    np.testing.assert_allclose(model.geom_friction[:, 0], 0.5 * base.geom_friction[:, 0])
    assert model.opt.gravity[2] == pytest.approx(1.1 * -9.81)


@pytest.mark.parametrize("kind", PERTURBATIONS)
def test_nominal_value_is_the_standard_environment(kind):
    nominal, values = PERTURBATIONS[kind]
    assert nominal in values
    expected, _ = rollout(make_env(ENV_ID, 0))
    actual, _ = rollout(make_perturbed_env(kind, nominal, np.ones(376)))
    np.testing.assert_array_equal(actual, expected)


def test_evaluation_is_deterministic_and_random_policy_falls():
    a, b = evaluate("random", episodes=3), evaluate("random", episodes=3)
    assert a.equals(b)
    assert (a["fell"] == 1).all() and (a["length"] < 100).all()
    parts = a[["reward_alive", "reward_linvel", "reward_quadctrl"]].sum(axis=1)
    np.testing.assert_allclose(parts, a["return"])


def test_mass_dims_are_the_body_masses():
    env = make_env(ENV_ID, 0)
    obs, _ = env.reset(seed=0)
    np.testing.assert_allclose(obs[MASS_DIMS], env.unwrapped.model.body_mass[1:])
