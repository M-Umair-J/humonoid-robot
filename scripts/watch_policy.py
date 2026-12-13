"""Watch a trained policy walk in the MuJoCo viewer, or record it to an MP4.

    # live 3D window (drag to rotate the camera, scroll to zoom, close the window to stop)
    .venv\\Scripts\\python.exe -m scripts.watch_policy results/sac_fwd2x_seed0/policies/best.pt

    # random actions, to compare with an untrained robot
    .venv\\Scripts\\python.exe -m scripts.watch_policy random

    # record an MP4 instead of opening a window (camera follows the robot)
    .venv\\Scripts\\python.exe -m scripts.watch_policy results/sac_default_seed1/policies/step_100000.pt --video videos/sac_100k.mp4

Works with every exported policy (.pt = our SAC, .zip = SB3 PPO / SAC). Runs on the CPU.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import gymnasium as gym
import numpy as np

warnings.filterwarnings("ignore", category=DeprecationWarning)


CONTROLS = """Viewer controls:
  left-drag   rotate the camera        right-drag  move the camera
  scroll      zoom                     Tab         switch camera (side camera, then body camera, then free; the free camera does not follow)
  Space       pause / resume           Right arrow one step while paused
  S / F       slower / faster          C           show contact forces
  H           hide the help overlay    Esc         QUIT
"""


def follow_torso(env: gym.Env, distance: float = 4.0, elevation: float = -15.0) -> None:
    """Make the camera follow the torso.

    Used for the live window: Gymnasium's Humanoid camera config sets ``trackbodyid`` but leaves
    the camera type as "free", so by default the camera stays put and the robot walks out of
    the picture. (Videos use the model's own "track" camera instead, because the off-screen
    renderer resets the camera type on every frame.)
    """
    import mujoco

    viewer = env.unwrapped.mujoco_renderer._get_viewer(env.unwrapped.render_mode)
    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    viewer.cam.trackbodyid = 1  # torso
    viewer.cam.distance = distance
    viewer.cam.elevation = elevation
    viewer.cam.azimuth = 90.0  # side view, robot walks left to right


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("policy", help="path to a .pt / .zip policy, or 'random'")
    p.add_argument("--env", default="Humanoid-v4")
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--video", help="write an MP4 here instead of opening a window")
    p.add_argument("--fps", type=int, default=None, help="video frame rate (default: real time)")
    args = p.parse_args()

    if args.policy == "random":
        policy = None
    else:
        from src.policies import load_any_policy

        policy = load_any_policy(args.policy, device="cpu")

    if args.video:
        # the model's "track" camera follows the centre of mass from the side
        env = gym.make(args.env, render_mode="rgb_array", camera_name="track", width=640, height=480)
    else:
        env = gym.make(args.env, render_mode="human")
    env.action_space.seed(args.seed)
    if not args.video:
        print(CONTROLS)
    frames: list[np.ndarray] = []

    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + ep)
        if not args.video and ep == 0:
            follow_torso(env)  # once only, so the user's own camera changes are kept
        x0 = float(env.unwrapped.data.qpos[0])
        ret, steps, done = 0.0, 0, False
        while not done:
            action = env.action_space.sample() if policy is None else policy(obs)
            obs, reward, terminated, truncated, _ = env.step(action)
            ret += reward
            steps += 1
            done = terminated or truncated
            if args.video:
                frames.append(env.render())
        dist = float(env.unwrapped.data.qpos[0]) - x0
        how = "fell" if terminated else "time limit"
        print(f"episode {ep + 1}: return {ret:7.0f} | {steps:4d} steps ({how}) | {dist:5.1f} m forward")

    if args.video:
        import imageio.v2 as imageio

        fps = args.fps or env.metadata.get("render_fps", 30)
        out = Path(args.video)
        out.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(out, frames, fps=fps, macro_block_size=1)
        print(f"saved {out} ({len(frames)} frames, {fps} fps)")
    env.close()


if __name__ == "__main__":
    main()
