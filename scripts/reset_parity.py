"""Reset parity for the position-tracking task: the same actions over several episodes.

The other parity scripts start from a fresh simulation and stop before the first reset, and the
policy cross-check flies one episode. Training resets every drone many times. This script drives
either task with one fixed sequence of random actions for more than three episodes and logs the
drone state, the thrust each motor applies and the reward after every step, so that the state
straight after a reset and the flight that follows can be compared between the backends with
``reset_compare.py``.

The actions come from a seeded generator on the CPU, so they are the same on both backends.

Run from the Isaac Lab checkout:

    uv run --extra isaacsim --with-editable ../arl-newton-port python \
        ../arl-newton-port/scripts/reset_parity.py --task <task id> \
        --out ../arl-newton-port/results/reset_<name>.npz
"""

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Fixed random actions over several episodes of the position task.")
parser.add_argument("--task", type=str, required=True)
parser.add_argument("--out", type=str, required=True, help="Output .npz path.")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--seed", type=int, default=100, help="Environment seed; use the same one on both tasks.")
parser.add_argument("--steps", type=int, default=170, help="Policy steps; an episode is 50.")
parser.add_argument("--action_scale", type=float, default=0.3, help="Actions are uniform in +/- this value.")
parser.add_argument("--sim_device", type=str, default="cuda:0")
add_launcher_args(parser)
args_cli = parser.parse_args()

"""Everything below runs after the arguments are parsed."""

import gymnasium as gym
import numpy as np
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

import arl_newton_port.tasks  # noqa: F401  registers the Newton task


def as_torch(x):
    """Return a torch tensor from a torch tensor or an Isaac Lab array wrapper."""
    return x.torch if hasattr(x, "torch") else x


def main():
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.sim_device, num_envs=args_cli.num_envs)
    env_cfg.seed = args_cli.seed

    with launch_simulation(env_cfg, args_cli):
        env = gym.make(args_cli.task, cfg=env_cfg).unwrapped
        robot = env.scene["robot"]
        origins = env.scene.env_origins
        num_actions = env.action_manager.total_action_dim

        generator = torch.Generator(device="cpu").manual_seed(1234)
        actions = torch.rand(args_cli.steps, env.num_envs, num_actions, generator=generator) * 2.0 - 1.0
        actions = (actions * args_cli.action_scale).to(env.device)

        def state():
            data = robot.data
            return {
                "pos": as_torch(data.root_pos_w) - origins,
                "quat": as_torch(data.root_quat_w),
                "lin_vel_w": as_torch(data.root_lin_vel_w),
                "ang_vel_b": as_torch(data.root_ang_vel_b),
                "applied_thrust": as_torch(data.applied_thrust),
            }

        log = {k: [] for k in ("pos", "quat", "lin_vel_w", "ang_vel_b", "applied_thrust", "obs", "reward", "done")}

        def record(obs, reward, done):
            for key, value in state().items():
                log[key].append(value.detach().cpu().numpy().copy())
            log["obs"].append(obs["policy"].detach().cpu().numpy().copy())
            log["reward"].append(reward.detach().cpu().numpy().copy())
            log["done"].append(done.detach().cpu().numpy().copy())

        with torch.inference_mode():
            obs, _ = env.reset()
            zeros = torch.zeros(env.num_envs, device=env.device)
            record(obs, zeros, zeros.bool())  # row 0 is the state after the first reset
            for k in range(args_cli.steps):
                obs, reward, terminated, truncated, _ = env.step(actions[k])
                # A drone that ended its episode in this step has been reset: its row is the
                # state straight after the reset, before any physics step.
                record(obs, reward, terminated | truncated)

        out = pathlib.Path(args_cli.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        # Write inside the launch context: closing Isaac Sim (Kit) ends the process.
        np.savez_compressed(out, actions=actions.cpu().numpy(), **{k: np.stack(v) for k, v in log.items()})
        resets = int(np.stack(log["done"]).sum())
        print(
            f"[RESET] {type(env_cfg.sim.physics).__name__}: {args_cli.steps} steps, {env.num_envs} drones, {resets} resets"
        )
        print(f"[RESET] wrote {out}", flush=True)
        env.close()


if __name__ == "__main__":
    main()
