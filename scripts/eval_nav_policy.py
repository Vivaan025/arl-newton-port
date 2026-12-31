"""Fly a trained rsl_rl policy on a navigation task and score it.

The navigation counterpart of ``eval_policy.py``. A checkpoint is flown on the Newton task and on
the PhysX task with kinematic obstacles, with the same seed, so the same start states, targets
and obstacle layouts. If a policy collides and arrives at the same rates on both, the two
environments behave alike for it. This needs no training, so it takes minutes.

Each environment runs one episode from reset with the deterministic (mean) action. The episode is
100 policy steps; the script takes 99, stopping one short of the time-out reset, so every episode
that ends early ended in a collision. The obstacle curriculum is pinned to one level, so every
environment has the same number of obstacles on both backends.

An environment counts as arrived when it flew all 99 steps and finished within 1.5 m of the
target, which is the success test the task's own curriculum uses.

Run from the Isaac Lab checkout:

    uv run --extra isaacsim --with-editable ../arl-newton-port python \
        ../arl-newton-port/scripts/eval_nav_policy.py --task <task id> \
        --checkpoint <model_1499.pt> --out ../arl-newton-port/results/navpol_<name>.json
"""

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Score a trained policy on a navigation task.")
parser.add_argument("--task", type=str, required=True)
parser.add_argument("--checkpoint", type=str, required=True, help="Path to an rsl_rl model_*.pt file.")
parser.add_argument("--out", type=str, required=True, help="Output .json path.")
parser.add_argument("--num_envs", type=int, default=1024)
parser.add_argument("--seed", type=int, default=100, help="Environment seed; use the same one on both tasks.")
parser.add_argument("--level", type=int, default=5, help="Obstacle curriculum level held for the run (0 to 9).")
parser.add_argument("--sim_device", type=str, default="cuda:0")
parser.add_argument(
    "--trace", type=str, default=None, help="Optional .npz path for the per-step drone position and contact force."
)
add_launcher_args(parser)
args_cli = parser.parse_args()

"""Everything below runs after the arguments are parsed."""

import gymnasium as gym
import numpy as np
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab_rl.entrypoints.backends.runner_rsl_rl import create_rsl_rl_runner
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab_tasks.contrib.drone_arl.mdp.curriculums import get_obstacle_curriculum_term
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry, parse_env_cfg

import arl_newton_port.tasks  # noqa: F401  registers the Newton and kinematic tasks

EPISODE_STEPS = 100
ARRIVAL_RADIUS_M = 1.5


def as_torch(x):
    """Return a torch tensor from a torch tensor or an Isaac Lab array wrapper."""
    return x.torch if hasattr(x, "torch") else x


def summary(x: torch.Tensor) -> dict[str, float] | None:
    """Mean, median, 95th percentile and maximum of a per-environment quantity."""
    if x.numel() == 0:
        return None
    x = x.float()
    return {
        "mean": x.mean().item(),
        "median": x.median().item(),
        "p95": torch.quantile(x, 0.95).item(),
        "max": x.max().item(),
    }


def main():
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.sim_device, num_envs=args_cli.num_envs)
    agent_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")
    env_cfg.seed = args_cli.seed
    agent_cfg.device = args_cli.sim_device

    with launch_simulation(env_cfg, args_cli):
        env = RslRlVecEnvWrapper(gym.make(args_cli.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
        task = env.unwrapped
        runner = create_rsl_rl_runner(env, agent_cfg, inference=True)
        runner.load(args_cli.checkpoint, map_location=agent_cfg.device)
        policy = runner.get_inference_policy(device=task.device)
        robot = task.scene["robot"]

        assert task.max_episode_length == EPISODE_STEPS, f"episode is {task.max_episode_length} steps, expected 100"
        steps = EPISODE_STEPS - 1

        # Hold the obstacle curriculum at one level. The curriculum runs first in every reset and
        # the obstacle placement reads it straight after, so the level is put back in between.
        curriculum = get_obstacle_curriculum_term(task)
        assert curriculum is not None, "the task has no obstacle curriculum term"
        assert curriculum.min_difficulty <= args_cli.level < curriculum.max_difficulty, "level out of range"
        compute_curriculum = task.curriculum_manager.compute

        def compute_and_pin(*args, **kwargs):
            result = compute_curriculum(*args, **kwargs)
            curriculum.difficulty_levels[:] = args_cli.level
            return result

        task.curriculum_manager.compute = compute_and_pin

        # A collided drone is reset inside step(), so its position and contact force at the moment
        # of the collision check are gone when step() returns. Record them at the check: the drone
        # position and the largest contact force over the bodies and the sensor history.
        contact = task.scene.sensors["contact_forces"]
        trace = {"pos": [], "contact": []}
        compute_terminations = task.termination_manager.compute

        def compute_and_record():
            result = compute_terminations()
            if args_cli.trace is not None:
                forces = as_torch(contact.data.net_normal_forces_w_history)
                trace["contact"].append(forces.norm(dim=-1).flatten(1).max(dim=1).values.cpu().numpy().copy())
                trace["pos"].append((as_torch(robot.data.root_pos_w) - task.scene.env_origins).cpu().numpy().copy())
            return result

        task.termination_manager.compute = compute_and_record

        def distance_to_target() -> torch.Tensor:
            target = task.command_manager.get_command("target_pose")[:, :3]
            position = as_torch(robot.data.root_pos_w) - task.scene.env_origins
            return torch.linalg.norm(target - position, dim=1)

        with torch.inference_mode():
            obs, _ = env.reset()
            trace["pos"].clear(), trace["contact"].clear()  # keep only the checks made by the steps below
            start_distance = distance_to_target().clone()
            total_reward = torch.zeros(task.num_envs, device=task.device)
            ended = torch.zeros(task.num_envs, dtype=torch.bool, device=task.device)
            end_step = torch.full((task.num_envs,), steps + 1, dtype=torch.long, device=task.device)
            min_distance = start_distance.clone()
            for k in range(1, steps + 1):
                obs, reward, dones, _ = env.step(policy(obs))
                total_reward += reward * ~ended
                first = dones.bool() & ~ended
                end_step[first] = k
                ended |= dones.bool()
                # A collided environment has been reset by now, so its distance is not updated.
                distance = distance_to_target()
                min_distance = torch.where(ended, min_distance, torch.minimum(min_distance, distance))
            final_distance = distance_to_target().clone()

        flew = ~ended  # environments that flew all 99 steps without a collision
        arrived = flew & (final_distance < ARRIVAL_RADIUS_M)
        result = {
            "task": args_cli.task,
            "checkpoint": args_cli.checkpoint,
            "physics": type(env_cfg.sim.physics).__name__,
            "num_envs": task.num_envs,
            "seed": args_cli.seed,
            "curriculum_level": args_cli.level,
            "policy_steps": steps,
            "step_dt_s": task.step_dt,
            "collided_fraction": ended.float().mean().item(),
            "arrived_fraction": arrived.float().mean().item(),
            "flew_but_not_arrived_fraction": (flew & ~arrived).float().mean().item(),
            "start_distance_m": summary(start_distance),
            "final_distance_m_no_collision": summary(final_distance[flew]),
            "collision_step": summary(end_step[ended]),
            "reward_sum": summary(total_reward),
            # Per environment, for pairing the two backends: 100 means no collision.
            "per_env_end_step": end_step.tolist(),
            "per_env_arrived": arrived.long().tolist(),
            "per_env_min_distance_m": [round(v, 4) for v in min_distance.tolist()],
        }
        # Write inside the launch context: closing Isaac Sim (Kit) ends the process, so nothing
        # after this block runs on the PhysX backend.
        text = json.dumps(result)
        short = {k: v for k, v in result.items() if not k.startswith("per_env")}
        print("=== RESULT BEGIN ===")
        print(json.dumps(short, indent=2))
        print("=== RESULT END ===")
        out = pathlib.Path(args_cli.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text)
        print(f"[NAVPOL] wrote {out}", flush=True)
        if args_cli.trace is not None:
            # Row k - 1 is the collision check of policy step k; valid for a drone up to its end step.
            np.savez_compressed(
                args_cli.trace,
                pos=np.stack(trace["pos"]),
                contact=np.stack(trace["contact"]),
                end_step=end_step.cpu().numpy(),
            )
            print(f"[NAVPOL] wrote {args_cli.trace}", flush=True)
        env.close()


if __name__ == "__main__":
    main()
