"""Fly a trained rsl_rl policy on either version of the position-tracking task and score it.

Phase 5 cross-check. A checkpoint trained on one backend is run on the PhysX task and on the
Newton task with the same seed, so the same start states and targets. If a policy scores the same
on both, the two environments behave alike for it and any gap between training runs comes from
training; if it scores differently, the environments differ.

Each environment runs one episode from reset with the deterministic (mean) action. The episode
is 50 policy steps; the script takes 49, stopping one short of the time-out reset, and records
the distance to the target at several steps, the summed reward and the crashes.

Run from the Isaac Lab checkout:

    uv run --extra isaacsim --with-editable ../arl-newton-port python \
        ../arl-newton-port/scripts/eval_policy.py --task <task id> --checkpoint <model_499.pt> \
        --out ../arl-newton-port/results/eval_<name>.json
"""

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Score a trained policy on the position-tracking task.")
parser.add_argument("--task", type=str, required=True)
parser.add_argument("--checkpoint", type=str, required=True, help="Path to an rsl_rl model_*.pt file.")
parser.add_argument("--out", type=str, required=True, help="Output .json path.")
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--seed", type=int, default=100, help="Environment seed; use the same one on both tasks.")
parser.add_argument("--sim_device", type=str, default="cuda:0")
parser.add_argument(
    "--newton_substeps", type=int, default=None, help="Override the Newton task's solver substeps (Newton only)."
)
add_launcher_args(parser)
args_cli = parser.parse_args()

"""Everything below runs after the arguments are parsed."""

import gymnasium as gym
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab_rl.entrypoints.backends.runner_rsl_rl import create_rsl_rl_runner
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry, parse_env_cfg

import arl_newton_port.tasks  # noqa: F401  registers the Newton task

REPORT_STEPS = (10, 20, 30, 40, 49)


def summary(x: torch.Tensor) -> dict[str, float]:
    """Mean, median, 95th percentile and maximum of a per-environment quantity."""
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
    if args_cli.newton_substeps is not None:
        env_cfg.sim.physics.num_substeps = args_cli.newton_substeps

    with launch_simulation(env_cfg, args_cli):
        env = RslRlVecEnvWrapper(gym.make(args_cli.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
        task = env.unwrapped
        runner = create_rsl_rl_runner(env, agent_cfg, inference=True)
        runner.load(args_cli.checkpoint, map_location=agent_cfg.device)
        policy = runner.get_inference_policy(device=task.device)
        command = task.command_manager.get_term("target_pose")

        steps = task.max_episode_length - 1
        assert steps == REPORT_STEPS[-1], f"episode is {task.max_episode_length} steps, expected 50"

        with torch.inference_mode():
            obs, _ = env.reset()
            start_error = command.metrics["position_error"].clone()
            total_reward = torch.zeros(task.num_envs, device=task.device)
            ended = torch.zeros(task.num_envs, dtype=torch.bool, device=task.device)
            errors = {}
            for k in range(1, steps + 1):
                obs, reward, dones, _ = env.step(policy(obs))
                total_reward += reward * ~ended
                ended |= dones.bool()
                if k in REPORT_STEPS:
                    errors[k] = command.metrics["position_error"].clone()

        keep = ~ended  # environments that flew the whole 49 steps without a reset
        result = {
            "task": args_cli.task,
            "checkpoint": args_cli.checkpoint,
            "physics": type(env_cfg.sim.physics).__name__,
            "newton_substeps": getattr(env_cfg.sim.physics, "num_substeps", None),
            "num_envs": task.num_envs,
            "seed": args_cli.seed,
            "policy_steps": steps,
            "step_dt_s": task.step_dt,
            "ended_early": int(ended.sum()),
            "start_position_error_m": summary(start_error),
            "position_error_m": {str(k): summary(v[keep]) for k, v in errors.items()},
            "reward_sum_49_steps": summary(total_reward[keep]),
        }
        # Write inside the launch context: closing Isaac Sim (Kit) ends the process, so nothing
        # after this block runs on the PhysX backend.
        text = json.dumps(result, indent=2)
        print("=== RESULT BEGIN ===")
        print(text)
        print("=== RESULT END ===")
        out = pathlib.Path(args_cli.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text)
        print(f"[EVAL] wrote {out}", flush=True)
        env.close()


if __name__ == "__main__":
    main()
