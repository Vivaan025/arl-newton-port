"""Phase 6 parity rollout for the navigation task: scripted actions, no policy.

Runs one registered navigation task with a fixed seed and the same action in every environment
at every step, and logs the drone state, the collision terminations, the obstacle layout and a
few depth images. Run it once per task and difference the logs with ``nav_compare.py``.

The default action (1, 0, 0) commands 2 m/s straight ahead, so drones fly from the start zone
into the obstacle field and the walls: the run exercises the velocity controller, the depth
camera and the collision termination together.

An environment's log is comparable between backends until its first reset on either one.

Run from the Isaac Lab checkout:

    uv run --extra isaacsim --with-editable ../arl-newton-port python \
        ../arl-newton-port/scripts/nav_parity.py --task <task id> \
        --out ../arl-newton-port/results/nav_<name>.npz
"""

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Scripted-action rollout of an ARL navigation task.")
parser.add_argument("--task", type=str, required=True)
parser.add_argument("--out", type=str, required=True, help="Output .npz path.")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--steps", type=int, default=99, help="Policy steps of 0.1 s; the episode is 100.")
parser.add_argument("--action", type=str, default="1,0,0", help="Speed, inclination, yaw rate, each in [-1, 1].")
parser.add_argument("--depth_envs", type=int, default=4, help="Number of environments whose depth image is saved.")
parser.add_argument("--depth_steps", type=str, default="1,5,10,15,20,30", help="Steps at which depth is saved.")
parser.add_argument("--sim_device", type=str, default="cuda:0")
add_launcher_args(parser)
args_cli = parser.parse_args()

"""Everything below runs after the arguments are parsed."""

import gymnasium as gym
import numpy as np
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

import arl_newton_port.tasks  # noqa: F401  registers the Newton and kinematic tasks


def as_torch(x):
    """Return a torch tensor from a torch tensor or an Isaac Lab array wrapper."""
    return x.torch if hasattr(x, "torch") else x


def main():
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.sim_device, num_envs=args_cli.num_envs)
    env_cfg.seed = args_cli.seed
    depth_steps = [int(s) for s in args_cli.depth_steps.split(",")]
    action_values = [float(a) for a in args_cli.action.split(",")]

    with launch_simulation(env_cfg, args_cli):
        env = gym.make(args_cli.task, cfg=env_cfg).unwrapped
        scene = env.scene
        robot = scene["robot"]
        obstacles = scene["object_collection"]
        camera = scene.sensors["depth_camera"]
        contact = scene.sensors["contact_forces"]
        origins = scene.env_origins
        n_depth = min(args_cli.depth_envs, env.num_envs)

        def state():
            return (
                (as_torch(robot.data.root_pos_w) - origins).cpu().numpy().copy(),
                as_torch(robot.data.root_quat_w).cpu().numpy().copy(),
                as_torch(robot.data.root_lin_vel_w).cpu().numpy().copy(),
                as_torch(robot.data.root_ang_vel_b).cpu().numpy().copy(),
            )

        action = torch.tensor(action_values, device=env.device).repeat(env.num_envs, 1)
        keys = ("pos", "quat", "lin_vel_w", "ang_vel_b", "collision", "time_out", "contact_max", "reward")
        log = {k: [] for k in keys + ("contact_at_check", "pos_at_check")}
        depth = {}

        # The environment resets a collided drone inside step(), which also clears its contact
        # history, so what the collision check saw is gone by the time step() returns. Record
        # it at the moment of the check: the largest contact force over the bodies for each of
        # the 10 physics steps in the history (index 0 is the newest), and the drone position.
        at_check = {}
        compute_terminations = env.termination_manager.compute

        def compute_and_record():
            result = compute_terminations()
            forces = as_torch(contact.data.net_normal_forces_w_history)
            at_check["contact"] = forces.norm(dim=-1).max(dim=2).values.cpu().numpy().copy()
            at_check["pos"] = (as_torch(robot.data.root_pos_w) - origins).cpu().numpy().copy()
            return result

        env.termination_manager.compute = compute_and_record

        with torch.inference_mode():
            env.reset()
            obstacle_pos = (as_torch(obstacles.data.object_link_pos_w) - origins.unsqueeze(1)).cpu().numpy().copy()
            target = env.command_manager.get_command("target_pose").cpu().numpy().copy()
            for key, value in zip(("pos", "quat", "lin_vel_w", "ang_vel_b"), state()):
                log[key].append(value)  # row 0 is the state after reset

            for k in range(1, args_cli.steps + 1):
                _, reward, terminated, truncated, _ = env.step(action)
                for key, value in zip(("pos", "quat", "lin_vel_w", "ang_vel_b"), state()):
                    log[key].append(value)
                log["collision"].append(terminated.cpu().numpy().copy())
                log["time_out"].append(truncated.cpu().numpy().copy())
                log["reward"].append(reward.cpu().numpy().copy())
                history = as_torch(contact.data.net_forces_w_history)
                log["contact_max"].append(history.norm(dim=-1).flatten(1).max(dim=1).values.cpu().numpy().copy())
                log["contact_at_check"].append(at_check["contact"])
                log["pos_at_check"].append(at_check["pos"])
                if k in depth_steps:
                    image = as_torch(camera.data.output["distance_to_image_plane"])[:n_depth, ..., 0]
                    depth[k] = image.float().cpu().numpy().copy()

        data = {key: np.stack(value) for key, value in log.items()}
        for k, image in depth.items():
            data[f"depth_{k:03d}"] = image
        data.update(
            {
                "obstacle_pos": obstacle_pos,
                "target": target,
                "meta_task": np.array(args_cli.task),
                "meta_physics": np.array(type(env_cfg.sim.physics).__name__),
                "meta_num_envs": np.array(env.num_envs),
                "meta_seed": np.array(args_cli.seed),
                "meta_action": np.array(action_values),
                "meta_step_dt": np.array(env.step_dt),
                "meta_depth_steps": np.array(sorted(depth)),
                "meta_obstacle_names": np.array(
                    list(obstacles.object_names if hasattr(obstacles, "object_names") else obstacles.body_names)
                ),
            }
        )
        out = pathlib.Path(args_cli.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, **data)

        collided = data["collision"].any(axis=0)
        first = np.where(collided, data["collision"].argmax(axis=0) + 1, -1)
        print(f"[NAV] task {args_cli.task}, physics {type(env_cfg.sim.physics).__name__}, {env.num_envs} envs")
        print(f"[NAV] first collision step per env (-1 = none): {first.tolist()}")
        for e in np.flatnonzero(collided):
            k = int(first[e])
            forces = data["contact_at_check"][k - 1, e]
            previous = data["contact_at_check"][k - 2, e].max() if k > 1 else 0.0
            print(
                f"[NAV] env {e}: collision at step {k}, pos {data['pos_at_check'][k - 1, e].round(4).tolist()},"
                f" force per physics step newest first {forces.round(2).tolist()} N,"
                f" largest force at the previous check {previous:.3f} N"
            )
        print(f"[NAV] wrote {out}", flush=True)
        env.close()


if __name__ == "__main__":
    main()
