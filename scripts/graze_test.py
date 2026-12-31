"""Where does the drone start to touch a wall? A static sweep on a navigation task.

Trained navigation policies collide slightly less often on Newton than on PhysX. One candidate
cause is the effective collision size of the drone: a near miss on one backend could be a touch
on the other. This script measures that size directly, with no policy and no flight.

Every drone is placed at rest outside the back wall of its own arena, level, at a different
distance from the wall's outer face, in equal steps over the environments. One physics step is
taken and the contact force on every body is read. The largest distance that still gives a
force is where the drone's collision shapes reach the wall. Run it on the Newton task and on the
PhysX task with kinematic obstacles and compare the two distances.

The outside of the wall is used because there are no obstacles there. ``--yaw`` turns the drone
about the vertical axis to present a different part of it to the wall.

Run from the Isaac Lab checkout:

    uv run --extra isaacsim --with-editable ../arl-newton-port python \
        ../arl-newton-port/scripts/graze_test.py --task <task id> \
        --out ../arl-newton-port/results/graze_<name>.npz
"""

import argparse
import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Static sweep of the drone's distance to a wall.")
parser.add_argument("--task", type=str, required=True)
parser.add_argument("--out", type=str, required=True, help="Output .npz path.")
parser.add_argument("--num_envs", type=int, default=801)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--min_distance", type=float, default=0.05, help="Drone origin to wall face [m], nearest drone.")
parser.add_argument("--max_distance", type=float, default=0.45, help="Drone origin to wall face [m], farthest drone.")
parser.add_argument("--yaw", type=float, default=0.0, help="Yaw of the drone [deg].")
parser.add_argument("--physics_steps", type=int, default=3)
parser.add_argument("--sim_device", type=str, default="cuda:0")
add_launcher_args(parser)
args_cli = parser.parse_args()

"""Everything below runs after the arguments are parsed."""

import gymnasium as gym
import numpy as np
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.contrib.drone_arl.navigation.config.arl_robot_1.scenes.obstacle_scenes.obstacle_scene import (
    OBSTACLE_SCENE_CFG,
)
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

import arl_newton_port.tasks  # noqa: F401  registers the Newton and kinematic tasks

WALL = "back_wall"


def as_torch(x):
    """Return a torch tensor from a torch tensor or an Isaac Lab array wrapper."""
    return x.torch if hasattr(x, "torch") else x


def main():
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.sim_device, num_envs=args_cli.num_envs)
    env_cfg.seed = args_cli.seed

    # Outer face of the back wall in the frame of an environment, from the task's own placement
    # rule: centre = (ratio - 0.5) * arena size, raised by the ground offset.
    scene_cfg = OBSTACLE_SCENE_CFG
    wall = scene_cfg.wall_cfgs[WALL]
    assert tuple(wall.center_ratio_min) == tuple(wall.center_ratio_max), "the wall position is random"
    centre = [(r - 0.5) * s for r, s in zip(wall.center_ratio_min, scene_cfg.env_size)]
    centre[2] += scene_cfg.ground_offset
    assert min(wall.size) == wall.size[0] and centre[0] < 0.0, "expected a wall across x on the -x side"
    face_x = centre[0] - 0.5 * wall.size[0]

    with launch_simulation(env_cfg, args_cli):
        env = gym.make(args_cli.task, cfg=env_cfg).unwrapped
        robot = env.scene["robot"]
        contact = env.scene.sensors["contact_forces"]
        obstacles = env.scene["object_collection"]
        origins = env.scene.env_origins
        n = env.num_envs

        with torch.inference_mode():
            env.reset()

            # Check the wall is where the placement rule says, if the collection gives its names.
            names = getattr(obstacles, "body_names", None) or getattr(obstacles, "object_names", None)
            if names is not None and WALL in names:
                where = (as_torch(obstacles.data.object_link_pos_w)[:, names.index(WALL)] - origins).cpu().numpy()
                print(f"[GRAZE] {WALL} centre from the rule {np.round(centre, 4)}, in the scene {np.round(where[0], 4)}")
                print(f"[GRAZE] largest deviation over the environments {np.abs(where - np.array(centre)).max():.2e} m")

            distance = torch.linspace(args_cli.min_distance, args_cli.max_distance, n, device=env.device)

            # The default root pose is level; its quaternion shows where the scalar part is stored.
            pose = as_torch(robot.data.default_root_pose).clone()
            scalar_index = int(pose[0, 3:7].abs().argmax())
            half = 0.5 * math.radians(args_cli.yaw)
            quat = torch.zeros(4, device=env.device)
            quat[scalar_index] = math.cos(half)
            quat[3 if scalar_index == 0 else 2] = math.sin(half)  # the z component
            pose[:, 0] = origins[:, 0] + face_x - distance
            pose[:, 1] = origins[:, 1] + centre[1]
            pose[:, 2] = origins[:, 2] + centre[2]
            pose[:, 3:7] = quat
            robot.write_root_pose_to_sim_index(root_pose=pose)
            robot.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=env.device))

            forces, positions = [], []
            for _ in range(args_cli.physics_steps):
                env.scene.write_data_to_sim()
                env.sim.step(render=False)
                env.scene.update(dt=env.physics_dt)
                newest = as_torch(contact.data.net_normal_forces_w_history)[:, 0]  # (envs, bodies, 3)
                forces.append(newest.norm(dim=-1).cpu().numpy().copy())
                positions.append((as_torch(robot.data.root_pos_w) - origins).cpu().numpy().copy())

        forces = np.stack(forces)  # (steps, envs, bodies)
        distance = distance.cpu().numpy()
        body_names = list(contact.body_names or [])
        step_m = (args_cli.max_distance - args_cli.min_distance) / (n - 1)
        print(f"[GRAZE] {type(env_cfg.sim.physics).__name__}, yaw {args_cli.yaw:g} deg, {n} drones, {1000 * step_m:.3f} mm apart")
        print(f"[GRAZE] contact bodies {body_names}")
        first = forces[0].max(axis=1)  # largest force over the bodies after the first physics step
        for threshold in (0.0, 0.01, 1.0):
            touching = first > threshold
            if touching.any():
                reach = distance[touching].max()
                gaps = int((~touching[distance <= reach]).sum())
                print(
                    f"[GRAZE] force above {threshold:g} N up to {1000 * reach:.2f} mm from the wall face"
                    f" ({int(touching.sum())} drones, {gaps} nearer drones without it)"
                )
            else:
                print(f"[GRAZE] no drone has a force above {threshold:g} N")
        for b, name in enumerate(body_names):
            touching = forces[0][:, b] > 0.0
            reach = f"{1000 * distance[touching].max():.2f} mm" if touching.any() else "no contact"
            print(f"[GRAZE]   {name}: {reach}, largest force {forces[0][:, b].max():.2f} N")

        out = pathlib.Path(args_cli.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        # Write inside the launch context: closing Isaac Sim (Kit) ends the process.
        np.savez_compressed(out, distance=distance, forces=forces, pos=np.stack(positions), face_x=face_x)
        print(f"[GRAZE] wrote {out}", flush=True)
        env.close()


if __name__ == "__main__":
    main()
