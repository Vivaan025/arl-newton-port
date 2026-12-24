"""Phase 6, step 1: what of the stock navigation task builds and runs on Newton.

Builds Isaac Lab's ``FloatingObstacleEnvCfg`` (the config behind
``IsaacContrib-Navigation-3DObstacles-ARL-Robot-1``) with a handful of environments, steps it
with zero actions, and reports what it finds. Nothing is ported here: on Newton the only changes
are the three the position-tracking port needed (asset class, physics config, material).

``--drop`` removes parts of the task so that one failing part does not hide the others:

    camera     the depth ray-caster camera and the depth-latent observation
    contact    the contact sensor and the collision termination
    obstacles  the obstacle collection, its reset event and curriculum (also drops the camera,
               whose ray targets are the obstacles)

Each run is one process and writes one JSON file, including the traceback if it failed. With
``--backend physx`` the stock task runs unchanged, as the reference.

Run from the Isaac Lab checkout:

    uv run --extra isaacsim python ../arl-newton-port/scripts/phase6_inspect.py \
        --backend newton --drop camera,contact --out ../arl-newton-port/results/p6_x.json
"""

import argparse
import json
import pathlib
import sys
import time
import traceback

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Inspect the stock ARL navigation task on Newton or PhysX.")
parser.add_argument("--backend", choices=["newton", "physx"], required=True)
parser.add_argument("--drop", type=str, default="", help="Comma-separated: camera, contact, obstacles.")
parser.add_argument("--out", type=str, required=True, help="Output .json path.")
parser.add_argument("--num_envs", type=int, default=2)
parser.add_argument("--steps", type=int, default=30, help="Policy steps (0.1 s each) with zero actions.")
parser.add_argument("--sim_device", type=str, default="cuda:0")
parser.add_argument("--newton_substeps", type=int, default=4)
parser.add_argument(
    "--kinematic_obstacles",
    action="store_true",
    help="Spawn walls and obstacles as kinematic bodies instead of the stock PhysX-held dynamic ones.",
)
add_launcher_args(parser)
args_cli = parser.parse_args()

DROP = {d.strip() for d in args_cli.drop.split(",") if d.strip()}
assert DROP <= {"camera", "contact", "obstacles"}, f"unknown --drop entries: {DROP}"
if "obstacles" in DROP:
    DROP.add("camera")

RESULT = {
    "backend": args_cli.backend,
    "drop": sorted(DROP),
    "num_envs": args_cli.num_envs,
    "kinematic_obstacles": args_cli.kinematic_obstacles,
    "stage_reached": "start",
    "ok": False,
}


def write_result():
    """Print and save the result. Called inside the launch context: closing Kit ends the process."""
    text = json.dumps(RESULT, indent=2, default=str)
    print("=== RESULT BEGIN ===")
    print(text)
    print("=== RESULT END ===")
    out = pathlib.Path(args_cli.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(f"[P6] wrote {out}", flush=True)


def fail(stage: str):
    """Record the active exception against a stage."""
    RESULT["failed_stage"] = stage
    RESULT["error"] = traceback.format_exc()


def as_torch(x):
    """Return a torch tensor from a torch tensor or an Isaac Lab array wrapper."""
    return x.torch if hasattr(x, "torch") else x


def first_attr(obj, names):
    """Return (name, value) of the first attribute in ``names`` that ``obj`` has."""
    for name in names:
        if hasattr(obj, name):
            return name, as_torch(getattr(obj, name))
    raise AttributeError(f"{type(obj).__name__} has none of {names}")


def probe(name, fn):
    """Run one measurement and store its value, or the error it raised."""
    try:
        RESULT[name] = fn()
    except Exception:  # noqa: BLE001  every probe reports its own failure
        RESULT[name] = {"error": traceback.format_exc(limit=6)}


def build_cfg():
    from isaaclab_tasks.contrib.drone_arl.navigation.config.arl_robot_1.floating_obstacles_env_cfg import (
        FloatingObstacleEnvCfg,
    )

    cfg = FloatingObstacleEnvCfg()
    cfg.scene.num_envs = args_cli.num_envs
    cfg.sim.device = args_cli.sim_device
    cfg.seed = 0

    if "camera" in DROP:
        cfg.scene.depth_camera = None
        cfg.observations.policy.depth_latent = None
    if "contact" in DROP:
        cfg.scene.contact_forces = None
        cfg.terminations.collision = None
    if "obstacles" in DROP:
        cfg.scene.object_collection = None
        cfg.events.reset_obstacles = None
        cfg.curriculum.obstacle_levels = None

    if args_cli.kinematic_obstacles and "obstacles" not in DROP:
        import isaaclab.sim as sim_utils

        # The stock boxes are dynamic bodies held in place by PhysX-only settings (zero maximum
        # velocity, gravity off, damping). A kinematic body stays where it is written.
        for obj_cfg in cfg.scene.object_collection.rigid_objects.values():
            obj_cfg.spawn.rigid_props = [sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True)]

    if args_cli.backend == "newton":
        from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

        from isaaclab.sim.spawners.materials.physics_materials_cfg import RigidBodyMaterialBaseCfg
        from isaaclab.utils import replace

        from arl_newton_port.assets import NEWTON_MULTIROTOR_CLASS

        cfg.scene.robot = replace(cfg.scene.robot, class_type=NEWTON_MULTIROTOR_CLASS)
        cfg.sim.physics = NewtonCfg(solver_cfg=MJWarpSolverCfg(), num_substeps=args_cli.newton_substeps)
        cfg.sim.physics_material = RigidBodyMaterialBaseCfg(static_friction=1.0, dynamic_friction=1.0)
    return cfg


def measure(env):
    import torch

    scene = env.scene
    robot = scene["robot"]
    RESULT["scene_keys"] = list(scene.keys())
    RESULT["robot_class"] = f"{type(robot).__module__}.{type(robot).__name__}"
    RESULT["observation_shape"] = {k: list(v.shape) for k, v in env.obs_buf.items()}
    RESULT["action_dim"] = env.action_manager.total_action_dim
    RESULT["step_dt_s"] = env.step_dt
    RESULT["max_episode_length"] = env.max_episode_length
    RESULT["termination_terms"] = list(env.termination_manager.active_terms)
    RESULT["reward_terms"] = list(env.reward_manager.active_terms)

    obstacles = scene["object_collection"] if "obstacles" not in DROP else None
    camera = scene.sensors["depth_camera"] if "camera" not in DROP else None
    contact = scene.sensors["contact_forces"] if "contact" not in DROP else None

    def obstacle_pos():
        return first_attr(obstacles.data, ("object_link_pos_w", "object_pos_w", "body_link_pos_w", "body_pos_w"))

    def obstacle_names():
        return list(obstacles.object_names if hasattr(obstacles, "object_names") else obstacles.body_names)

    if obstacles is not None:
        probe("obstacle_class", lambda: f"{type(obstacles).__module__}.{type(obstacles).__name__}")
        probe("obstacle_count", lambda: len(obstacle_names()))
        probe("obstacle_names", obstacle_names)
        probe("obstacle_pos_attr", lambda: obstacle_pos()[0])
    if contact is not None:
        probe("contact_class", lambda: f"{type(contact).__module__}.{type(contact).__name__}")
    if camera is not None:
        probe("camera_class", lambda: f"{type(camera).__module__}.{type(camera).__name__}")

    start_drone = as_torch(robot.data.root_pos_w).clone()
    start_obstacles = obstacle_pos()[1].clone() if obstacles is not None else None

    action = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
    resets = 0
    collisions = 0
    max_contact = 0.0
    step_times = []
    with torch.inference_mode():
        for _ in range(args_cli.steps):
            t0 = time.perf_counter()
            _, _, terminated, truncated, _ = env.step(action)
            step_times.append(time.perf_counter() - t0)
            resets += int((terminated | truncated).sum())
            if contact is not None:
                collisions += int(env.termination_manager.get_term("collision").sum())
                history = as_torch(contact.data.net_forces_w_history)
                max_contact = max(max_contact, history.norm(dim=-1).max().item())
    RESULT["stage_reached"] = "stepped"
    RESULT["steps"] = args_cli.steps
    RESULT["resets_during_steps"] = resets
    RESULT["collision_terminations"] = collisions if contact is not None else None
    RESULT["step_time_s_median"] = sorted(step_times)[len(step_times) // 2]
    RESULT["step_time_s_first"] = step_times[0]

    probe("drone_displacement_m", lambda: (as_torch(robot.data.root_pos_w) - start_drone).tolist())
    probe("drone_lin_vel_w", lambda: as_torch(robot.data.root_lin_vel_w).tolist())

    if obstacles is not None:

        def obstacle_report():
            pos = obstacle_pos()[1]
            move = (pos - start_obstacles).norm(dim=-1)  # (num_envs, num_objects)
            rel = pos - scene.env_origins.unsqueeze(1)
            names = obstacle_names()
            # obstacles parked 1000 m below the scene are inactive; only meaningful without resets
            active = rel[..., 2] > -500.0
            return {
                "max_displacement_m": move.max().item(),
                "max_displacement_active_m": move[active].max().item() if active.any() else None,
                "active_per_env": active.sum(dim=1).tolist(),
                "walls_pos_env0": {n: rel[0, i].tolist() for i, n in enumerate(names) if "wall" in n},
                "walls_displacement_env0_m": {n: move[0, i].item() for i, n in enumerate(names) if "wall" in n},
                "valid_only_if_no_resets": resets == 0,
            }

        probe("obstacles", obstacle_report)

    if contact is not None:
        probe("contact_max_net_force_history_N", lambda: max_contact)
        probe("contact_net_forces_shape", lambda: list(as_torch(contact.data.net_forces_w).shape))

    if camera is not None:

        def depth_report():
            depth = as_torch(camera.data.output["distance_to_image_plane"]).float()
            finite = depth[torch.isfinite(depth)]
            return {
                "shape": list(depth.shape),
                "min_m": finite.min().item(),
                "max_m": finite.max().item(),
                "mean_m": finite.mean().item(),
                "fraction_at_max_range": (finite >= 9.999).float().mean().item(),
                "fraction_not_finite": 1.0 - finite.numel() / depth.numel(),
                "centre_pixel_m_per_env": depth[:, depth.shape[1] // 2, depth.shape[2] // 2].flatten().tolist(),
            }

        probe("depth", depth_report)


def main():
    try:
        cfg = build_cfg()
    except Exception:  # noqa: BLE001
        fail("build_cfg")
        write_result()
        return
    RESULT["stage_reached"] = "cfg_built"
    RESULT["physics"] = type(cfg.sim.physics).__name__

    with launch_simulation(cfg, args_cli):
        try:
            from isaaclab.envs import ManagerBasedRLEnv

            env = ManagerBasedRLEnv(cfg)
            RESULT["stage_reached"] = "env_created"
            env.reset()
            RESULT["stage_reached"] = "env_reset"
            measure(env)
            RESULT["ok"] = True
        except Exception:  # noqa: BLE001
            fail(RESULT["stage_reached"])
        write_result()
        try:
            env.close()
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    main()
