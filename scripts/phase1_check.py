"""Phase 1 checks for the ARL Robot 1 Newton port.

Two modes, both with gravity off and one drone:

``inspect``
    Loads the drone USD as a plain articulation (no thrusters) on the chosen backend and prints
    what the backend built: bodies, joints, mass, inertia and centre of mass of every body, and
    the whole-vehicle centre of mass relative to the base link's. Run it on both backends and
    compare. It answers whether Newton keeps the propellers as bodies and whether the two
    backends agree on the inertial properties.

``spawn``
    Spawns the ported ``NewtonMultirotor``, commands a constant thrust on every rotor, steps the
    simulation and prints the motion. Newton only.

Run from the Isaac Lab checkout (see README for the exact commands)::

    uv run python ../arl-newton-port/scripts/phase1_check.py --mode inspect --backend newton
    uv run --extra isaacsim python ../arl-newton-port/scripts/phase1_check.py --mode inspect --backend physx
    uv run python ../arl-newton-port/scripts/phase1_check.py --mode spawn

The result is printed as JSON between ``=== RESULT BEGIN ===`` and ``=== RESULT END ===``.
With ``--out FILE`` the same JSON is also written to that file.
"""

import argparse
import json
import pathlib
import sys
from types import SimpleNamespace

# make the port package importable without installing it
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Phase 1 checks for the ARL Robot 1 Newton port.")
parser.add_argument("--mode", choices=["inspect", "spawn"], required=True)
parser.add_argument("--backend", choices=["newton", "physx"], default="newton")
parser.add_argument("--thrust", type=float, default=2.0, help="Per-rotor thrust command [N] in spawn mode.")
parser.add_argument("--steps", type=int, default=100, help="Physics steps in spawn mode.")
parser.add_argument("--dt", type=float, default=0.01, help="Physics time step [s].")
parser.add_argument("--out", type=str, default=None, help="Optional path for the JSON result.")
add_launcher_args(parser)
args_cli = parser.parse_args()

"""Everything below runs after the arguments are parsed."""

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils import instantiate, replace

ROBOT_PRIM_PATH = "/World/Origin.*/Robot"


def as_tensor(value) -> torch.Tensor:
    """Return a CPU tensor for a ProxyArray, Warp array or tensor."""
    if hasattr(value, "torch"):
        value = value.torch
    elif not isinstance(value, torch.Tensor):
        import warp as wp

        value = wp.to_torch(value)
    return value.detach().cpu()


def physics_cfg():
    """Physics config for the requested backend."""
    if args_cli.backend == "newton":
        from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

        return NewtonCfg(solver_cfg=MJWarpSolverCfg(), num_substeps=1)
    from isaaclab_isaacsim.physics import PhysxCfg

    return PhysxCfg()


def inspect(sim: SimulationContext, scene_cfg) -> dict:
    """Load the USD as a plain articulation and report what the backend built."""
    from isaaclab.assets import Articulation, ArticulationCfg

    from isaaclab_assets.robots.arl_robot_1 import ARL_ROBOT_1_CFG

    # No joint defaults: the default {".*": 0.0} raises when the articulation has no movable joints.
    cfg = ArticulationCfg(
        prim_path=ROBOT_PRIM_PATH,
        spawn=ARL_ROBOT_1_CFG.spawn,
        init_state=ArticulationCfg.InitialStateCfg(joint_pos={}, joint_vel={}),
        actuators={},
    )
    robot = Articulation(cfg=cfg)
    _scene = instantiate(scene_cfg)
    sim.reset()
    robot.update(sim.get_physics_dt())

    data = robot.data
    mass = as_tensor(data.body_mass)[0].reshape(-1)
    com_w = as_tensor(data.body_com_pos_w)[0].reshape(-1, 3)
    link_w = as_tensor(data.body_link_pos_w)[0].reshape(-1, 3)
    total_mass = float(mass.sum())
    vehicle_com_w = (mass[:, None] * com_w).sum(dim=0) / total_mass

    result = {
        "mode": "inspect",
        "backend": args_cli.backend,
        "asset_class": f"{type(robot).__module__}.{type(robot).__name__}",
        "usd_path": ARL_ROBOT_1_CFG.spawn.usd_path,
        "is_fixed_base": bool(robot.is_fixed_base),
        "num_bodies": robot.num_bodies,
        "body_names": list(robot.body_names),
        "num_joints": robot.num_joints,
        "joint_names": list(robot.joint_names),
        "body_mass_kg": mass.tolist(),
        "total_mass_kg": total_mass,
        "body_inertia_raw": as_tensor(data.body_inertia)[0].tolist(),
        "body_com_pos_b_raw": as_tensor(data.body_com_pos_b)[0].tolist(),
        "body_link_pos_w": link_w.tolist(),
        "body_com_pos_w": com_w.tolist(),
        "root_link_pose_w": as_tensor(data.root_link_pose_w)[0].tolist(),
        "vehicle_com_w": vehicle_com_w.tolist(),
        # A thrust applied at the COM of body 0 produces a parasitic torque if this is not zero.
        "vehicle_com_minus_body0_com_w": (vehicle_com_w - com_w[0]).tolist(),
    }
    return result


def spawn(sim: SimulationContext, scene_cfg) -> dict:
    """Spawn the ported multirotor, command constant thrust and report the motion."""
    from arl_newton_port.assets import ARL_ROBOT_1_NEWTON_CFG

    dt = args_cli.dt
    cfg = replace(
        ARL_ROBOT_1_NEWTON_CFG,
        prim_path=ROBOT_PRIM_PATH,
        actuators={"thrusters": replace(ARL_ROBOT_1_NEWTON_CFG.actuators["thrusters"], dt=dt)},
    )
    robot = instantiate(cfg)
    _scene = instantiate(scene_cfg)
    sim.reset()
    robot.update(dt)

    data = robot.data
    mass = as_tensor(data.body_mass)[0].reshape(-1)
    total_mass = float(mass.sum())
    start_pos = as_tensor(data.root_pos_w)[0].clone()

    target = torch.full((robot.num_instances, robot.num_thrusters), args_cli.thrust, device=sim.device)
    samples = []
    for step in range(1, args_cli.steps + 1):
        robot.set_thrust_target(target)
        robot.write_data_to_sim()
        sim.step()
        robot.update(dt)
        if step in (1, 2, 5, 10, 20, 50) or step == args_cli.steps:
            samples.append(
                {
                    "step": step,
                    "t_s": step * dt,
                    "applied_thrust_N": data.applied_thrust[0].detach().cpu().tolist(),
                    "pos_minus_start_m": (as_tensor(data.root_pos_w)[0] - start_pos).tolist(),
                    "quat_xyzw": as_tensor(data.root_quat_w)[0].tolist(),
                    "lin_vel_w": as_tensor(data.root_lin_vel_w)[0].tolist(),
                    "ang_vel_b": as_tensor(data.root_ang_vel_b)[0].tolist(),
                }
            )

    # With all four rotors at the same steady thrust F, gravity off: a_z = 4 F / m.
    steady_accel = 4.0 * args_cli.thrust / total_mass
    result = {
        "mode": "spawn",
        "backend": "newton",
        "asset_class": f"{type(robot).__module__}.{type(robot).__name__}",
        "data_class": f"{type(data).__module__}.{type(data).__name__}",
        "dt_s": dt,
        "num_bodies": robot.num_bodies,
        "body_names": list(robot.body_names),
        "num_joints": robot.num_joints,
        "thruster_names": list(robot.thruster_names),
        "allocation_matrix": robot.allocation_matrix.detach().cpu().tolist(),
        "body_mass_kg": mass.tolist(),
        "total_mass_kg": total_mass,
        "body_inertia_raw": as_tensor(data.body_inertia)[0].tolist(),
        "thrust_command_N": args_cli.thrust,
        "steady_state_accel_z_expected_m_s2": steady_accel,
        "note": "Motor lag makes early motion slower than the steady-state value; Phase 2 tests the exact figures.",
        "samples": samples,
    }
    return result


def main():
    if args_cli.mode == "spawn" and args_cli.backend != "newton":
        raise SystemExit("spawn mode runs the Newton port only; use --backend newton")

    sim_cfg = sim_utils.SimulationCfg(
        dt=args_cli.dt,
        gravity=(0.0, 0.0, 0.0),
        physics=physics_cfg(),
        # Thrusters run in Isaac Lab, not as Newton-native actuators (as in the ARL drone tasks).
        use_newton_actuators=False,
    )
    scene_cfg = InteractiveSceneCfg(num_envs=1, env_spacing=0.0)
    scene_cfg.world = AssetBaseCfg(prim_path="/World")

    with launch_simulation(SimpleNamespace(sim=sim_cfg, scene=scene_cfg), args_cli):
        sim = SimulationContext(sim_cfg)
        sim_utils.create_prim("/World/Origin1", "Xform", translation=(0.0, 0.0, 0.0))
        result = inspect(sim, scene_cfg) if args_cli.mode == "inspect" else spawn(sim, scene_cfg)

        text = json.dumps(result, indent=2)
        print("=== RESULT BEGIN ===")
        print(text)
        print("=== RESULT END ===")
        if args_cli.out:
            pathlib.Path(args_cli.out).write_text(text + "\n", encoding="utf-8")
            print(f"[INFO] wrote {args_cli.out}")


if __name__ == "__main__":
    main()
