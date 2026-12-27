"""Phase 7: open-loop rollouts of the Crazyflie, for comparing Newton with PhysX.

Isaac Lab's ``CRAZYFLIE_CFG`` is a plain articulation, not a ``Multirotor``: it has no thruster
model, and at v3.1.0 no registered task uses it. Upstream already flies it on both backends in
``isaaclab demo zoo`` by pushing on the four propeller bodies through the wrench composer. This
script uses the same config, unmodified, and the same way of applying force, and logs the
motion so the two backends can be compared with ``parity_compare.py``. Nothing is ported here;
it measures how closely the stock asset agrees between backends.

Both backends get identical conditions: dt = 0.01 s, gravity -9.81 m/s^2, one drone starting
at rest at its default pose with the propeller joints at their default speeds, and the same
force sequence built on the CPU from a fixed seed. Each scenario starts from a reset that is
written twice with one force-free physics step in between (see ``put_at_rest``). Forces act
along each propeller body's z axis; there is no motor lag and no rotor drag torque.

Scenarios, 5 s each:

``free_fall``   no force
``hover``       m g / 4 on each propeller
``step``        hover for 1 s, then +20 % on every propeller
``pulse_m1`` .. ``pulse_m4``  hover, with +20 % on one propeller for 0.1 s at t = 0.5 s
``pulse_yaw``   hover, with a 1e-5 N m torque about body z for 0.1 s at t = 0.5 s
``random``      a new random force per propeller every 0.1 s, within +-30 % of hover, seed 0

Usage, from the Isaac Lab checkout::

    uv run --extra isaacsim python ../arl-newton-port/scripts/crazyflie_parity.py \
        --backend newton --out ../arl-newton-port/results/cf_newton.npz
    uv run --extra isaacsim python ../arl-newton-port/scripts/crazyflie_parity.py \
        --backend physx --out ../arl-newton-port/results/cf_physx.npz
"""

import argparse
import pathlib
from types import SimpleNamespace

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Open-loop parity rollouts for the Crazyflie.")
parser.add_argument("--backend", choices=["newton", "physx"], required=True)
parser.add_argument("--out", type=str, required=True, help="Output .npz path.")
parser.add_argument("--sim_device", type=str, default="cuda:0", help="Simulation device, e.g. cuda:0 or cpu.")
parser.add_argument(
    "--newton_substeps",
    type=int,
    default=4,
    help="Newton solver substeps per 0.01 s step. Four matched PhysX for the ARL drone (Phase 4).",
)
parser.add_argument(
    "--newton_integrator", choices=["euler", "rk4", "implicitfast"], default="euler", help="MJWarp integrator."
)
parser.add_argument(
    "--prop_speed_scale",
    type=float,
    default=1.0,
    help="Scale on the config's propeller joint speeds (+-200 rad/s). 0 starts the propellers at rest.",
)
parser.add_argument(
    "--physx_no_damping",
    action="store_true",
    help="PhysX only: set linear and angular damping to 0 and lift the angular velocity limit, as the"
    " ARL Robot 1 config does. The stock Crazyflie config leaves these at the PhysX defaults.",
)
add_launcher_args(parser)
args_cli = parser.parse_args()

"""Everything below runs after the arguments are parsed."""

import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils import instantiate, replace

from isaaclab_assets.robots.quadcopter import CRAZYFLIE_CFG

DT = 0.01
GRAVITY = 9.81
DURATION_S = 5.0
STEPS = int(round(DURATION_S / DT))
DECIMATION = 10

PULSE_START_S = 0.5
PULSE_LENGTH_S = 0.1
PULSE_FRACTION = 0.2
YAW_TORQUE_NM = 1.0e-5
RANDOM_FRACTION = 0.3
RANDOM_SEED = 0


def physics_cfg():
    """Physics config for the requested backend."""
    if args_cli.backend == "newton":
        from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

        return NewtonCfg(
            solver_cfg=MJWarpSolverCfg(integrator=args_cli.newton_integrator), num_substeps=args_cli.newton_substeps
        )
    from isaaclab_isaacsim.physics import PhysxCfg

    return PhysxCfg()


def drone_cfg():
    """The stock Crazyflie config, with the changes asked for on the command line."""
    cfg = replace(CRAZYFLIE_CFG, prim_path="/World/Origin.*/Robot")
    joint_vel = {name: speed * args_cli.prop_speed_scale for name, speed in cfg.init_state.joint_vel.items()}
    cfg = replace(cfg, init_state=replace(cfg.init_state, joint_vel=joint_vel))
    if args_cli.backend == "physx" and args_cli.physx_no_damping:
        rigid_props = replace(
            cfg.spawn.rigid_props, linear_damping=0.0, angular_damping=0.0, max_angular_velocity=1.0e5
        )
        cfg = replace(cfg, spawn=replace(cfg.spawn, rigid_props=rigid_props))
    return cfg


def command_sequences(hover: float) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Per scenario: propeller forces [N], shape (STEPS, 4), and yaw torque [N m], shape (STEPS,)."""
    base = torch.full((STEPS, 4), hover, dtype=torch.float32)
    no_torque = torch.zeros(STEPS, dtype=torch.float32)
    sequences = {
        "free_fall": (torch.zeros_like(base), no_torque),
        "hover": (base.clone(), no_torque),
    }

    step = base.clone()
    step[int(round(1.0 / DT)) :] = 1.2 * hover
    sequences["step"] = (step, no_torque)

    start = int(round(PULSE_START_S / DT))
    stop = start + int(round(PULSE_LENGTH_S / DT))
    for prop in range(4):
        pulse = base.clone()
        pulse[start:stop, prop] += PULSE_FRACTION * hover
        sequences[f"pulse_m{prop + 1}"] = (pulse, no_torque)

    yaw = no_torque.clone()
    yaw[start:stop] = YAW_TORQUE_NM
    sequences["pulse_yaw"] = (base.clone(), yaw)

    generator = torch.Generator(device="cpu").manual_seed(RANDOM_SEED)
    offsets = (torch.rand((STEPS // DECIMATION, 4), generator=generator) * 2.0 - 1.0) * RANDOM_FRACTION * hover
    sequences["random"] = ((hover + offsets).repeat_interleave(DECIMATION, dim=0), no_torque)
    return sequences


def write_default_state(robot) -> None:
    """Write the default root and joint state and clear the stored wrenches."""
    env_ids = torch.arange(robot.num_instances, device=robot.device)
    data = robot.data
    robot.write_root_pose_to_sim_index(root_pose=data.default_root_pose.torch.clone())
    robot.write_root_velocity_to_sim_index(root_velocity=data.default_root_vel.torch.clone())
    robot.write_joint_position_to_sim_index(position=data.default_joint_pos.torch.clone())
    robot.write_joint_velocity_to_sim_index(velocity=data.default_joint_vel.torch.clone())
    robot.reset(env_ids)
    robot.update(DT)


def propeller_tilt(robot, prop_ids) -> float:
    """Largest angle [rad] between a propeller body's z axis and the root body's z axis.

    The propeller joints turn about z, so this is zero whenever the reported body poses are
    consistent with the root pose.
    """
    quat = robot.data.body_link_quat_w.torch[0]  # (bodies, 4) as (x, y, z, w)
    x, y, z, w = quat.unbind(-1)
    axis = torch.stack((2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)), dim=-1)
    root_axis = robot.data.root_quat_w.torch[0]
    rx, ry, rz, rw = root_axis.unbind(-1)
    root_z = torch.stack((2.0 * (rx * rz + rw * ry), 2.0 * (ry * rz - rw * rx), 1.0 - 2.0 * (rx * rx + ry * ry)))
    cos = (axis[prop_ids] * root_z).sum(-1).clamp(-1.0, 1.0)
    return float(torch.acos(cos).max())


def put_at_rest(sim, robot, prop_ids) -> tuple[float, float]:
    """Return the drone to its default state, with body poses that agree with the root pose.

    The forces are given in each propeller body's frame. After a root pose write, a backend may
    keep reporting the propeller bodies at their old orientation until the next physics step;
    a force applied then would point along the old orientation. So: write the state, take one
    physics step with no force so the body poses catch up, and write the state again. The
    propeller tilt against the root is returned for both moments, as a record of the effect.
    """
    write_default_state(robot)
    tilt_after_write = propeller_tilt(robot, prop_ids)
    zeros = torch.zeros(robot.num_instances, len(prop_ids), 3, device=robot.device)
    robot.permanent_wrench_composer.set_forces_and_torques_index(forces=zeros, torques=zeros, body_ids=prop_ids)
    robot.write_data_to_sim()
    sim.step()
    robot.update(DT)
    write_default_state(robot)
    return tilt_after_write, propeller_tilt(robot, prop_ids)


def read_state(robot) -> dict[str, np.ndarray]:
    """Current root state and propeller joint speeds as CPU arrays."""
    data = robot.data
    return {
        "pos": data.root_pos_w.torch[0].detach().cpu().numpy().copy(),
        "quat": data.root_quat_w.torch[0].detach().cpu().numpy().copy(),
        "lin_vel_w": data.root_lin_vel_w.torch[0].detach().cpu().numpy().copy(),
        "ang_vel_b": data.root_ang_vel_b.torch[0].detach().cpu().numpy().copy(),
        "joint_vel": data.joint_vel.torch[0].detach().cpu().numpy().copy(),
    }


def rollout(sim, robot, prop_ids, base_id, commands, yaw_torque) -> dict[str, np.ndarray]:
    """Run one scenario. Row 0 of each state array is the initial state, row n the state after n steps."""
    tilts = put_at_rest(sim, robot, prop_ids)
    log = {key: [value] for key, value in read_state(robot).items()}
    forces = torch.zeros(robot.num_instances, len(prop_ids), 3, device=robot.device)
    no_torques = torch.zeros_like(forces)
    base_force = torch.zeros(robot.num_instances, 1, 3, device=robot.device)
    base_torque = torch.zeros_like(base_force)
    commands = commands.to(robot.device)
    for n in range(STEPS):
        forces[:, :, 2] = commands[n]
        base_torque[:, :, 2] = float(yaw_torque[n])
        # set_..._index replaces everything stored for the environment, add_..._index accumulates
        robot.permanent_wrench_composer.set_forces_and_torques_index(
            forces=forces, torques=no_torques, body_ids=prop_ids
        )
        robot.permanent_wrench_composer.add_forces_and_torques_index(
            forces=base_force, torques=base_torque, body_ids=base_id
        )
        robot.write_data_to_sim()
        sim.step()
        robot.update(DT)
        for key, value in read_state(robot).items():
            log[key].append(value)
    result = {key: np.stack(values) for key, values in log.items()}
    result["command"] = commands.detach().cpu().numpy()
    result["applied_thrust"] = result["command"].copy()  # no motor model: applied equals commanded
    result["yaw_torque"] = yaw_torque.numpy()
    result["reset_prop_tilt"] = np.array(tilts)
    return result


def main():
    sim_cfg = sim_utils.SimulationCfg(
        device=args_cli.sim_device, dt=DT, gravity=(0.0, 0.0, -GRAVITY), physics=physics_cfg()
    )
    scene_cfg = InteractiveSceneCfg(num_envs=1, env_spacing=0.0)
    scene_cfg.world = AssetBaseCfg(prim_path="/World")

    with launch_simulation(SimpleNamespace(sim=sim_cfg, scene=scene_cfg), args_cli):
        sim = SimulationContext(sim_cfg)
        sim_utils.create_prim("/World/Origin1", "Xform", translation=(0.0, 0.0, 0.0))
        robot = instantiate(drone_cfg())
        _scene = instantiate(scene_cfg)
        sim.reset()
        robot.update(DT)

        data = robot.data
        prop_ids, prop_names = robot.find_bodies("m.*_prop")
        base_id = [i for i in range(robot.num_bodies) if i not in prop_ids][:1]
        body_mass = data.body_mass.torch[0].detach().cpu().numpy().copy()
        mass = float(body_mass.sum())
        hover = mass * GRAVITY / len(prop_ids)
        inspect = {
            "meta_body_names": np.array(list(robot.body_names)),
            "meta_joint_names": np.array(list(robot.joint_names)),
            "meta_prop_names": np.array(list(prop_names)),
            "meta_body_mass": body_mass,
            "meta_body_inertia": data.body_inertia.torch[0].detach().cpu().numpy().reshape(robot.num_bodies, -1),
            "meta_body_com_pos_b": data.body_com_pos_b.torch[0].detach().cpu().numpy().reshape(robot.num_bodies, -1),
            "meta_body_link_pos_w": data.body_link_pos_w.torch[0].detach().cpu().numpy().reshape(robot.num_bodies, -1),
            "meta_default_root_pose": data.default_root_pose.torch[0].detach().cpu().numpy().copy(),
            "meta_default_joint_vel": data.default_joint_vel.torch[0].detach().cpu().numpy().copy(),
        }
        print(f"[CF] backend {args_cli.backend}, asset {type(robot).__module__}.{type(robot).__name__}")
        print(f"[CF] bodies {list(robot.body_names)}, joints {list(robot.joint_names)}, propellers {list(prop_names)}")
        print(f"[CF] body mass {body_mass.tolist()} kg, total {mass:.6f} kg, hover per propeller {hover:.6f} N")
        print(f"[CF] body inertia {inspect['meta_body_inertia'].tolist()}")
        print(f"[CF] default joint speeds {inspect['meta_default_joint_vel'].tolist()} rad/s")

        output = {
            "meta_backend": np.array(args_cli.backend),
            "meta_asset_class": np.array(f"{type(robot).__module__}.{type(robot).__name__}"),
            "meta_device": np.array(str(sim.device)),
            "meta_dt": np.array(DT),
            "meta_newton_substeps": np.array(args_cli.newton_substeps if args_cli.backend == "newton" else 0),
            "meta_newton_integrator": np.array(args_cli.newton_integrator if args_cli.backend == "newton" else ""),
            "meta_prop_speed_scale": np.array(args_cli.prop_speed_scale),
            "meta_physx_no_damping": np.array(args_cli.physx_no_damping),
            "meta_mass": np.array(mass),
            "meta_hover_thrust": np.array(hover),
            "meta_scenarios": np.array(list(command_sequences(hover).keys())),
            **inspect,
        }
        for name, (commands, yaw_torque) in command_sequences(hover).items():
            result = rollout(sim, robot, prop_ids, base_id, commands, yaw_torque)
            for key, value in result.items():
                output[f"{name}/{key}"] = value
            print(
                f"[CF] {name}: final pos {result['pos'][-1].round(5).tolist()},"
                f" final ang vel {result['ang_vel_b'][-1].round(5).tolist()},"
                f" final propeller speeds {result['joint_vel'][-1].round(3).tolist()},"
                f" propeller tilt against root after the reset write {result['reset_prop_tilt'][0]:.4f} rad,"
                f" after the settling step and second write {result['reset_prop_tilt'][1]:.4f} rad"
            )

        # After the 0.1 s push the drone is torque-free, so its rotation rate should hold.
        rate = np.linalg.norm(output["pulse_m1/ang_vel_b"], axis=1)
        speeds = np.abs(output["pulse_m1/joint_vel"]).mean(axis=1)
        marks = (60, 100, 200, 500)
        print(
            "[CF] pulse_m1 rotation rate [rad/s] at t = "
            + ", ".join(f"{n * DT:.1f} s: {rate[n]:.4f}" for n in marks)
            + "; mean propeller speed [rad/s] "
            + ", ".join(f"{speeds[n]:.2f}" for n in marks)
        )

        out_path = pathlib.Path(args_cli.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out_path, **output)
        print(f"[CF] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
