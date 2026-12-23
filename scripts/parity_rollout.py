"""Phase 4: open-loop rollouts of one drone, for comparing Newton with the PhysX original.

Runs the same thrust command sequences on one backend and logs the drone's state at every
physics step. Run it once per backend, then compare the two outputs with
``parity_compare.py``. No policy is involved.

Both backends get identical conditions:

* the same drone config (``ARL_ROBOT_1_CFG``; only the asset class differs),
* dt = 0.01 s, gravity -9.81 m/s^2, one drone starting at rest at the origin,
* the same motor parameters, pinned to single values (the stock config samples them at random
  per rotor, which would differ between runs for reasons unrelated to physics),
* motors starting at hover thrust, and
* the same command sequence, generated on the CPU from a fixed seed.

The motor model (``Thruster``) is the same Python class on both sides, so differences in the
logged motion come from the asset plumbing and the physics engine.

Scenarios, 5 s each:

``hover``        hover thrust throughout
``step``         hover for 1 s, then +20 % collective thrust
``pulse_roll``   hover, with a 0.1 s differential-thrust pulse about roll at t = 0.5 s
``pulse_pitch``  the same about pitch
``pulse_yaw``    the same about yaw
``random``       a new random command per rotor every 0.1 s (the policy rate), seed 0

Usage, from the Isaac Lab checkout::

    uv run --extra isaacsim python ../arl-newton-port/scripts/parity_rollout.py \
        --backend newton --out ../arl-newton-port/results/parity_newton.npz
    uv run --extra isaacsim python ../arl-newton-port/scripts/parity_rollout.py \
        --backend physx --out ../arl-newton-port/results/parity_physx.npz
"""

import argparse
import pathlib
import sys
from types import SimpleNamespace

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Open-loop parity rollouts for the ARL Robot 1 port.")
parser.add_argument("--backend", choices=["newton", "physx"], required=True)
parser.add_argument("--out", type=str, required=True, help="Output .npz path.")
parser.add_argument("--sim_device", type=str, default="cuda:0", help="Simulation device, e.g. cuda:0 or cpu.")
parser.add_argument(
    "--newton_substeps",
    type=int,
    default=1,
    help="Newton solver substeps per 0.01 s step. PhysX runs this drone with 4 TGS position iterations.",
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

DT = 0.01
GRAVITY = 9.81
DURATION_S = 5.0
STEPS = int(round(DURATION_S / DT))
DECIMATION = 10  # physics steps per policy step in the drone tasks

# Pinned motor parameters, the same values the Phase 2 tests use.
TAU_INC = 0.05
TAU_DEC = 0.005
THRUST_CONST = 1.0e-5

# Rotor order: back_left, back_right, front_left, front_right. One sign pattern per body axis,
# read off the rows of the allocation matrix.
AXIS_PATTERNS = {
    "roll": (-1.0, -1.0, 1.0, 1.0),
    "pitch": (-1.0, 1.0, 1.0, -1.0),
    "yaw": (-1.0, 1.0, -1.0, 1.0),
}
PULSE_START_S = 0.5
PULSE_LENGTH_S = 0.1
PULSE_DELTA_N = 0.3
RANDOM_SPAN_N = 1.0
RANDOM_SEED = 0


def physics_cfg():
    """Physics config for the requested backend."""
    if args_cli.backend == "newton":
        from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

        # the solver setup of the Newton task
        return NewtonCfg(solver_cfg=MJWarpSolverCfg(), num_substeps=args_cli.newton_substeps)
    from isaaclab_isaacsim.physics import PhysxCfg

    return PhysxCfg()


def drone_cfg():
    """Drone config for the requested backend, with pinned motor parameters."""
    if args_cli.backend == "newton":
        from arl_newton_port.assets import ARL_ROBOT_1_NEWTON_CFG as base_cfg
    else:
        from isaaclab_assets.robots.arl_robot_1 import ARL_ROBOT_1_CFG as base_cfg
    thrusters = replace(
        base_cfg.actuators["thrusters"],
        dt=DT,
        tau_inc_range=(TAU_INC, TAU_INC),
        tau_dec_range=(TAU_DEC, TAU_DEC),
        thrust_const_range=(THRUST_CONST, THRUST_CONST),
    )
    return replace(base_cfg, prim_path="/World/Origin.*/Robot", actuators={"thrusters": thrusters})


def command_sequences(hover: float) -> dict[str, torch.Tensor]:
    """Thrust commands per scenario [N], each of shape (STEPS, 4), built on the CPU."""
    base = torch.full((STEPS, 4), hover, dtype=torch.float32)
    sequences = {"hover": base.clone()}

    step = base.clone()
    step[int(round(1.0 / DT)) :] = 1.2 * hover
    sequences["step"] = step

    start = int(round(PULSE_START_S / DT))
    stop = start + int(round(PULSE_LENGTH_S / DT))
    for axis, pattern in AXIS_PATTERNS.items():
        pulse = base.clone()
        pulse[start:stop] += PULSE_DELTA_N * torch.tensor(pattern)
        sequences[f"pulse_{axis}"] = pulse

    generator = torch.Generator(device="cpu").manual_seed(RANDOM_SEED)
    policy_steps = STEPS // DECIMATION
    offsets = (torch.rand((policy_steps, 4), generator=generator) * 2.0 - 1.0) * RANDOM_SPAN_N
    sequences["random"] = (hover + offsets).repeat_interleave(DECIMATION, dim=0)
    return sequences


def put_at_rest(robot, thrust: float) -> None:
    """Return the drone to the origin at rest with every motor already producing ``thrust``."""
    env_ids = torch.arange(robot.num_instances, device=robot.device)
    robot.write_root_pose_to_sim_index(root_pose=robot.data.default_root_pose.torch.clone())
    robot.write_root_velocity_to_sim_index(root_velocity=robot.data.default_root_vel.torch.clone())
    robot.reset(env_ids)
    for actuator in robot.actuators.values():
        actuator.curr_thrust[:] = thrust
    robot.update(DT)


def read_state(robot) -> dict[str, np.ndarray]:
    """Current root state of the drone as CPU arrays."""
    data = robot.data
    return {
        "pos": data.root_pos_w.torch[0].detach().cpu().numpy().copy(),
        "quat": data.root_quat_w.torch[0].detach().cpu().numpy().copy(),
        "lin_vel_w": data.root_lin_vel_w.torch[0].detach().cpu().numpy().copy(),
        "ang_vel_b": data.root_ang_vel_b.torch[0].detach().cpu().numpy().copy(),
    }


def rollout(sim, robot, hover: float, commands: torch.Tensor) -> dict[str, np.ndarray]:
    """Run one scenario. Row 0 of each state array is the initial state, row n the state after n steps."""
    put_at_rest(robot, hover)
    log = {key: [value] for key, value in read_state(robot).items()}
    applied = []
    commands = commands.to(robot.device)
    for n in range(STEPS):
        robot.set_thrust_target(commands[n : n + 1])
        robot.write_data_to_sim()
        sim.step()
        robot.update(DT)
        for key, value in read_state(robot).items():
            log[key].append(value)
        applied.append(robot.data.applied_thrust[0].detach().cpu().numpy().copy())
    result = {key: np.stack(values) for key, values in log.items()}
    result["applied_thrust"] = np.stack(applied)
    result["command"] = commands.detach().cpu().numpy()
    return result


def main():
    sim_cfg = sim_utils.SimulationCfg(
        device=args_cli.sim_device,
        dt=DT,
        gravity=(0.0, 0.0, -GRAVITY),
        physics=physics_cfg(),
        # Thrusters run in Isaac Lab, not as Newton-native actuators (as in the ARL drone tasks).
        use_newton_actuators=False,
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

        mass = float(robot.data.body_mass.torch[0].sum())
        hover = mass * GRAVITY / 4.0
        print(f"[PARITY] backend {args_cli.backend}, asset {type(robot).__module__}.{type(robot).__name__}")
        print(f"[PARITY] device {sim.device}, mass {mass:.6f} kg, hover thrust per rotor {hover:.6f} N")

        output = {
            "meta_backend": np.array(args_cli.backend),
            "meta_asset_class": np.array(f"{type(robot).__module__}.{type(robot).__name__}"),
            "meta_device": np.array(str(sim.device)),
            "meta_dt": np.array(DT),
            "meta_newton_substeps": np.array(args_cli.newton_substeps if args_cli.backend == "newton" else 0),
            "meta_mass": np.array(mass),
            "meta_hover_thrust": np.array(hover),
            "meta_body_names": np.array(list(robot.body_names)),
            "meta_scenarios": np.array(list(command_sequences(hover).keys())),
        }
        for name, commands in command_sequences(hover).items():
            result = rollout(sim, robot, hover, commands)
            for key, value in result.items():
                output[f"{name}/{key}"] = value
            final = result["pos"][-1]
            print(
                f"[PARITY] {name}: final pos {final.round(5).tolist()},"
                f" final ang vel {result['ang_vel_b'][-1].round(5).tolist()}"
            )

        out_path = pathlib.Path(args_cli.out)
        np.savez(out_path, **output)
        print(f"[PARITY] wrote {out_path}")


if __name__ == "__main__":
    main()
