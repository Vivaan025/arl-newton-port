"""Shared helpers for the Newton multirotor tests.

Importing this module does not start a simulation. A test module builds its simulation config
with :func:`newton_sim_cfg`, launches it, and only then calls :func:`spawn_drone`.
"""

from __future__ import annotations

import torch

DT = 0.01
DEVICE = "cuda:0"

# Pinned motor parameters (the stock config samples from ranges around these).
TAU_INC = 0.05
TAU_DEC = 0.005
THRUST_CONST = 1.0e-5


def newton_sim_cfg(gravity: tuple[float, float, float]):
    """Simulation config used by the drone tests: MJWarp, dt = 0.01 s, one substep.

    Gravity is fixed here, at construction, which is also how the drone tasks set it.

    Args:
        gravity: Scene gravity [m/s^2].
    """
    from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

    from isaaclab.sim import SimulationCfg

    return SimulationCfg(
        device=DEVICE,
        dt=DT,
        gravity=gravity,
        physics=NewtonCfg(solver_cfg=MJWarpSolverCfg(), num_substeps=1),
        # Thrusters run in Isaac Lab, not as Newton-native actuators (as in the ARL drone tasks).
        use_newton_actuators=False,
    )


def spawn_drone(sim_cfg):
    """Create the simulation and one Newton multirotor with pinned motor parameters.

    Args:
        sim_cfg: Config from :func:`newton_sim_cfg`, already launched.

    Returns:
        The simulation context and the multirotor.
    """
    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.sim import SimulationContext
    from isaaclab.utils import instantiate, replace

    from arl_newton_port.assets import ARL_ROBOT_1_NEWTON_CFG

    thrusters = replace(
        ARL_ROBOT_1_NEWTON_CFG.actuators["thrusters"],
        dt=DT,
        tau_inc_range=(TAU_INC, TAU_INC),
        tau_dec_range=(TAU_DEC, TAU_DEC),
        thrust_const_range=(THRUST_CONST, THRUST_CONST),
    )
    cfg = replace(ARL_ROBOT_1_NEWTON_CFG, prim_path="/World/Origin.*/Robot", actuators={"thrusters": thrusters})

    scene_cfg = InteractiveSceneCfg(num_envs=1, env_spacing=0.0)
    scene_cfg.world = AssetBaseCfg(prim_path="/World")
    sim = SimulationContext(sim_cfg)
    sim_utils.create_prim("/World/Origin1", "Xform", translation=(0.0, 0.0, 0.0))
    robot = instantiate(cfg)
    _scene = instantiate(scene_cfg)
    sim.reset()
    robot.update(DT)
    return sim, robot


def put_at_rest(robot, thrust_per_rotor) -> torch.Tensor:
    """Return the drone to the origin at rest with every motor already producing the given thrust.

    Args:
        robot: The multirotor.
        thrust_per_rotor: Four thrust values [N], which become both motor state and command.

    Returns:
        The command tensor to pass to ``set_thrust_target``, shape (1, 4).
    """
    robot.write_root_pose_to_sim_index(root_pose=robot.data.default_root_pose.torch.clone())
    robot.write_root_velocity_to_sim_index(root_velocity=robot.data.default_root_vel.torch.clone())
    robot.reset()
    command = torch.tensor([list(thrust_per_rotor)], dtype=torch.float32, device=robot.device)
    for actuator in robot.actuators.values():
        actuator.curr_thrust[:] = command[:, actuator.thruster_indices]
    robot.update(DT)
    return command


def step(sim, robot, command: torch.Tensor, steps: int) -> list[torch.Tensor]:
    """Advance ``steps`` physics steps under a fixed command and return the applied thrust of each step."""
    applied = []
    for _ in range(steps):
        robot.set_thrust_target(command)
        robot.write_data_to_sim()
        sim.step()
        robot.update(DT)
        applied.append(robot.data.applied_thrust[0].detach().cpu().clone())
    return applied


def vehicle_inertial_properties(robot) -> tuple[float, torch.Tensor, torch.Tensor]:
    """Whole-vehicle mass, centre of mass and inertia about it, by the parallel-axis theorem.

    Uses the per-body mass, inertia and centre of mass the simulation reports with the drone at
    its default pose (identity orientation, so body and world axes coincide).

    Returns:
        Total mass [kg], centre of mass in the world frame [m], and the 3x3 inertia about the
        centre of mass [kg m^2].
    """
    mass = robot.data.body_mass.torch[0].detach().cpu().double().reshape(-1)
    inertia = robot.data.body_inertia.torch[0].detach().cpu().double().reshape(-1, 3, 3)
    com = robot.data.body_com_pos_w.torch[0].detach().cpu().double().reshape(-1, 3)
    total = float(mass.sum())
    vehicle_com = (mass[:, None] * com).sum(dim=0) / total
    total_inertia = torch.zeros(3, 3, dtype=torch.double)
    for m, body_inertia, c in zip(mass, inertia, com):
        r = c - vehicle_com
        total_inertia += body_inertia + m * (torch.dot(r, r) * torch.eye(3, dtype=torch.double) - torch.outer(r, r))
    return total, vehicle_com, total_inertia
