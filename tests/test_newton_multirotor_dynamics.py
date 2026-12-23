"""Phase 2: the ported drone's motion against hand calculations.

One drone on Newton (MJWarp, dt = 0.01 s, one substep), gravity off unless a test turns it on.
The motor parameters, which the stock config samples at random per rotor, are pinned to single
values here so that every expected number can be written down in advance.

Each test puts the drone back at rest at the origin and sets the motor state directly, so a
test that needs a constant thrust gets one from the first step instead of a motor transient.

Expected values come from rigid-body mechanics and from the masses and inertias that the
simulation reports per body; nothing is fitted to the simulated motion. Tolerances are stated
with each check. Numbers worth reading are printed with a ``[PHASE2]`` prefix (run with ``-s``).
"""

import math

from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

from isaaclab.sim import SimulationCfg
from isaaclab.test.utils import launch_test_simulation

DT = 0.01
DEVICE = "cuda:0"
SIM_CFG = SimulationCfg(
    device=DEVICE,
    dt=DT,
    gravity=(0.0, 0.0, 0.0),
    physics=NewtonCfg(solver_cfg=MJWarpSolverCfg(), num_substeps=1),
    # Thrusters run in Isaac Lab, not as Newton-native actuators (as in the ARL drone tasks).
    use_newton_actuators=False,
)
launch_test_simulation(SIM_CFG, device=DEVICE)

import pytest
import torch
import warp as wp
from newton import ModelFlags

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils import instantiate, replace

from arl_newton_port.assets import ARL_ROBOT_1_NEWTON_CFG

# Pinned motor parameters (the stock config samples from ranges around these).
TAU_INC = 0.05
TAU_DEC = 0.005
THRUST_CONST = 1.0e-5

# Rotor order: back_left, back_right, front_left, front_right. Sign patterns that excite one
# body axis each, read off the rows of the allocation matrix.
AXIS_PATTERNS = {
    "roll": (0, (-1.0, -1.0, 1.0, 1.0)),
    "pitch": (1, (-1.0, 1.0, 1.0, -1.0)),
    "yaw": (2, (-1.0, 1.0, -1.0, 1.0)),
}

GRAVITY = 9.81


@pytest.fixture(scope="module")
def drone():
    """One Newton multirotor with pinned motor parameters, shared by every test in this module."""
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
    sim = SimulationContext(SIM_CFG)
    sim_utils.create_prim("/World/Origin1", "Xform", translation=(0.0, 0.0, 0.0))
    robot = instantiate(cfg)
    _scene = instantiate(scene_cfg)
    sim.reset()
    robot.update(DT)
    yield sim, robot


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


def set_world_gravity(gravity: tuple[float, float, float]) -> None:
    """Set the gravity of every world of the live Newton model [m/s^2]."""
    backend_manager = SimulationContext.instance().backend_manager
    model = backend_manager.backend.model
    view = wp.to_torch(model.gravity[: model.world_count])
    view.copy_(torch.tensor(gravity, device=view.device))
    backend_manager.add_model_change(ModelFlags.MODEL_PROPERTIES)


def test_inertial_properties(drone):
    """Mass and inertia match the values authored in the drone model.

    Expected, from the USD as both backends report it: base link 1.2 kg with diagonal inertia
    (0.013, 0.014, 0.013), four propellers of 0.01 kg and 1e-6 isotropic inertia at
    (+-0.1, +-0.1, 0). Parallel axes give a vehicle inertia of (0.013404, 0.014404, 0.013804).
    Tolerance 1e-4 relative: the inputs are float32.
    """
    _, robot = drone
    put_at_rest(robot, (0.1, 0.1, 0.1, 0.1))
    mass, com, inertia = vehicle_inertial_properties(robot)
    print(f"[PHASE2] vehicle mass {mass:.6f} kg, com {com.tolist()}, inertia diag {inertia.diagonal().tolist()}")

    assert mass == pytest.approx(1.24, rel=1e-4)
    assert com.abs().max().item() < 1e-6
    assert inertia.diagonal().tolist() == pytest.approx([0.013404, 0.014404, 0.013804], rel=1e-4)
    off_diagonal = inertia - torch.diag(inertia.diagonal())
    assert off_diagonal.abs().max().item() < 1e-9


def test_constant_force_along_body_z(drone):
    """A constant net force F along body z from rest gives z = F t^2 / (2 m).

    Four rotors at 2 N each, so F = 8 N, for 100 steps (1 s).

    * Velocity must equal F t / m to 1e-3 relative. The integrator is exact for a constant
      force, so only float32 round-off is allowed for.
    * Position must equal the semi-implicit Euler sum (F/m) dt^2 n(n+1)/2 to 1e-3 relative.
    * Position must be within 1.5 % of the continuous F t^2 / (2 m). The discrete sum exceeds
      it by exactly 1/n = 1 % at n = 100; the remaining 0.5 % is margin.
    * No sideways motion (1e-5 m) and no rotation (1e-4 rad/s): equal thrusts give zero torque.
    """
    sim, robot = drone
    thrust, steps = 2.0, 100
    command = put_at_rest(robot, (thrust,) * 4)
    mass, _, _ = vehicle_inertial_properties(robot)
    start = robot.data.root_pos_w.torch[0].detach().cpu().clone()

    applied = step(sim, robot, command, steps)

    pos = robot.data.root_pos_w.torch[0].detach().cpu() - start
    vel = robot.data.root_lin_vel_w.torch[0].detach().cpu()
    ang = robot.data.root_ang_vel_b.torch[0].detach().cpu()
    accel = 4.0 * thrust / mass
    t = steps * DT
    z_discrete = accel * DT * DT * steps * (steps + 1) / 2.0
    z_continuous = accel * t * t / 2.0
    print(
        f"[PHASE2] force z: vz {vel[2].item():.6f} (expected {accel * t:.6f}),"
        f" z {pos[2].item():.6f} (discrete {z_discrete:.6f}, continuous {z_continuous:.6f}),"
        f" xy {pos[:2].tolist()}, ang vel {ang.tolist()}"
    )

    assert all(a.tolist() == pytest.approx([thrust] * 4, rel=1e-5) for a in applied)
    assert vel[2].item() == pytest.approx(accel * t, rel=1e-3)
    assert pos[2].item() == pytest.approx(z_discrete, rel=1e-3)
    assert pos[2].item() == pytest.approx(z_continuous, rel=1.5e-2)
    assert pos[:2].abs().max().item() < 1e-5
    assert ang.abs().max().item() < 1e-4


@pytest.mark.parametrize("axis_name", ["roll", "pitch", "yaw"])
def test_constant_torque_about_one_axis(drone, axis_name):
    """A constant torque tau about one principal axis gives omega = tau t / I about that axis only.

    Rotors at 2 N +- 0.5 N in the sign pattern of one allocation-matrix row, for 50 steps
    (0.5 s). The expected torque is that row times the thrusts and the expected inertia is the
    vehicle inertia about that axis, so a wrong sign, a swapped axis or a wrong inertia fails.

    * Angular velocity about the driven axis: 1e-3 relative (exact integrator, float32).
    * About the other two axes: below 1e-3 of the driven value. Rotation about a principal
      axis has no gyroscopic coupling, so anything larger is an axis mix-up.
    """
    sim, robot = drone
    axis, pattern = AXIS_PATTERNS[axis_name]
    base, delta, steps = 2.0, 0.5, 50
    thrusts = tuple(base + delta * s for s in pattern)
    command = put_at_rest(robot, thrusts)
    _, _, inertia = vehicle_inertial_properties(robot)

    step(sim, robot, command, steps)

    ang = robot.data.root_ang_vel_b.torch[0].detach().cpu()
    wrench = robot.allocation_matrix.detach().cpu().double() @ torch.tensor(thrusts, dtype=torch.double)
    torque = wrench[3:]
    expected = torque[axis].item() * steps * DT / inertia[axis, axis].item()
    others = [ang[i].item() for i in range(3) if i != axis]
    print(
        f"[PHASE2] {axis_name}: torque {torque.tolist()}, omega {ang.tolist()},"
        f" expected about axis {axis}: {expected:.6f}"
    )

    # the pattern must be pure: no torque about the other axes
    assert all(abs(torque[i].item()) < 1e-9 for i in range(3) if i != axis)
    assert expected > 0.0
    assert ang[axis].item() == pytest.approx(expected, rel=1e-3)
    assert max(abs(o) for o in others) < 1e-3 * abs(expected)


def test_hover_holds_altitude(drone):
    """With gravity on, total thrust m g holds altitude. Drift over 5 s is reported.

    Each rotor at m g / 4 for 500 steps. Thrust and weight cancel only to float32 precision
    (about 1e-7 relative), which over 5 s allows a drift of order 1e-5 m. The limits are 1 mm of
    drift in any direction and 1 mm/s of vertical speed: loose enough for round-off, far
    tighter than any real force or mass error (a 0.1 % thrust error would drift 12 cm).
    """
    sim, robot = drone
    steps = 500
    mass, _, _ = vehicle_inertial_properties(robot)
    hover_thrust = mass * GRAVITY / 4.0
    command = put_at_rest(robot, (hover_thrust,) * 4)
    start = robot.data.root_pos_w.torch[0].detach().cpu().clone()

    set_world_gravity((0.0, 0.0, -GRAVITY))
    try:
        step(sim, robot, command, steps)
        drift = robot.data.root_pos_w.torch[0].detach().cpu() - start
        vel = robot.data.root_lin_vel_w.torch[0].detach().cpu()
    finally:
        set_world_gravity((0.0, 0.0, 0.0))
    print(
        f"[PHASE2] hover: thrust per rotor {hover_thrust:.6f} N, drift after {steps * DT:.1f} s"
        f" {drift.tolist()} m, velocity {vel.tolist()} m/s"
    )

    assert drift.abs().max().item() < 1e-3
    assert abs(vel[2].item()) < 1e-3


def test_gravity_alone_gives_free_fall(drone):
    """Control for the hover test: with minimum thrust the drone must fall at nearly g.

    Guards against the hover test passing because gravity was never switched on. Rotors sit at
    their 0.1 N minimum, so the expected acceleration is -g + 0.4 / m. Tolerance 1e-3 relative.
    """
    sim, robot = drone
    steps = 50
    mass, _, _ = vehicle_inertial_properties(robot)
    command = put_at_rest(robot, (0.1,) * 4)

    set_world_gravity((0.0, 0.0, -GRAVITY))
    try:
        step(sim, robot, command, steps)
        vel = robot.data.root_lin_vel_w.torch[0].detach().cpu()
    finally:
        set_world_gravity((0.0, 0.0, 0.0))
    expected = (-GRAVITY + 0.4 / mass) * steps * DT
    print(f"[PHASE2] free fall: vz {vel[2].item():.6f} m/s (expected {expected:.6f})")

    assert vel[2].item() == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize("start_thrust, target_thrust, tau", [(1.0, 4.0, TAU_INC), (4.0, 1.0, TAU_DEC)])
def test_motor_step_response(drone, start_thrust, target_thrust, tau):
    """A step in the command moves thrust toward its target with the configured time constant.

    The motor model is first order in rotor speed w, with thrust = k w^2. With the stock
    settings (discrete mixing factor, RK4), one step multiplies the speed error by
    R = 1 - x + x^2/2 - x^3/6 + x^4/24 with x = dt / (dt + tau). The applied thrust is compared
    with k (w_target - e0 R^n)^2 at each of 30 steps, to 1e-4 relative (float32 on a squared
    quantity).

    R is the RK4 approximation of exp(-x), so the response is an exponential with a time
    constant of about dt + tau, not tau: 0.06 s for the rising 0.05 s setting and 0.015 s for
    the falling 0.005 s setting. That is the upstream motor model's behaviour and is printed
    here, not corrected. The effective constant is checked against dt + tau to 1 %, which
    covers the RK4 error at the larger step ratio (0.3 % at x = 2/3).
    """
    sim, robot = drone
    steps = 30
    put_at_rest(robot, (start_thrust,) * 4)
    command = torch.full((1, 4), target_thrust, dtype=torch.float32, device=robot.device)

    applied = step(sim, robot, command, steps)

    x = DT / (DT + tau)
    ratio = 1.0 - x + x**2 / 2.0 - x**3 / 6.0 + x**4 / 24.0
    speed_start = math.sqrt(start_thrust / THRUST_CONST)
    speed_target = math.sqrt(target_thrust / THRUST_CONST)
    for n, thrust in enumerate(applied, start=1):
        speed = speed_target - (speed_target - speed_start) * ratio**n
        assert thrust.tolist() == pytest.approx([THRUST_CONST * speed * speed] * 4, rel=1e-4), f"step {n}"

    effective_tau = -DT / math.log(ratio)
    print(
        f"[PHASE2] motor {start_thrust} -> {target_thrust} N: configured tau {tau} s,"
        f" effective time constant {effective_tau:.5f} s, thrust after {steps} steps {applied[-1][0].item():.5f} N"
    )
    assert effective_tau == pytest.approx(DT + tau, rel=1e-2)
