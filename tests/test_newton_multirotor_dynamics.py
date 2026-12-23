"""Phase 2: the ported drone's motion against hand calculations, gravity off.

One drone on Newton (MJWarp, dt = 0.01 s, one substep). The motor parameters, which the stock
config samples at random per rotor, are pinned to single values so that every expected number
can be written down in advance.

Each test puts the drone back at rest at the origin and sets the motor state directly, so a
test that needs a constant thrust gets one from the first step instead of a motor transient.

Expected values come from rigid-body mechanics and from the masses and inertias that the
simulation reports per body; nothing is fitted to the simulated motion. Tolerances are stated
with each check. Numbers worth reading are printed with a ``[PHASE2]`` prefix (run with ``-s``).

Run this file in its own pytest process: it starts a simulation at import, and the gravity
tests in ``test_newton_multirotor_gravity.py`` need a different one.
"""

import math

from drone_test_utils import DT, TAU_DEC, TAU_INC, THRUST_CONST, newton_sim_cfg

from isaaclab.test.utils import launch_test_simulation

SIM_CFG = newton_sim_cfg(gravity=(0.0, 0.0, 0.0))
launch_test_simulation(SIM_CFG, device=SIM_CFG.device)

import pytest
import torch
from drone_test_utils import put_at_rest, spawn_drone, step, vehicle_inertial_properties


@pytest.fixture(scope="module")
def drone():
    """One Newton multirotor with pinned motor parameters, shared by every test in this module."""
    yield spawn_drone(SIM_CFG)


# Rotor order: back_left, back_right, front_left, front_right. Sign patterns that excite one
# body axis each, read off the rows of the allocation matrix.
AXIS_PATTERNS = {
    "roll": (0, (-1.0, -1.0, 1.0, 1.0)),
    "pitch": (1, (-1.0, 1.0, 1.0, -1.0)),
    "yaw": (2, (-1.0, 1.0, -1.0, 1.0)),
}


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
