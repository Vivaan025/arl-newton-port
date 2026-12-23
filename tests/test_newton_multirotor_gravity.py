"""Phase 2: the ported drone under gravity, against hand calculations.

Same drone and settings as ``test_newton_multirotor_dynamics.py``, with scene gravity of
-9.81 m/s^2 set in the simulation config, which is how the drone tasks set it.

Run this file in its own pytest process: it starts its own simulation at import.
"""

from drone_test_utils import DT, newton_sim_cfg

from isaaclab.test.utils import launch_test_simulation

GRAVITY = 9.81
SIM_CFG = newton_sim_cfg(gravity=(0.0, 0.0, -GRAVITY))
launch_test_simulation(SIM_CFG, device=SIM_CFG.device)

import pytest
from drone_test_utils import put_at_rest, spawn_drone, step, vehicle_inertial_properties


@pytest.fixture(scope="module")
def drone():
    """One Newton multirotor with pinned motor parameters, shared by every test in this module."""
    yield spawn_drone(SIM_CFG)


def test_gravity_alone_gives_free_fall(drone):
    """Control for the hover test: with minimum thrust the drone must fall at nearly g.

    Guards against the hover test passing because gravity is not acting at all. Rotors sit at
    their 0.1 N minimum, so the expected acceleration is -g + 0.4 / m. Tolerance 1e-3 relative.
    """
    sim, robot = drone
    steps = 50
    mass, _, _ = vehicle_inertial_properties(robot)
    command = put_at_rest(robot, (0.1,) * 4)

    step(sim, robot, command, steps)
    vel = robot.data.root_lin_vel_w.torch[0].detach().cpu()
    expected = (-GRAVITY + 0.4 / mass) * steps * DT
    print(f"[PHASE2] free fall: vz {vel[2].item():.6f} m/s (expected {expected:.6f})")

    assert vel[2].item() == pytest.approx(expected, rel=1e-3)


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

    step(sim, robot, command, steps)
    drift = robot.data.root_pos_w.torch[0].detach().cpu() - start
    vel = robot.data.root_lin_vel_w.torch[0].detach().cpu()
    print(
        f"[PHASE2] hover: thrust per rotor {hover_thrust:.6f} N, drift after {steps * DT:.1f} s"
        f" {drift.tolist()} m, velocity {vel.tolist()} m/s"
    )

    assert drift.abs().max().item() < 1e-3
    assert abs(vel[2].item()) < 1e-3
