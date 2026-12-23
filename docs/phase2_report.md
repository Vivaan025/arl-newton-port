# Phase 2 report: checks against hand calculations

Date: 2026-12-23. Runs were done by the owner on the GPU server. Raw output:
`results/phase2_upstream_copy.log`, `results/phase2_dynamics.log`, `results/phase2_gravity.log`.
`results/phase2_tests.log` is the earlier run in which the two gravity tests failed.

Exit check: **met.** All 19 checks pass.

Setup: one drone on Newton, MJWarp solver, explicit Euler, dt = 0.01 s, one substep. Motor
parameters pinned (rise 0.05 s, fall 0.005 s, thrust constant 1e-5) so every expected value
is fixed in advance. Expected values use only rigid-body mechanics and the per-body mass and
inertia the simulation reports. Tolerances and their reasons are in each test's docstring.

## Results

| Check | Measured | Expected | Tolerance |
|---|---|---|---|
| Vehicle mass [kg] | 1.240000 | 1.24 | 1e-4 rel |
| Vehicle inertia x, y, z [kg m^2] | 0.013404, 0.014404, 0.013804 | same | 1e-4 rel |
| vz after 1 s of 8 N along body z [m/s] | 6.451608 | 6.451613 | 1e-3 rel |
| z after 1 s, against the discrete sum [m] | 3.258062 | 3.258064 | 1e-3 rel |
| z after 1 s, against F t^2 / 2m [m] | 3.258062 | 3.225806 | 1.5 % |
| Sideways drift in that run [m] | 6e-9 | 0 | 1e-5 |
| Roll rate after 0.5 s of 0.26 N m [rad/s] | 9.698591 | 9.698597 | 1e-3 rel |
| Pitch rate after 0.5 s of 0.26 N m [rad/s] | 9.025268 | 9.025270 | 1e-3 rel |
| Yaw rate after 0.5 s of 0.14 N m [rad/s] | 5.070995 | 5.070994 | 1e-3 rel |
| Largest rate about an undriven axis [rad/s] | 1.4e-7 | 0 | 1e-3 of driven |
| Free fall at minimum thrust, vz after 0.5 s [m/s] | -4.743710 | -4.743710 | 1e-3 rel |
| Hover at m g / 4 per rotor, drift after 5 s [m] | -1.93e-5 vertical, 6e-7 sideways | 0 | 1e-3 |
| Hover, vertical speed after 5 s [m/s] | -7.7e-6 | 0 | 1e-3 |
| Motor step 1 -> 4 N, thrust at each of 30 steps | matches formula | k (w_t - e0 R^n)^2 | 1e-4 rel |
| Motor step 4 -> 1 N, thrust at each of 30 steps | matches formula | same | 1e-4 rel |
| Ten copied methods against the checkout | identical | identical | exact |

The 1 % gap between the simulated height and F t^2 / 2m is the semi-implicit Euler
integrator at 100 steps, not an error: the simulation matches the discrete sum to 6e-7.

Signs and axes are right: each torque test drives one row of the allocation matrix and gets
rotation about that body axis only, in the positive direction, at the rate the vehicle
inertia about that axis predicts.

## Findings

- **Hover drift is 19 micrometres in 5 s**, consistent with float32 round-off in the
  thrust-weight balance.
- **The motor's effective time constant is the configured value plus one time step**: 0.060 s
  for the 0.05 s rise setting and 0.015 s for the 0.005 s fall setting. This comes from the
  upstream motor model's default "discrete approximation" mixing factor 1 / (dt + tau). It
  applies equally to the PhysX original, which uses the same `Thruster` class, so it does not
  affect parity. It does mean the fall response is three times slower than the config value
  suggests, which matters if these numbers are ever matched to a real motor.

## What failed

The first run switched gravity on mid-test by writing to the live Newton model, a method
taken from Isaac Lab's own Newton tests. It had no effect: the free-fall control showed the
drone rising at exactly the rate of minimum thrust alone, and the hover run climbed at
exactly g. The cause was not investigated; Isaac Lab's tests disable CUDA-graph capture and
this run did not, which is the likely difference. The tests now set gravity in the
simulation config, as the tasks do, and run in a separate process from the gravity-off tests.

Consequence for later phases: do not rely on changing gravity at run time on Newton (for
example a gravity-randomisation event) without checking that it takes effect.

## Not covered

- More than one environment, and resets through the environment's event manager (Phase 3).
- The stock, randomised motor parameters (exercised in Phases 3 to 5).
- Combined-axis rotation, where gyroscopic coupling and the integrator matter (Phase 4).

## Disk

`df -h ~` not re-read at the end of this phase; 225G free (88%) at the end of Phase 1, and
this phase wrote only a few log files.
