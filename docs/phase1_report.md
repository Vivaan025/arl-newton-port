# Phase 1 report: the ported class

Date: 2026-12-23. Runs were done by the owner on the GPU server; raw output is in
`results/inspect_newton.json`, `results/inspect_physx.json` and `results/spawn_newton.json`.

Exit check: **met.** The drone spawns on Newton, steps without errors, and reports the same
mass and inertia as the PhysX original.

## What was done

- `NewtonMultirotor`, on the Newton articulation, with `NewtonMultirotorData`. Ten methods are
  copied verbatim from the upstream `Multirotor` by `tools/build_newton_multirotor.py`; the
  backend plumbing is new.
- `ARL_ROBOT_1_NEWTON_CFG`: the upstream config with only `class_type` changed.
- `scripts/phase1_check.py` with an `inspect` mode (either backend) and a `spawn` mode.
- `tests/test_upstream_copy.py`, which diffs the copied methods against the checkout.
- Package laid out as Isaac Lab's external-project template does (`src/<package>/...`), after
  reading the generator's source. `pyproject.toml` with the task entry point follows in Phase 3.

## Verified by running

**Both backends build the same drone** (`inspect`, plain articulation, gravity off):

| | Newton | PhysX |
|---|---|---|
| Bodies, in order | base_link, back_left_prop, back_right_prop, front_left_prop, front_right_prop | same |
| Movable joints | 0 | 0 |
| Mass [kg] | 1.2 + 4 x 0.01 = 1.24 | same |
| Base inertia diagonal [kg m^2] | 0.013, 0.014, 0.013 | same (Iyy differs in the 8th digit) |
| Propeller inertia | 1e-6 isotropic | same |
| Propeller positions [m] | (+-0.1, +-0.1, 0) | same |
| Vehicle COM minus base-link COM | (0, 0, 0) | (0, 0, 0) |

This closes risk R1 from the Phase 0 report on both counts: Newton keeps the propellers as
bodies, and the vehicle centre of mass coincides with the base link's, so applying thrust at
the base link's centre of mass produces no parasitic torque on either backend.

**The ported drone flies** (`spawn`, 2 N commanded on every rotor, gravity off, 100 steps).
Checked by hand against the logged numbers:

- Step 1: every rotor applies its 0.1 N minimum, so F = 0.4 N. Expected vz = 0.4 / 1.24 x 0.01
  = 0.0032258 m/s. Logged: 0.0032258. The force reaches the body, on the right axis, against
  the full vehicle mass.
- Step 2: thrusts are (0.1, 0.1, 0.15414, 0.11970) N. The allocation matrix gives torques of
  (0.009599, 0.004477, -0.002411) N m. Divided by the vehicle inertia (0.013404, 0.014404,
  0.013804) and multiplied by dt, that is (0.0071614, 0.0031085, -0.0017466) rad/s. Logged:
  (0.0071614, 0.0031085, -0.0017466). All three axes agree in size and sign.
- After the motors settle (step 100) the applied thrusts are within 3e-5 N of 2 N and the
  angular velocity stops changing, as it should with no torque and no damping.

The drone tumbles in this run even though all four commands are equal. That is expected: the
stock config samples each rotor's time constant from a range, so the rotors spin up at
different rates and the transient has a net torque. Phase 2 pins those parameters.

## Inferred from reading code, not run

- The copied methods match the checkout: confirmed on the laptop against a copy of the
  source, but `test_upstream_copy.py` did not run on the server (see below).
- Behaviour with more than one environment, and resets through the environment's event
  manager. First exercised in Phase 3.

## What failed

- First `inspect` run crashed: Isaac Lab's default "all joints to 0" initial state raises on
  Newton when the articulation has no movable joints. Fixed in the script and, since the
  drone class would have hit it too, in `NewtonMultirotor._process_cfg` (difference 4 in the
  class docstring). The upstream class skips joint defaults for the same reason.
- `pytest` is not installed in the Isaac Lab environment, so the copy test did not run.
  The README now uses `uv run --with pytest ...`, which adds it for one command only.

## Observations to carry forward

- Newton warns that the four propellers have "a possibly invalid inertia tensor of {1, 1, 1}"
  in the USD and substitutes a small-sphere value. The substituted value (1e-6) is what
  PhysX reports too, so the backends agree; it is a property of the asset, not of the port.
- Upstream quirks kept for parity (listed in the class docstring): motors start and reset at
  zero thrust, the thrust target resets to the rps number, the initial-thrust range check
  never runs.
- Newton captured a CUDA graph of the step in the `spawn` run with the thrust written from
  Python outside it. Thrust still arrived correctly at every logged step.

## Deviations from the brief so far

- The repository is edited on the owner's laptop and pulled on the server; the owner commits
  and runs everything. The agent has read-only access inside `drone-ws/`.
- Phase 0 reading was targeted for the two large articulation classes and the MDP terms, not
  line by line. The joint-default crash is the cost of that.
- Commands carry `--extra isaacsim` so that `uv` does not remove Isaac Sim between runs.
  Running the Newton task with no Isaac Sim extra still has to be shown in Phase 3.
- Scope widened by the owner: the obstacles task is required, and all drone assets are in.

## Disk

`df -h ~`: 1.8T size, 1.5T used, 225G free, 88% at the start of Phase 0 and at the end of
Phase 1. The Phase 0 report omitted this figure.
