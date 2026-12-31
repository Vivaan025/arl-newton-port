# Phase 7 report: Crazyflie

Status: done. The Crazyflie needs no port. Its model is identical on both backends, and free
fall, hover, climb and yaw agree to fractions of a millimetre. Two differences were found in
how it rotates after a push, one from the stock PhysX settings and one from Newton substeps.
The second one is a general property of forces applied through Isaac Lab on Newton and is
relevant beyond this drone.

## What the Crazyflie is in Isaac Lab v3.1.0

`CRAZYFLIE_CFG` (`isaaclab_assets/robots/quadcopter.py`) is a plain `ArticulationCfg`, not a
`Multirotor`: a body, four propeller bodies on revolute joints, no thruster model. It already
carries a `NewtonArticulationCfg`. No registered task uses it (`Isaac-Quadcopter-Direct-v0` was
removed upstream before this tag). Its one user is `isaaclab demo zoo`, which runs on both
backends and holds the drone up by pushing on the propeller bodies through the wrench composer.

So nothing was ported. `scripts/crazyflie_parity.py` uses the stock config and the demo's way
of applying force, and compares the motion between backends.

## Method

One drone, dt 0.01 s, gravity on, forces along each propeller body's z axis, no motor model.
Scenarios of 5 s: free fall, hover, +20 % climb after 1 s, a 0.1 s +20 % push on each
propeller in turn, a 0.1 s yaw torque, random forces. Newton uses MJWarp with 4 substeps unless
stated. Results: `results/cf_*.npz`, `results/cf_*.log`, `results/cf_parity*.md`.

Each scenario starts from a reset written twice with one force-free step in between. With a
single reset write, the first step after a tumbling scenario started with an uncommanded
angular velocity of about 2 rad/s on PhysX. The cause was not established: the suspected stale
propeller poses measured as zero. The double write removes the effect, and every scenario then
starts identically on both backends (first-step differences of order 1e-10 m).

## Model

Identical: body and joint names, body masses (0.025 kg body, 0.0008 kg per propeller, 0.0282 kg
total), inertias to 2e-12 kg m^2, centre-of-mass offsets, default joint speeds.

## Stock config on both backends

Largest difference over 5 s.

| Scenario | Distance flown | Position | Orientation |
|---|---|---|---|
| free fall | 122.7 m | 1.3e-04 m | 3.1e-04 rad |
| hover | 0 m | 2.8e-05 m | 4.3e-05 rad |
| climb | 15.7 m | 4.3e-04 m | 1.8e-04 rad |
| yaw torque | 0 m | 7.6e-03 m | 1.1e-02 rad |
| push on one propeller | 139 m | 52 m | 3.1 rad |

The push scenarios diverge because the rotation it starts decays at different rates:

| Rotation rate after the push [rad/s] | 0.6 s | 1.0 s | 2.0 s | 5.0 s |
|---|---|---|---|---|
| Newton, 4 substeps | 2.72 | 1.87 | 0.73 | 0.04 |
| PhysX, stock | 2.84 | 2.79 | 2.66 | 2.33 |

After the push the drone is torque-free, so the rate should hold.

## Difference 1: PhysX defaults in the stock config

`CRAZYFLIE_CFG` does not set PhysX damping or velocity limits, so the PhysX defaults apply:

- Angular damping of 0.05 per second on every body. Over 4.4 s that predicts a factor of 0.80;
  measured 0.82 for the body rotation, 0.80 for the propeller speeds, 0.83 for the yaw rate.
- The propeller joint speed is cut from the configured 200 rad/s to 99.9 rad/s on the first
  step. Newton holds 200 rad/s.

`ARL_ROBOT_1_CFG` sets both dampings to 0 and raises the limits, which is why this did not
appear in Phases 4 and 6. With `--physx_no_damping` the PhysX rotation rate holds: 2.85, 2.82,
2.85, 2.82 rad/s at the times above.

## Difference 2: body-frame forces and Newton substeps

On Newton with 4 substeps the roll and pitch rate decays with a time constant of 1.08 s. Yaw
does not decay. It is not the spinning propellers (same decay with them at rest) and not the
integrator (same with `rk4`).

Explanation: Isaac Lab passes each force to Newton once per 0.01 s step as a fixed world-frame
vector, and the solver holds it for all substeps. A force given in a body frame therefore keeps
its old direction while the body turns during the later substeps; averaged over 4 substeps the
lag is 0.375 dt. The Crazyflie's thrust acts at the propellers, 1.9 cm above the centre of
mass, so the lagging thrust gives a torque opposing the rotation.

- Predicted time constant, from thrust m g = 0.277 N, lever 0.0186 m, lag 0.00375 s and a roll
  inertia of 2.1e-5 kg m^2: 1.09 s. Measured: 1.08 s.
- Rotation about the thrust axis does not misalign the thrust, which matches yaw not decaying.
- With 1 substep there is no later substep. Measured rotation rate with `--newton_substeps 1`:
  2.85, 2.82, 2.85, 2.83 rad/s, against 2.85, 2.82, 2.85, 2.82 on PhysX without damping.

The explanation was not checked against the Newton manager's source; it rests on the
prediction and the 1-substep result.

## On equal terms

Propellers at rest, PhysX damping off.

| Scenario | Newton 4 substeps: position | orientation | Newton 1 substep: position | orientation |
|---|---|---|---|---|
| free fall, 122.7 m | 1.3e-04 m | 1.1e-08 rad | 1.8e-01 m | 1.5e-08 rad |
| hover | 1.3e-05 m | 3.5e-15 rad | 2.6e-05 m | 3.2e-15 rad |
| climb, 15.7 m | 1.7e-05 m | 1.9e-08 rad | 2.9e-02 m | 1.3e-08 rad |
| yaw torque | 1.5e-05 m | 3.4e-04 rad | 4.1e-05 m | 4.4e-04 rad |
| push on one propeller | 52 m | 3.1 rad | 0.35 m over 98 m | 3.9e-02 rad |

Neither setting matches PhysX everywhere. Four substeps give the right translation and damp
rotation driven by off-centre body-frame forces. One substep gives the right rotation and
brings back the translation lead of Phase 4 (2.9 cm on the climb).

## What this means for the ARL Robot 1 port

- Its rotation is not affected. `NewtonMultirotor` applies the combined thrust and torque at the
  base body, whose centre of mass is the vehicle's, so the lagging thrust has no lever arm.
  Phase 4 measured this: after a roll or pitch pulse the rate held and matched PhysX to
  2e-4 rad/s over 5 s.
- Its translation is not affected either. PhysX also holds a force in one world direction for
  its single 0.01 s step, so both engines apply the same thrust vector for the same time. The
  lag is only between that vector and the body poses of the later Newton substeps, and it
  matters only where a lever arm is taken from those poses. It therefore does not explain the
  2.4 cm residual of the tumbling scenario in Phase 4, which stays unexplained.
- Re-aiming the thrust every substep would make Newton more accurate than PhysX, not closer
  to it. Reasoned from the code, not tested.

## Upstream status

The substep finding was reported to Isaac Lab as issue #9968, with a standalone reproduction
(https://github.com/Vivaan025/newton-substep-wrench-repro) that shows it on `main` and on
v3.1.0. The cause was confirmed in the source: the asset rotates the body-frame wrench once per
step and the backend restores that world vector before every substep. It was fixed on `main`
on 2026-12-30 in pull request #10004 (commit `565148a38`), which rotates body-frame wrenches
with the current body pose on every substep. v3.1.0, which this port targets, does not have
the fix, so the advice below still applies there.

## For users

- On Newton with more than one substep, a force given in a body frame and applied away from
  the centre of mass acts as if its direction were sampled once per step. Rotation it should
  not affect is damped. Apply thrust at the centre of mass with an explicit torque, as
  `NewtonMultirotor` does, or use one substep and accept the translation difference.
- For Crazyflie parity between backends, set PhysX angular damping to 0 and raise the joint
  velocity limit, or expect the PhysX propellers to run at half the configured speed.

## Not done

- No thruster model or task for the Crazyflie; upstream has none at this tag to port.
- The reset effect on PhysX described under Method is worked around, not explained.
- The `rk4` case: upstream's fix (below) re-aims the force once per substep, not once per
  integrator stage, so some decay remains with that integrator.
- `random` differs by metres in every configuration; the forces are large enough to tumble the
  drone within the first second, and the runs were not analysed further.

Disk: 223 GB free, 88 % used.
