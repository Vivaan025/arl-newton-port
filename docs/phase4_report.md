# Phase 4 report: parity with the PhysX original

Exit check: identical commands on both backends, differences reported at 0.5 s, 1 s and 5 s,
any first-step difference tracked down, and a judgement. Met, with one configuration change.

## Method

`scripts/parity_rollout.py` flies one drone open loop on either backend: gravity 9.81, dt 0.01 s,
motor parameters pinned to single values, motors started at hover thrust, 500 steps per
scenario. PhysX runs the original `Multirotor`; Newton runs `NewtonMultirotor`.
`scripts/parity_compare.py` differences the two logs. Raw data: `results/parity_*.npz`.

Commands and applied motor thrust are bit-identical between backends in all six scenarios, so
every difference below is in the rigid-body integration.

## Result with one Newton substep (first run)

| Scenario | Distance flown | Max position diff, 5 s | Max orientation diff, 5 s |
|---|---|---|---|
| hover | 0 m | 1.1e-5 m | 1.8e-8 rad |
| step (+20 % thrust) | 15.3 m | 2.9e-2 m | 5.5e-8 rad |
| pulse_roll | 102 m | 3.8e-1 m | 4.7e-3 rad |
| pulse_pitch | 101 m | 3.9e-1 m | 4.4e-3 rad |
| pulse_yaw | 0.17 m | 1.5e-4 m | 2.7e-3 rad |
| random | 110 m | 8.2e-1 m | 2.8e-1 rad |

Velocities after the first step agreed to 1e-8 everywhere, but in the random scenario position
already differed by 2.1e-5 m and orientation by 3.1e-4 rad after one step.

## The first-step difference

Per-step displacement was compared with velocity in each log.

- Newton: displacement = dt * v_new, to 5e-7 m. One semi-implicit Euler update per step.
- PhysX: displacement = 0.625 * dt * v_new when starting from rest (two independent steps gave
  0.625 and 0.6245).

0.625 = (1+2+3+4)/16 is what four equal sub-updates under a constant force give. The asset config
sets `solver_position_iteration_count=4` and `PhysxCfg` defaults to the TGS solver. The PhysX
source was not read; the attribution to TGS iterations rests on the arithmetic and on the test
below.

Prediction: Newton leads by 0.375 * dt * (velocity change). For the step scenario
0.375 * 0.01 * 7.737 = 2.90 cm; measured 2.92 cm.

## Result with four Newton substeps

| Scenario | Max position diff, 5 s | Max orientation diff, 5 s | Max lin. vel. diff | Max ang. vel. diff |
|---|---|---|---|---|
| hover | 1.1e-5 m | 1.8e-8 rad | 4.4e-6 m/s | 1.2e-8 rad/s |
| step | 3.4e-4 m | 3.0e-8 rad | 3.6e-4 m/s | 1.1e-8 rad/s |
| pulse_roll | 3.5e-3 m | 2.0e-4 rad | 2.4e-3 m/s | 2.4e-4 rad/s |
| pulse_pitch | 3.2e-3 m | 3.0e-4 rad | 1.8e-3 m/s | 1.4e-4 rad/s |
| pulse_yaw | 3.8e-5 m | 3.0e-4 rad | 1.5e-5 m/s | 1.7e-6 rad/s |
| random | 2.4e-2 m | 1.8e-2 rad | 3.4e-2 m/s | 2.8e-2 rad/s |

At 0.5 s and 1 s the random scenario differs by 7.6e-6 m and 1.8e-4 m in position, 1.1e-4 rad
and 5.4e-4 rad in orientation. Full tables: `results/parity_report_sub4.md`; one-substep tables:
`results/parity_report.md`.

First-step differences are now 1e-10 m and at most 9.4e-8 rad.

## Judgement

With four substeps the two backends agree to float32 round-off at hover and to 0.002 % to
0.004 % of distance flown in the step and pulse scenarios. The random scenario, a drone tumbling
at about 13 rad/s for 5 s and falling 108 m, ends 2.4 cm and 0.018 rad apart. Over the first 0.5 s of that scenario
the largest position difference is 7.6e-6 m.

The task therefore uses `num_substeps=4`. This is a parity choice, not an accuracy claim about
either engine.

## Open points

- The residual in the random scenario grows with time and was not decomposed. Candidates are
  the rotational update under fast tumbling (PhysX and MuJoCo treat the gyroscopic term
  differently) and float32 round-off amplified by the tumbling. It is not explained.
- The step scenario's velocity difference rose from 1.8e-4 to 3.6e-4 m/s when going from one to
  four substeps, while position improved 85-fold. Not investigated.
- The cost of four substeps in training speed is not measured here; Phase 5 reports it against
  the PhysX baseline's roughly 240,000 steps/s.
- The Phase 2 hand-calculation tests ran with one substep. Their expected values for position
  assume one update per step, so they are kept at one substep and test the asset, not the task
  setting.
- Parity was tested on GPU only, one drone, no contacts.

Disk: 225 GB free, 88 % used.
