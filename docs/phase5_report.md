# Phase 5 report: training comparison

Status: done. Training matches on reward, episode length and crashes. Newton-trained policies end
less precise in position; a cross-check shows this is a property of the trained policies and not
of the Newton environment. Why training lands there is not explained. At the default 1500
iterations the gap is 0.9 cm instead of 2.6 cm (one seed; see "Longer training").

## Runs

Same settings on both backends: rsl_rl PPO, 4096 environments, 500 iterations, seeds 1, 2, 3,
24 steps per environment per iteration.

| Backend | Task | Runs | Logs |
|---|---|---|---|
| PhysX | `IsaacContrib-TrackPositionNoObstacles-ARL-Robot-1` | `baseline_seed1..3` (2026-12-22) | `IsaacLab/seed1..3.log` |
| Newton, 4 substeps | `...-ARL-Robot-1-Newton` | `newton_seed1..3` (2026-12-23) | `results/phase5_newton_seed1..3.log` |

## Results (seeds 1, 2, 3)

| Quantity | PhysX | Newton |
|---|---|---|
| Mean reward, iteration 1 | 21.86, 20.61, 20.67 | 21.57, 20.77, 20.55 |
| Crash fraction, iteration 1 | 0.556, 0.571, 0.558 | 0.556, 0.571, 0.558 |
| Mean reward, iteration 100 | 183.28, 178.41, 181.71 | 184.26, 178.81, 181.04 |
| Mean reward, iteration 200 | 190.39, 190.38, 190.02 | 189.45, 189.54, 189.26 |
| Mean reward, mean of last 50 iterations | 190.90, 191.10, 190.78 | 190.26, 190.59, 190.48 |
| First iteration with reward >= 150 | 40, 25, 31 | 26, 25, 24 |
| Episode length from iteration 50 | 50.0 (the maximum) | 50.0 |
| Crash fraction from iteration 50 | 0 | 0 |
| Position error, iteration 200 (m) | 0.073, 0.080, 0.083 | 0.096, 0.127, 0.089 |
| Position error, iteration 300 (m) | 0.047, 0.054, 0.053 | 0.077, 0.076, 0.073 |
| Position error, mean of last 50 iterations (m) | 0.034, 0.037, 0.026 | 0.056, 0.060, 0.074 |
| Steps per second, median after iteration 10 | 236,000, 223,000, 207,000 | 295,000, 293,000, 292,000 |
| Training time (s) | 223, 225, 229 | 169, 170, 171 |

## Reading

- The policy learns on Newton as it does on PhysX: same early behaviour, no crashes from
  iteration 50, full-length episodes, reward within 0.4 % at the end.
- Newton with four substeps trained about 25 % faster than PhysX on this machine. The PhysX
  speed varied between about 203,000 and 244,000 steps/s within a run.
- From iteration 200 on, the logged position error is higher on Newton in all three seeds,
  ending at 5.6 to 7.4 cm against 2.6 to 3.7 cm. The reward gap (about 0.5 of 190) is in the
  same direction. The cross-check below addresses it.

## Cross-check: one policy on both tasks

`scripts/eval_policy.py`, 4096 environments, seed 100 on both tasks (same start states and
targets), deterministic actions, 49 policy steps, seed-1 checkpoints at iteration 499. No
environment ended early in any run. Results: `results/eval_*.json`.

| Policy trained on | Flown on | Mean error at 1 s | at 2 s | at 4.9 s | 95th pct. at 4.9 s | Reward sum |
|---|---|---|---|---|---|---|
| PhysX | PhysX | 0.22782 m | 0.0455 m | 0.02763 m | 0.05316 m | 187.089 |
| PhysX | Newton | 0.22782 m | 0.0455 m | 0.02764 m | 0.05325 m | 187.089 |
| Newton | PhysX | 0.23692 m | 0.0861 m | 0.05369 m | 0.06363 m | 186.465 |
| Newton | Newton | 0.23692 m | 0.0861 m | 0.05369 m | 0.06361 m | 186.464 |

- Each policy scores the same on both backends: mean error agrees to about 0.01 mm, the 95th
  percentile to 0.1 mm, the worst single drone to 1.1 mm. The figures are close but not
  bit-identical, as expected from two different engines.
- This is closed-loop parity over 4096 different start states and targets with the stock
  randomised motor parameters, which the Phase 4 open-loop test did not cover.
- The gap seen in training belongs to the policies: the Newton-trained one holds 5.4 cm and the
  PhysX-trained one 2.8 cm, on either backend.

What is not explained is why all three Newton training runs produced the less precise policy.
The environments agree for trained policies; they were not compared in the states an untrained
or exploring policy visits (fast tumbling, falls to the crash height), where Phase 4 showed the
largest open-loop differences. Three seeds per backend cannot separate that from a difference in
training that happens to line up with backend. Only seed 1 of each backend was cross-checked.

## Resets during a run

Added 2026-12-31. Training resets every drone many times; the checks above start from a fresh
simulation or fly one episode. `scripts/reset_parity.py` drives 64 drones on each task with one
fixed sequence of random actions for 170 policy steps and logs the state, the thrust of each
motor and the reward after every step. Without a controller the drones tip over and fall below
the crash height, so every reset here is a crash reset; no drone reached the 50-step time-out.

| Run | Actions | Resets, Newton | Resets, PhysX | At the same step and drone |
|---|---|---|---|---|
| `reset_*` | uniform in +/- 0.3 | 839 | 839 | 839 |
| `reset_gentle_*` | uniform in +/- 0.02 | 682 | 682 | 682 |

Largest difference between the backends over the 64 drones, first episode against the later
ones (`results/reset_compare.txt`, `results/reset_gentle_compare.txt`):

| Quantity | At the reset | 5 steps on, episode 1 | 5 steps on, later episodes | 20 steps on, episode 1 | 20 steps on, later episodes |
|---|---|---|---|---|---|
| Position, +/- 0.3 | 0 | 2.2e-5 m | 1.4e-5 to 2.4e-5 m | | |
| Position, +/- 0.02 | 0 | 1.5e-5 m | 0.7e-5 to 2.6e-5 m | 4.7e-4 m | 3.6e-4 to 9.2e-4 m |
| Applied thrust, both | 0 | 0 | 0 | 0 | 0 |

- The state straight after a reset is identical on the two backends: position, orientation,
  velocities and thrust differ by exactly 0 in every episode.
- The flight after a mid-run reset differs between the backends by the same order as the
  flight from a fresh simulation: under a millimetre after 20 steps in every episode.
- So the reset path is not a source of the precision gap. The time-out reset was not exercised.

## Longer training: 1500 iterations

Added 2026-12-31. One run per backend with seed 1, 4096 environments and the task's default
1500 iterations, to see whether the precision gap at 500 iterations is still there
(`results/p5_long_*.log`; Newton 505 s, PhysX 690 s).

Position error logged during training, mean over 100 iterations:

| Iterations | Newton | PhysX |
|---|---|---|
| 400 to 499 | 5.7 cm | 3.8 cm |
| 500 to 599 | 5.5 cm | 2.9 cm |
| 900 to 999 | 4.8 cm | 3.8 cm |
| 1400 to 1499 | 5.0 cm | 4.3 cm |

Newton stays near 4.9 cm from iteration 700. PhysX is at its lowest, 2.9 cm, between
iterations 500 and 700 and rises again to 4.3 cm. The comparison at 500 iterations met PhysX
near its lowest point. Mean reward over the last 50 iterations: 190.68 on Newton, 191.11 on
PhysX.

The two final checkpoints flown on both tasks as in the cross-check above (4096 environments,
deterministic actions, error after 49 steps; `results/eval1500_*.json`):

| Policy | Flown on | Mean | Median | 95th percentile | Reward sum |
|---|---|---|---|---|---|
| PhysX-trained, 1500 iterations | PhysX | 4.15 cm | 3.96 cm | 5.88 cm | 187.233 |
| PhysX-trained, 1500 iterations | Newton | 4.15 cm | 3.96 cm | 5.88 cm | 187.234 |
| Newton-trained, 1500 iterations | PhysX | 5.02 cm | 5.01 cm | 5.59 cm | 186.777 |
| Newton-trained, 1500 iterations | Newton | 5.02 cm | 5.01 cm | 5.59 cm | 186.777 |

- Each policy again scores the same on both backends.
- The gap between the policies is 0.9 cm, against 2.6 cm at 500 iterations (2.76 and 5.37 cm).
- The Newton-trained policy has the smaller spread: its 95th percentile is below the
  PhysX-trained one's.
- This is one seed. The Newton-trained policy is still the less precise on average, and the
  reason is not known.

## Not done

- A policy played back and watched in the viewer.
- Training with no `--extra isaacsim`.
- Only rsl_rl was trained; rl_games and skrl configs are registered and untested.

Disk: 225 GB free, 88 % used.
