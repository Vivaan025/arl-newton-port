# Phase 5 report: training comparison

Status: training runs done and compared. One difference is unexplained and a cross-check for it
is written but not yet run, so this phase is not closed.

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
- **Unexplained:** from iteration 200 on, the logged position error is higher on Newton in all
  three seeds, ending at 5.6 to 7.4 cm against 2.6 to 3.7 cm. The reward gap (about 0.5 of 190)
  is in the same direction. Three seeds per backend with no overlap is not chance, but this
  comparison cannot say whether the Newton environment is harder to hold position in or the
  Newton runs are simply at an earlier point of the same slow late improvement.

## Cross-check, not yet run

`scripts/eval_policy.py` flies one checkpoint on either task with the same seed and reports the
distance to the target. Running the PhysX-trained and Newton-trained seed-1 policies on both
tasks gives four numbers. If each policy scores the same on both tasks, the environments agree
and the gap is a training effect; if both score worse on Newton, the environments differ and the
cause has to be found in the port.

## Not done

- A policy played back and watched in the viewer.
- Training with no `--extra isaacsim`.
- Only rsl_rl was trained; rl_games and skrl configs are registered and untested.

Disk: 225 GB free, 88 % used.
