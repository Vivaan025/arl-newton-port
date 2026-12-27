# Phase 6 report: navigation task with obstacles

Status: done with one training seed per variant. The task runs on Newton and matches PhysX in
a scripted flight: same scene, drone state within 0.35 mm before the first collision, depth
images within 6 mm away from object edges, first collision in the same policy step for 14 of
16 drones and one step apart for the other two. Trained with the same obstacles, Newton and
PhysX end at the same reward and collision rate. Seeds 2 and 3 were not completed.

## Tasks

| Task id | Engine | Obstacles | Source |
|---|---|---|---|
| `IsaacContrib-Navigation-3DObstacles-ARL-Robot-1` | PhysX | stock (dynamic, pinned by PhysX settings) | Isaac Lab |
| `IsaacContrib-Navigation-3DObstacles-ARL-Robot-1-KinematicObstacles` | PhysX | kinematic | this repo |
| `IsaacContrib-Navigation-3DObstacles-ARL-Robot-1-Newton` | Newton, 4 substeps | kinematic | this repo |

Both new tasks subclass the stock `FloatingObstacleEnvCfg` and use the stock agent configs.
Observations (80, of which 64 are the depth latent), actions (3), rewards, terminations,
curriculum and events are unchanged.

## Differences from the stock task

1. Obstacles and walls are kinematic bodies. The stock task spawns them as dynamic bodies and
   pins them with `max_linear_velocity=0`, `disable_gravity` and damping. Newton does not apply
   those settings: with the stock config the walls ended 44 m below their start after 3 s and
   the drones were pushed down or reset. Kinematic bodies stay where the reset event writes
   them on both engines.
2. On stock PhysX the pinned boxes are not exactly fixed: overlapping boxes push each other
   apart after placement (walls about 0.1 m, obstacles up to 0.71 m in 3 s). Kinematic
   obstacles do not move at all, so the kinematic layout differs slightly from the stock one.
   The kinematic PhysX task exists to separate this change from the change of engine.
3. Newton task only: the drone is `NewtonMultirotor`, physics is `NewtonCfg` with the MJWarp
   solver and 4 substeps (Phase 4), and the physics material is the backend-neutral
   `RigidBodyMaterialBaseCfg` with the stock friction values.
4. Newton task only: the factory picks Newton's implementations of the obstacle collection,
   the contact sensor and the depth ray-caster camera. No config change was needed for these.

## Inspection (2 environments, 30 zero-action steps)

`scripts/phase6_inspect.py`. Results: `results/p6_*.json`, `results/p6k_*.json`.

| Run | Result |
|---|---|
| PhysX, stock | runs; obstacles drift as in difference 2 |
| Newton, drone only | runs; drone displacement 2.68 m against 2.67 m on PhysX |
| Newton, stock obstacles | builds; obstacles fall (difference 1) |
| Newton, kinematic obstacles, all sensors | runs; obstacle displacement 0 |
| PhysX, kinematic obstacles, all sensors | runs; obstacle displacement 0 |

With kinematic obstacles on both engines after 30 steps: drone displacement
(2.67236, 0.20560, -0.78475) m on Newton against (2.67235, 0.20562, -0.78476) m on PhysX; depth
minimum 0.28343 against 0.28348 m; depth mean 2.73708 against 2.73727 m.

## Scripted-flight parity

`scripts/nav_parity.py` and `scripts/nav_compare.py`. Newton task against the kinematic PhysX
task, 16 environments, seed 0, action (1, 0, 0) (2 m/s straight ahead) for 99 policy steps of
0.1 s. Results: `results/nav_newton.npz`, `results/nav_physx_kinematic.npz`,
`results/nav_parity_report.md`. An environment is compared up to the step before its first
reset on either engine.

### Scene after reset

Obstacle positions, drone start positions and target commands are identical (difference 0).

### Drone state before the first collision

| Up to step | Drones not yet reset | max position [m] | max orientation [rad] | max lin. vel. [m/s] | max ang. vel. [rad/s] |
|---|---|---|---|---|---|
| 1 | 16 | 3.1e-05 | 6.8e-06 | 1.7e-06 | 2.7e-04 |
| 10 | 16 | 1.2e-04 | 6.4e-05 | 1.3e-04 | 3.7e-04 |
| 20 | 10 | 2.3e-04 | 8.0e-05 | 1.4e-04 | 3.7e-04 |
| 50 | 2 | 3.5e-04 | 9.0e-05 | 2.3e-04 | 3.7e-04 |

Largest per-step reward difference over the same steps: 6.8e-05.

### Depth images

480 x 270 pixels, 4 environments, steps 1, 5, 10, 15, 20, 30.

- Median pixel difference 0.02 to 0.06 mm.
- 11 to 23 pixels of 518,400 per step differ by more than 1 cm, up to 8.2 m. All of them lie
  on an object edge (depth range over the 3 x 3 neighbourhood above 0.1 m), where a
  sub-millimetre pose difference changes which object the ray hits.
- Excluding those, the largest difference is 6.4 mm.

### Collisions

First collision in the same policy step for 14 of 16 drones. Drones 1 and 8 collide in step 18
on PhysX and step 19 on Newton. Collision terminations over the whole run: 43 on Newton, 44 on
PhysX (after the first reset the runs are no longer comparable).

The contact force seen by the collision check, per physics step (0.01 s), shows why:

| First physics step with contact, Newton against PhysX | Drones |
|---|---|
| same | 10 (0, 3, 4, 5, 7, 9, 10, 13, 14, 15) |
| one later | 3 (1, 8, 11) |
| one earlier | 3 (2, 6, 12) |

- The engines detect the same impact at most one physics step apart, about 2 cm of travel at
  2 m/s, with no bias in direction. For drones 1 and 8 the impact fell on the boundary between
  two policy steps: last physics step of step 18 on PhysX, first physics step of step 19 on
  Newton.
- Peak contact force at the first collision: 62 to 281 N on Newton, 9 to 201 N on PhysX. The
  termination threshold is 1 N, so no collision is missed on either engine.
- The force profiles differ. PhysX reports one or two steps of large force and then zero.
  Newton reports a decaying force over about three steps followed by several steps below 5 N.
  This does not change when the episode ends. It would matter to a reward or observation that
  used the force value; this task has none.

The cause of the one-step difference was not traced into either engine's collision code.

## Training

Smoke run, Newton task, 64 environments, 5 iterations: completed, 5.9 s
(`results/p6_smoke_train.log`).

Timing, 1024 environments, 20 iterations, one run at a time on an otherwise idle GPU
(`results/p6_timing_newton_alone.log`, `results/p6_timing_physx_alone.log`):

| | Newton | PhysX, stock task |
|---|---|---|
| Time per iteration | 4.3 s | 5.4 s |
| Steps per second | 5,730 | 4,560 |
| Collision fraction at iteration 20 | 0.31 | 0.31 |

### Comparison

rsl_rl PPO, 1024 environments, 1500 iterations, seed 1, one run per variant. Logs:
`results/p6_train_nav_*_seed1.log`. Figures are means over the last 50 iterations unless stated.

| Quantity | Newton | PhysX, kinematic obstacles | PhysX, stock |
|---|---|---|---|
| Mean reward | 34.58 | 34.11 | 31.37 |
| Mean reward, iterations 1000 to 1499 | 33.49 | 33.78 | 31.30 |
| Episodes ending in a collision | 26.2 % | 25.5 % | 26.4 % |
| Episodes reaching the time limit | 73.8 % | 74.5 % | 73.7 % |
| Mean episode length (of 100) | 86.3 | 85.6 | 85.8 |
| Obstacle curriculum level | 6.04 | 5.58 | 4.82 |
| Obstacle curriculum level, iterations 1000 to 1499 | 5.84 | 5.55 | 4.98 |
| Logged position error (m) | 1.164 | 1.176 | 1.192 |
| Steps per second, median | 5,720 | 5,150 | 4,640 |
| Training time (s) | 6,445 | 7,168 | 7,961 |

- All three runs completed without errors and learned the task.
- With the same kinematic obstacles, Newton and PhysX agree: reward within 1.4 % at the end and
  within 1 % over the last 500 iterations, collision rate within 0.7 percentage points.
- The stock PhysX run ends with about 9 % less reward and a lower curriculum level than both
  kinematic runs. On this one seed the gap follows the obstacle change (difference 2 above),
  not the engine. One seed per variant cannot separate either reading from run-to-run noise.
- Newton was 24 % faster than stock PhysX and 11 % faster than kinematic PhysX.

Seeds 2 and 3 were started on 2026-12-24 and stopped from outside within a minute of each other
at about 00:06 on 2026-12-25 (server time), with no error in their logs; Newton seed 2 had
reached iteration 338. They were not rerun. `results/p6_train_nav_*_seed{2,3}.log` are those
partial logs.

## Not done

- Training seeds 2 and 3. The comparison rests on one seed per variant.
- A trained policy flown on both engines (the Phase 5 cross-check, for this task).
- The viewer: a Newton run with `--viz viser` was started on 2026-12-24; what it showed was not
  recorded.
- The one-step collision timing difference is measured but not traced to its cause.
- Only kinematic obstacles were compared in the scripted flight. Newton against the stock PhysX
  task is compared through training only.
- rl_games and skrl configs are registered and untested.

Disk: 224 GB free, 88 % used.
