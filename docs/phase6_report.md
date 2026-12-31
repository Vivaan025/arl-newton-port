# Phase 6 report: navigation task with obstacles

Status: done with one training seed per variant. The task runs on Newton and matches PhysX in
a scripted flight: same scene, drone state within 0.35 mm before the first collision, depth
images within 6 mm away from object edges, first collision in the same policy step for 14 of
16 drones and one step apart for the other two. Trained with the same obstacles, Newton and
PhysX end at the same reward and collision rate. Seeds 2 and 3 were not completed. The three
trained policies flown on both engines collide at rates within 0.4 to 2.7 points of each other,
Newton lower each time; see "Trained policies flown on both engines".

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

## Trained policies flown on both engines

Added 2026-12-31. No training: the three seed-1 checkpoints (`model_1499.pt`) are each flown for
one episode on the Newton task and on the PhysX task with kinematic obstacles, by
`scripts/eval_nav_policy.py`. Both runs use the same seed, so the same start states, targets and
obstacle layouts. 1024 drones, deterministic actions, obstacle curriculum held at level 5 (the
policies ended training between 4.9 and 6.0), 99 of the 100 policy steps so that every early end
is a collision. "Arrived" is flying all 99 steps and finishing within 1.5 m of the target.

| Policy trained on | Seed | Collided, Newton | Collided, PhysX | Arrived, Newton | Arrived, PhysX | Same outcome |
|---|---|---|---|---|---|---|
| Newton | 100 | 24.3 % | 25.8 % | 75.2 % | 73.8 % | 909 of 1024 |
| Stock PhysX | 100 | 22.8 % | 25.5 % | 76.5 % | 74.0 % | 930 of 1024 |
| Kinematic PhysX | 100 | 26.5 % | 27.9 % | 73.1 % | 71.6 % | 927 of 1024 |
| Newton | 200 | 21.3 % | 23.8 % | 78.1 % | 75.5 % | 918 of 1024 |
| Stock PhysX | 200 | 21.6 % | 22.5 % | 78.0 % | 77.2 % | 931 of 1024 |
| Kinematic PhysX | 200 | 23.6 % | 25.8 % | 75.8 % | 73.6 % | 920 of 1024 |
| Stock PhysX, repeat | 100 | 24.2 % | 24.6 % | 75.5 % | 75.0 % | 938 of 1024 |

Drones that arrive finish 0.38 to 0.41 m from the target on both engines.

### A run does not repeat exactly on either engine

The last row repeats the second with nothing changed except that the trace was recorded. Each
engine compared with its own repeat:

| Compared | Collision rates | Drones with a different outcome |
|---|---|---|
| Newton, run 1 against run 2 | 22.8 % and 24.2 % | 81 |
| PhysX, run 1 against run 2 | 25.5 % and 24.6 % | 83 |
| Newton against PhysX, four combinations of the runs | | 85 to 94 |

So about 8 % of drones change outcome between two runs of one engine, and 8 to 9 % between the
engines. The policy steers from a depth image, and a small difference in the path is amplified:
the position difference between the engines has a median of 0.16 mm after the first policy
step, 4.9 mm after 20 and 42 mm after 40 (90th percentile 279 mm).

### Where the engines disagree

From the traces of the repeat run (position and contact force at every collision check):

- 45 drones collided only on PhysX and 41 only on Newton. At that step the two engines' drones
  were already apart: by more than 20 cm in 56 of the 86 cases and by less than 2 cm in 2.
  The disagreements are different paths, not one position judged differently.
- The contact force at the check that ended an episode has the same distribution: median
  54.5 N on Newton and 55.0 N on PhysX, minimum 1.01 N on both.
- Contacts below the 1 N threshold that did not end the episode: 2 drones on Newton, 4 on
  PhysX, of which 2 on each engine never collided afterwards.

### Collision size of the drone

`scripts/graze_test.py` places 801 drones at rest outside the back wall, level, 0.5 mm apart in
distance from the wall's outer face (50 to 450 mm), takes one physics step and reads the contact
force on every body. No policy and no flight.

| Yaw | Farthest drone with a contact force, Newton | PhysX |
|---|---|---|
| 0 deg | 249.5 mm | 250.0 mm (249.5 mm for a force above 1 N) |
| 45 deg | 353.5 mm | 353.5 mm |

- The drone's collision shape reaches the same distance on both engines, to within the 0.5 mm
  step: 250 mm ahead and 250 mm times the square root of 2 on the diagonal, a 0.5 m square.
- Every nearer drone has a force on both engines, and only `base_link` is ever in contact; the
  four propeller bodies never are.
- The force for the same overlap differs (largest 219 N on Newton, 116 N on PhysX at yaw 0),
  as in the scripted flight. Both are far above the 1 N threshold.

Files: `results/graze_*`.

### The remaining bias

Newton has the lower collision rate in all 7 pairs, by 0.4 to 2.7 points, 1.7 on average. Over
the 7 pairs, 407 drones collided only on PhysX and 288 only on Newton, which chance does not
explain. The size is the same as the change between two runs of one engine (1.4 points on Newton,
0.9 on PhysX). Its cause was not found: the checks above rule out the collision threshold, the
collision size of the drone, and a touch seen by one engine and missed by the other at the same
position. What is left is how the paths separate near obstacles, including the depth image at
object edges, where the scripted-flight comparison already showed the larger differences.

Files: `results/navpol_*` and `results/navtrace_*`.

## Not done

- Training seeds 2 and 3. The comparison rests on one seed per variant.
- The viewer: a Newton run with `--viz viser` was started on 2026-12-24; what it showed was not
  recorded.
- The one-step collision timing difference is measured but not traced to its cause.
- The 1.7-point lower collision rate on Newton for trained policies is measured but not explained.
  Each engine was repeated once; more repeats would give the size of the bias more exactly.
- Only kinematic obstacles were compared in the scripted flight. Newton against the stock PhysX
  task is compared through training only.
- rl_games and skrl configs are registered and untested.

Disk: 224 GB free, 88 % used.
