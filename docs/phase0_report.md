# Phase 0 report: reconnaissance

Date: 2026-12-23. Source read: Isaac Lab `v3.1.0` (`ea68a5be7`), copied read-only from the
server checkout. No port code has been written and nothing was changed on the server.

Every statement below is from reading code unless it is marked **observed** (seen on the
server) or **open** (needs a run to settle).

## 1. Things the brief did not know

- **Isaac Sim is already installed** in `IsaacLab/.venv` (`isaacsim 6.3.0.0`). Observed.
  The "ask before installing" gate for Phase 4 is therefore already passed.
- **A PhysX baseline already exists.** Observed: three runs of the original task under
  `IsaacLab/logs/rsl_rl/arl_robot_1_track_position_state_based/`, named `baseline_seed1..3`,
  each 500 iterations at 4096 envs. Seed 1 ends at mean reward 190.85 and mean episode
  length 50.00 (the maximum: 5 s at a 10 Hz policy). This is the PhysX half of Phase 5.
- **The drone tasks have no ground and no obstacles.** The no-obstacle scene contains the
  robot and a sky light only. "Crash" is root height below -3 m. Contacts play no part in
  this task, which removes the biggest source of PhysX/Newton disagreement.

## 2. Backend dependencies of the drone code

| # | Where | What it uses | Newton equivalent |
|---|---|---|---|
| 1 | `multirotor.py:17` | Base class `isaaclab_isaacsim.assets.articulation.Articulation` | `isaaclab_newton.assets.articulation.Articulation`. Same public API (both derive from `BaseArticulation`). |
| 2 | `multirotor_data.py:7` | Base class Isaac Sim `ArticulationData` | Newton `ArticulationData`, same constructor signature `(root_view, device, backend_manager=)`. |
| 3 | `multirotor.py:335` | Replaces `self._data` after the parent built it | **Not safe on Newton.** The parent registers `self._data._bind_solver` as a solver-init callback (`articulation.py:3302`); replacing the object afterwards leaves the callback on the discarded one. The port must build its data class inside `_initialize_impl` instead. |
| 4 | `multirotor.py:566` | `root_view.apply_forces_and_torques_at_position(force, torque, position_data=None, is_global=False)` | The wrench composer. See section 3. |
| 5 | `multirotor.py:403` | Overrides `_process_actuators_cfg` to do nothing, so `self.actuators` is a plain dict subclass | Newton's `write_data_to_sim` calls `self.actuators.compute(dt)` and `.submit_commands()`, and `is_graphable` reads `self.actuators.is_graphable`. The dict has none of these. The port must supply them (no-ops, `is_graphable = False`). |
| 6 | `multirotor.py:299` | Overrides `write_data_to_sim` entirely | Side effect on PhysX: the inherited wrench composers are never flushed, so external-force events would be silently ignored. Not used by this task. The port can keep the composers working. |
| 7 | `multirotor.py:422-424` | Default root state as Warp `transformf` / `spatial_vectorf` | Backend-neutral; Newton's own `_process_cfg` does the same. |
| 8 | `multirotor.py:592` | Assumes the base link is body index 0 | Not guaranteed on Newton (body ordering can differ). The port should resolve `base_link` by name. |
| 9 | `arl_robot_1.py:13` | `PhysxRigidBodyCfg`, `PhysxArticulationCfg` spawn properties | Config only. The asset config already lists `NewtonArticulationCfg(self_collision_enabled=True)` next to the PhysX one, so upstream expects it to load on Newton. Linear and angular damping are 0 on PhysX, so there is no hidden drag to reproduce. |
| 10 | `track_position_state_based_env_cfg.py:232-240` | `PhysxRigidBodyMaterialCfg`, `PhysxCfg(...)`, `use_newton_actuators=False` | Replace physics with `NewtonCfg`, drop the PhysX material, keep `use_newton_actuators=False`. |

No backend dependency found in: `Thruster` / `ThrusterCfg` (pure torch), `ThrustAction`,
`MultirotorCfg`, and every MDP term the no-obstacle task uses (they all read state through
the backend-neutral `.torch` accessors: `root_pos_w`, `root_quat_w`, `root_lin_vel_w`,
`root_ang_vel_b`, `body_link_pose_w`).

## 3. Answers to the open questions in the brief

**How `WrenchComposer` works.** It holds body-frame and world-frame force/torque buffers per
`(env, body)`. With `is_global=False` and no positions, force and torque are body-frame and
act at the body's centre of mass. That is exactly what the PhysX call does
(`position_data=None`, `is_global=False`). On Newton, `write_data_to_sim` rotates the
composed wrench into the world frame using the link orientation and writes it to
`state.body_f` (`articulation.py:412-452`).

**Instantaneous or permanent.** Instantaneous. It is cleared right after each
`write_data_to_sim`, and thrust is recomputed every physics step. The Newton backend copies
`body_f` into a staging buffer and restores it before every solver substep
(`newton_backend.py:957-975`), so one write covers all substeps of that physics step.
The wrench is rotated to world once per physics step and held, which only matters if
`num_substeps > 1`. I propose `num_substeps = 1`.

**Step structure.** Physics dt 0.01 s, decimation 10, so the policy runs at 10 Hz and the
motor model advances at 100 Hz (`ThrusterCfg.dt = sim.dt`). The env loop calls
`apply_action` and `write_data_to_sim` before each of the 10 physics steps. On Newton the
backend can take over that loop inside a captured CUDA graph, but only when the action
manager and every asset report `is_graphable`. `ThrustAction` does not, and the port will
not either, so the ordinary Python loop is used. Same order of operations as PhysX.

**One rigid body or several.** Open. The thruster names (`back_left_prop` etc.) are resolved
with `find_bodies`, so on PhysX the four props are separate bodies of an articulation, and
`Multirotor` extends `Articulation`. The Newton articulation is the right base. What I
cannot tell from code is how the props are jointed in the USD and whether Newton keeps
them as bodies. See risk R1.

**Mass, inertia, COM, collision shapes under Newton.** Open. Needs the Phase 1 spawn script.

**`use_newton_actuators`.** It makes the spawn layer author Newton-native actuators for
joint actuator configs. `ThrusterCfg` is not a joint actuator; the task sets it to `False`
with the comment "ThrusterCfg ... has no Newton-native execution path". Keep `False`.

**Conventions.** Quaternions are `(x, y, z, w)` in both backends at this version
(`init_state.rot=(0,0,0,1)`). The task reads `root_lin_vel_w` (world) and `root_ang_vel_b`
(body) through the shared data API, which defines link versus COM quantities the same way
for both backends. Whether the two backends actually return equal numbers is a Phase 2/4
measurement, not something I will assume.

**Solver.** MJWarp: Isaac Lab's default Newton solver, reduced coordinates, a free joint for
the floating root, consumes `body_f`. Defaults: Euler integrator, 1 substep. The solver doc
is almost entirely about contact, which this task does not have.

**Kit-only features in the task config.** The dome light uses a Nucleus HDR texture and the
command term has `debug_vis=True`. Open whether either fails or is ignored under Newton.
`activate_contact_sensors=True` on the spawn is also open.

## 4. Proposed design

**Asset.** `NewtonMultirotor(isaaclab_newton.assets.articulation.Articulation)` with
`NewtonMultirotorData(Newton ArticulationData)` carrying the five thruster fields.

- Motor model and mixing are not copied. `Thruster`, `ThrusterCfg`, `MultirotorCfg`,
  `ThrustAction` and `ARL_ROBOT_1_CFG` are imported unchanged. The config is reused with
  `replace(ARL_ROBOT_1_CFG, class_type=NewtonMultirotor)`.
- The backend-neutral methods of the original `Multirotor` (thrust targets, buffer creation,
  thruster config processing, `_apply_actuator_model`, `_combine_thrusts`) are copied
  verbatim by `tools/build_newton_multirotor.py`, and `tests/test_upstream_copy.py` diffs
  them against the checkout. Importing the original instead is not possible: its data
  class pulls in `PhysxManager`, which imports `carb` and `omni.*` at module level, so the
  module only loads with Kit running. (Settled after this report was first written.)
- Rewritten, because they are backend plumbing: `_initialize_impl` (item 3), `reset`,
  `write_data_to_sim`, and the wrench application.
- Thrust application: `allocation_matrix @ thrusts`, then
  `instantaneous_wrench_composer.add_forces_and_torques_index(forces, torques, body_ids=[base], is_global=False)`,
  then the parent's `write_data_to_sim`, with a thruster collection whose
  `compute` / `submit_commands` are no-ops.

**Task.** `NoObstacleNewtonEnvCfg(NoObstacleEnvCfg)`, registered as
`IsaacContrib-TrackPositionNoObstacles-ARL-Robot-1-Newton` with the original agent configs.
Overrides: physics to `NewtonCfg(solver_cfg=MJWarpSolverCfg(...), num_substeps=1)`, PhysX
material removed, robot `class_type` swapped. Everything else inherited. A separate task
name is used instead of a physics preset because the asset class differs per backend.

**Package.** Hand-laid, since I cannot run the template generator on the server:

    pyproject.toml            # declares the "isaaclab.tasks" entry point
    arl_newton_port/
        assets/               # NewtonMultirotor, data class
        tasks/                # env cfg + gym.register
    scripts/                  # spawn check, open-loop parity driver
    tests/                    # Phase 2 checks
    docs/                     # reports

Isaac Lab's CLI discovers tasks through the `isaaclab.tasks` entry-point group, so the
package has to be visible to `IsaacLab/.venv`. I expect
`uv run --with-editable ../arl-newton-port isaaclab train ...` to do that without touching
the checkout. Open until you run it.

## 5. Risks

- **R1, prop bodies.** If the props hang off fixed joints and Newton merges fixed-jointed
  bodies into the base, `find_bodies` finds no thrusters and initialisation fails. Fix would
  be to take thruster names from the config instead of the body list. Related and more
  serious: PhysX applies the thrust at the *base link's* COM. If the props carry mass and
  the whole-vehicle COM differs from the base link COM, PhysX gets a small parasitic torque
  that a merged Newton body would not. That would show up at the first step of the parity
  test and must be reproduced, not tuned away.
- **R2, `uv run` and the Isaac Sim extra.** `uv run` syncs the environment to the extras
  named on that command. Running without `--extra isaacsim` may uninstall Isaac Sim from
  `.venv`, and the next PhysX run would reinstall it. Inferred from how uv works, not
  observed. Worth one deliberate test before alternating backends.
- **R3, integrator difference.** MJWarp's explicit Euler versus PhysX's TGS on a spinning
  free body can differ in gyroscopic terms. Expect agreement early and slow divergence;
  Phase 4 measures it.
- **R4, visual-only config.** Dome light texture, debug markers and contact-sensor
  activation may need to be switched off for Newton. Each one becomes a listed difference.
- **R5, asset download.** The USD comes from the Nucleus server and is cached under `/tmp`
  on first use. The PhysX runs already fetched it, so this is likely fine.

## 6. Effort

Roughly 300 lines of package code, 300 of tests, and two scripts. In runs on the server:
one spawn check, one test run, one 5-iteration smoke train, one parity pair (PhysX and
Newton), and three Newton training seeds of 500 iterations to match the existing baseline.
The uncertain part is R1; everything else is plumbing with a known shape.

## 7. Scope: every drone in Isaac Lab (owner decision, 2026-12-23)

The obstacles task is no longer a stretch goal. The target is every drone asset and drone
task in Isaac Lab `v3.1.0`. A search of `isaaclab_assets`, `isaaclab_tasks` and
`isaaclab_tasks_experimental` finds:

| Item | Kind | Status on Newton | Plan |
|---|---|---|---|
| ARL Robot 1 (`arl_robot_1.py`) | Multirotor asset | PhysX only | Phases 1-2 |
| `IsaacContrib-TrackPositionNoObstacles-ARL-Robot-1` | Task | PhysX only | Phases 3-5 |
| `IsaacContrib-Navigation-3DObstacles-ARL-Robot-1` | Task | PhysX only | Phase 6, now required |
| Crazyflie (`quadcopter.py`) | Asset config | Not yet read | Phase 7: read it, port if needed |

No other drone asset or registered drone task exists at this tag. The Crazyflie has an
asset config but I found no registered task that uses it; it is not a `Multirotor`, so it
may need little or nothing. That is unread and therefore open.

What the navigation task adds, from its imports only (the config is not yet read in full):

- `MultiMeshRayCasterCameraCfg` for depth. This is a ray-caster camera, not a rendered one,
  so it may not need a Newton renderer at all. Open.
- `ContactSensorCfg` for crash detection. Contacts between drone and obstacles start to
  matter, which is where PhysX and Newton differ most.
- A `RigidObjectCollection` of obstacles, reset per episode, with a density curriculum.
- `LeeVelControllerCfg`: the policy outputs velocity commands and a geometric controller
  turns them into thrust. The controller code is in `isaaclab_contrib/controllers`; its
  backend dependencies are unread.

Order stays: the no-obstacle port is verified first, because the navigation task sits on
the same drone class. I will read the navigation config in full during Phase 1 so that
anything it requires of the drone class is known before that class is final.

## 8. What I need from you to continue

1. Go-ahead to write Phase 1 code locally.
2. Your call on whether I may run read-only inspection commands over SSH inside
   `drone-ws/` (as I did for this report), or whether you prefer to run everything.
   Anything that uses `uv run` writes to `.venv` or caches, so I will leave all of those
   to you either way.
