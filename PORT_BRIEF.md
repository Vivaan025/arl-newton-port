# Brief: port Isaac Lab's ARL multirotor drone from Isaac Sim PhysX to Newton

You are picking up a self-contained porting project on a remote GPU server. This
document is everything you know about it; nobody has started the work. Read all
of it before running anything.

## 1. What this is and why it matters

Isaac Lab 3.1 ships two reinforcement-learning tasks for a quadrotor called ARL
Robot 1. Both only run on the PhysX physics backend inside Isaac Sim. Isaac Lab
prints this when they start:

    FutureWarning: Running on Isaac Sim (Kit) is deprecated in 3.1 and will be
    removed in 3.2 (PhysxCfg). Use Newton or OvPhysX physics, the OVRTX or
    Newton Warp renderer, and the Newton GL visualizer.

The owner of this work is starting a research project on very small neural
networks for vision-based drone navigation. They want the drone running on
Newton, Isaac Lab's default backend, which needs no Isaac Sim install, has a
browser-based viewer that works on a headless server, and is not being removed.

The port has to be trustworthy, not merely running. Research results will be
built on it, so a drone that flies with subtly wrong dynamics is worse than no
port. Most of the effort in this brief goes into proving the ported drone
behaves like the original, and into saying honestly where it does not.

## 2. What done looks like

Required:

1. A Newton version of the multirotor asset, in its own package, outside the
   Isaac Lab checkout.
2. A Newton version of the task `IsaacContrib-TrackPositionNoObstacles-ARL-Robot-1`,
   registered under a new task name, that trains with
   `uv run isaaclab train ...` and no Isaac Sim extra.
3. Unit checks that compare the ported drone's motion with hand calculations.
4. A parity report comparing the port with the original PhysX drone under
   identical thrust commands, with numbers.
5. A training comparison between the original task and the ported one.
6. A README with the exact commands to reproduce all of the above.

Stretch, only with the owner's go-ahead after 1 to 6:

7. A Newton version of `IsaacContrib-Navigation-3DObstacles-ARL-Robot-1`, which
   adds a depth camera and obstacle collisions.

## 3. Environment

Server: Ubuntu 24.04, one RTX 5090 (32 GB), NVIDIA driver 595.112.07, 62 GB RAM.
About 243 GB of disk was free when this was written, on a disk that is 87% full.

Workspace: `~/Documents/Coding/vivaan/drone-ws/`

| Path | What it is |
|---|---|
| `IsaacLab/` | Isaac Lab source at tag `v3.1.0` (commit `ea68a5be7`, detached HEAD). All line numbers in this brief refer to this commit. |
| `drone-sim/` | The owner's research repo. Not part of this task. Do not modify it. |
| `uv-cache/` | uv's package cache |
| `env.sh` | Session setup script |

Start every shell with:

    source ~/Documents/Coding/vivaan/drone-ws/env.sh

This sets `UV_CACHE_DIR` and activates a Python venv at `~/Documents/Coding/base`
whose only purpose here is to provide the `uv` binary (version 0.9.5). If your
prompt does not show `(base)` and `uv` is not found, you skipped this step.

Isaac Lab is driven with `uv run isaaclab <command>` from inside `IsaacLab/`. uv
keeps the project environment in `IsaacLab/.venv`. Every command prints

    warning: `VIRTUAL_ENV=...` does not match the project environment path `.venv` and will be ignored

which is expected and harmless.

Commands that have been run successfully on this machine:

    # Newton training works end to end
    uv run isaaclab train --rl_library rsl_rl --task Isaac-Cartpole-Direct \
        physics=newton_mjwarp --num_envs 16 --max_iterations 5

    # The same with the browser viewer (serves a web page on the server)
    uv run --extra viser isaaclab train --rl_library rsl_rl --task Isaac-Cartpole-Direct \
        physics=newton_mjwarp --num_envs 16 --max_iterations 2000 --viz viser

    # Listing tasks and the physics presets each one declares
    uv run isaaclab list_envs --show_presets --keyword ARL
    uv run python scripts/environments/list_envs.py --keyword ARL

`uv run isaaclab --help` lists these subcommands: benchmark, microbenchmark,
demo, example, leapp, list_envs, train, train_multigpu, play, zero_agent,
random_agent, teleop. It also lists `-n/--new` ("Create a new external project
or internal task from template") and `-p/--python`. None of the flags beyond the
ones shown above have been tried here; check `--help` before relying on one.

Extras are selected per command with `--extra <name>` placed before `isaaclab`,
and must be repeated on every later command that needs them. The Isaac Sim
extra is named `isaacsim` and resolves to `isaacsim[all,extscache]==6.3.0.0`
(`pyproject.toml` lines 185-186). Whether it has been installed in this
checkout yet is not known; check before assuming either way.

## 4. Rules for this machine

This is a shared account on a server that belongs to someone else, with other
people's projects next to this one.

- Work only inside `~/Documents/Coding/vivaan/drone-ws/`. Do not read into,
  modify or delete anything outside it. In particular leave
  `~/Documents/Coding/IsaacLab` and `~/Documents/Coding/IsaacSim` alone; they
  are an older, unrelated checkout.
- No `sudo`, no system packages, no upgrading uv, no edits to shell startup
  files, no global git config changes.
- Run `nvidia-smi` before any long job. If the GPU is in use by another
  process, say so and wait for the owner's instruction.
- Start long jobs with `nohup` and a log file so they survive a dropped SSH
  session. `tmux` and `screen` are not installed.
- Keep an eye on disk. Report `df -h ~` at the start and end of each phase.

Stop and ask the owner before any of these:

- Installing Isaac Sim (`--extra isaacsim`). It is a large download and running
  it means accepting NVIDIA's licence on a shared account.
- Changing any file inside the `IsaacLab/` checkout.
- Starting the stretch phase.
- Anything that would delete files you did not create.

## 5. Where the work goes

Create a new git repository at `drone-ws/arl-newton-port/`. Isaac Lab has a
template generator for external projects (`uv run isaaclab --new`); find out
what it produces and use it if it fits, since generated projects register their
tasks with Isaac Lab automatically. If it does not fit, say why and lay the
package out by hand.

Do not edit the Isaac Lab checkout. Put the ported drone class in your package,
reusing the original backend-neutral code by import or inheritance where you
can and copying only what you must change. Register your tasks under new names
(for example with a `-Newton` suffix) so the originals remain runnable for
comparison. If you conclude that a change to Isaac Lab itself is unavoidable,
keep it as a patch file in your repo, explain why, and ask first.

Commit in small steps with messages that say what changed and why.

## 6. What is already established

All of this was observed directly on the server at tag `v3.1.0`.

Tasks:

- `IsaacContrib-TrackPositionNoObstacles-ARL-Robot-1`: entry point
  `isaaclab.envs:ManagerBasedRLEnv`, config
  `isaaclab_tasks.contrib.drone_arl.track_position_state_based.config.arl_robot_1.no_obstacle_env_cfg:NoObstacleEnvCfg`,
  RSL-RL agent config `...arl_robot_1.agents.rsl_rl_ppo_cfg:TrackPositionNoObstaclesEnvPPORunnerCfg`.
- `IsaacContrib-Navigation-3DObstacles-ARL-Robot-1`: config
  `isaaclab_tasks.contrib.drone_arl.navigation.config.arl_robot_1.floating_obstacles_env_cfg:FloatingObstacleEnvCfg`.
- Both support rl_games, rsl_rl and skrl. Both show `(defaults) [default]` in
  the presets column, meaning they declare no selectable physics presets.
  Passing `physics=newton_mjwarp` fails with "did not match a selectable preset".
- Run without a selector and without Isaac Sim, the no-obstacle task prints the
  deprecation warning above and exits with "This environment requires Isaac Sim
  and Omniverse Kit. PhysX backend and Kit visualizer currently requires Isaac Sim."
- For contrast, `Isaac-Pendulum-MARL-Direct` declares four physics presets:
  `newton_mjwarp` (default), `isaacsim_physx`, `newton_kamino`, `ovphysx`. It is
  a working example of how a task declares several backends.

Drone code, in `source/isaaclab_contrib/isaaclab_contrib/assets/multirotor/`:

| File | Lines |
|---|---|
| `multirotor.py` | 620 |
| `multirotor_cfg.py` | 295 |
| `multirotor_data.py` | 104 |
| `__init__.py` | 46 |

A keyword search of `multirotor.py` for `physx|root_view|wp\.|isaacsim` finds
these backend-related lines and no others:

- 17: `from isaaclab_isaacsim.assets.articulation import Articulation` (the base class)
- 335: `self._data = MultirotorData(self.root_view, self.device, backend_manager=self._backend_manager)`
- 422-424: default root state converted to Warp arrays (`default_root_pose` as
  `wp.transformf`, `default_root_vel` as `wp.spatial_vectorf`)
- 556-566: thrust applied to the simulator. Torch tensors
  `_internal_force_target_sim` and `_internal_torque_target_sim` are converted
  to Warp arrays and passed to
  `self.root_view.apply_forces_and_torques_at_position(...)`.

`multirotor_data.py` line 7 imports `ArticulationData` from
`isaaclab_isaacsim.assets.articulation.articulation_data`.

A search for `multirotor|thruster` across `source/` finds files only in
`isaaclab_contrib` (21 files), `isaaclab_tasks` (6) and `isaaclab_assets` (1).
There are none in `isaaclab_newton` or `isaaclab_ov`, so no port exists.

Newton side: `source/isaaclab_newton/isaaclab_newton/assets/` contains
`articulation`, `rigid_object`, `rigid_object_collection` and others. In
`articulation/articulation.py`, the only methods whose names mention force,
torque or wrench are `instantaneous_wrench_composer` (line 349) and
`permanent_wrench_composer` (line 360), both returning a `WrenchComposer`.

Existing test: `source/isaaclab_contrib/test/assets/test_multirotor.py` builds
its simulation as
`SimulationCfg(dt=0.01, gravity=(0.0, 0.0, 0.0), physics=PhysxCfg(), use_newton_actuators=False)`
(line 181), with a docstring saying this matches "the ARL drone tasks' actuator
setup". Part of that file constructs objects via `__new__` so that some tests
do not need Isaac Sim (line 46). It is the best existing example of how the
drone is meant to be exercised.

## 7. What is not established

The keyword search only finds lines containing those words. Treat everything
below as open until you have read the code or run it.

- What the drone class relies on from the Isaac Sim `Articulation` it inherits.
  The three touchpoints above are a lower bound on the work, not the full list.
- How `WrenchComposer` works: which frame forces are expressed in, where on the
  body they act, whether a wrench set once persists or is cleared each step,
  and when in the step it is consumed. The PhysX call takes forces, torques and
  a position, plus flags you should read; the two must end up equivalent.
- Whether thrust should go through the instantaneous or the permanent composer.
  Thrust is recomputed every step, which suggests instantaneous, but confirm
  how many physics substeps one environment step contains and whether an
  instantaneous wrench covers all of them.
- Whether the drone is one rigid body or has rotor joints, and so whether the
  Newton articulation or the Newton rigid object is the right base.
- Whether the drone's model file loads under Newton with the same mass, inertia
  tensor, centre of mass and collision shapes as under PhysX.
- What `use_newton_actuators=False` controls and what the right setting is on
  Newton, given that the drone has its own thruster actuator model.
- Whether the thruster actuators, controllers and MDP terms under
  `isaaclab_contrib` have backend dependencies of their own.
- Conventions that can differ between backends without raising an error:
  quaternion component order, world versus body frame for velocities, and
  whether root state refers to the body origin or the centre of mass.
- Which Newton solver suits a free-flying body driven by external wrenches.
  The docs have a "Solver Differences" page; read it.
- Whether the stock tasks use the Kit visualizer or other Kit-only features in
  their configs beyond physics.

## 8. Phases

Finish each phase's exit check before starting the next. If a check cannot be
met, stop and report; do not work around it silently.

### Phase 0: reconnaissance, no code

Read `multirotor.py`, `multirotor_data.py`, `multirotor_cfg.py`, the Isaac Sim
`Articulation` and `ArticulationData` they inherit from, the Newton
`Articulation`, its data class and `WrenchComposer`, the no-obstacle task
config and every MDP term it references, and `test_multirotor.py`.

Produce a written report containing:

- Every place the drone code depends on the Isaac Sim backend, including
  inherited behaviour, each with its Newton equivalent or marked as missing.
- Answers to as many section 7 questions as reading alone can settle.
- The design you propose: base class, how thrust is applied, how the task
  config selects Newton, package layout.
- An effort estimate and the main risks.

Exit: the owner has read the report and told you to continue. Do not write port
code before that.

### Phase 1: the ported class

Implement the Newton multirotor in your package. Keep the motor model and
thrust mixing identical to the original; only the backend plumbing should
differ. Write a minimal script that spawns one drone under Newton with gravity
off and steps it.

Exit: the drone spawns, steps without errors, and reports mass and inertia
that you have compared with the values in the original asset config.

### Phase 2: checks against hand calculations

With gravity off and a known mass `m` and inertia `I`:

- A constant net force `F` along the body z axis from rest gives displacement
  `F t^2 / (2 m)`.
- A constant torque `tau` about one principal axis gives angular velocity
  `tau t / I` about that axis, with the correct sign, and none about the others.
- Repeat for roll, pitch and yaw separately. A sign or axis mix-up shows up here.

With gravity on:

- Total thrust equal to `m g` holds altitude. Report the drift over 5 seconds.

Motor dynamics:

- Step the command and confirm thrust approaches its target with the
  configured time constants.

Write these as automated tests. State the tolerance you chose for each and why.

Exit: all checks pass, or each failure is explained with numbers.

### Phase 3: the task on Newton

Create the Newton version of the no-obstacle task under a new name. Change only
what the backend requires. List every difference from the original config in
the README.

Exit: a 5-iteration training run with 64 environments completes, and
`--viz viser` shows drones in the browser viewer. The owner views it through an
SSH tunnel, so tell them which port it serves on.

### Phase 4: parity with the original

This needs the original drone running, which needs Isaac Sim. Ask the owner
before installing it. If they decline, say plainly that parity is unverified
and skip to phase 5 with the ported task only.

Drive one drone in each backend with identical open-loop commands, bypassing
the policy, from the same initial state, with the same timestep and gravity:

- hover thrust for 5 seconds
- a step in collective thrust
- a short torque pulse on each axis in turn
- a fixed-seed random command sequence

Log position, orientation, linear velocity and angular velocity at every step.
Report maximum and RMS differences at 0.5 s, 1 s and 5 s. Two solvers will not
agree exactly and small differences grow over time; what matters is whether
the early motion agrees closely and whether any difference is explained. A
difference that appears at the first step points to a convention or parameter
mismatch, not a solver difference, and must be tracked down.

Exit: the parity report exists with these numbers and a judgement, backed by
them, on whether the port is faithful enough to train on.

### Phase 5: training comparison

Train the ported task, and the original if Isaac Sim is available, with the
same PPO config and environment count, using at least three seeds each. Check
`nvidia-smi` first and run under `nohup`.

Report reward curves, final episode length and task metrics, and steps per
second for each backend. Play back a trained policy from the ported task and
record a video or describe what the viewer shows.

Exit: the comparison is written up. If the ported task trains noticeably worse,
investigate before calling it finished.

### Phase 6 (stretch): the obstacles task

Only with the owner's go-ahead. Read the navigation task config first and
report what it needs that the no-obstacle task did not. Expect at least a depth
camera, which needs a renderer that works with Newton, and collision detection
for crash termination. The install docs list renderer options and their
extras. Report the plan and its costs before implementing.

## 9. What to hand back

At the end of each phase, a short written report: what you did, what you
verified by running it, what you inferred from reading code without running
it, what failed, and the current `df -h ~`.

At the end of the project:

- The repository at `drone-ws/arl-newton-port/`.
- A README with exact commands to install, test, train, play back and view.
- The parity report and training comparison, with the raw logs they came from.
- A list of every known difference between the port and the original.
- A list of anything left undone.

State results as measured. If a check was skipped or a number looks wrong, say
so. The owner would much rather read "roll response is 4% slower than PhysX and
I have not found why" than "the port matches".
