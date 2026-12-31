# arl-newton-port

Port of Isaac Lab's ARL Robot 1 multirotor from the Isaac Sim PhysX backend to Newton.
Targets Isaac Lab `v3.1.0` (commit `ea68a5be7`). The Isaac Lab checkout is not modified.

Status: Phases 0 to 5 are done (see `docs/`). The ported drone matches the PhysX original's mass
and inertia, passes 19 hand-calculation checks, trains under its own task name, and follows the
PhysX original to within 2.4 cm over a 110 m tumbling flight when given identical commands.
Phase 5 is done: training matches on reward, and a trained policy scores the same on both
backends (`docs/phase5_report.md`). Phase 6 is done with one training seed per variant: the
navigation task runs on Newton, matches PhysX in a scripted flight and trains to the same
reward and collision rate with the same obstacles (`docs/phase6_report.md`). Phase 7 is done:
the Crazyflie needs no port (Isaac Lab already runs it on Newton as a plain articulation), its
model and its free fall, hover, climb and yaw match PhysX, and two differences in how it
rotates after a push are measured and explained (`docs/phase7_report.md`).

## Layout

    src/arl_newton_port/assets/   NewtonMultirotor, its data class, the ARL Robot 1 Newton config
    src/arl_newton_port/tasks/    Newton task configs and their registration
    scripts/                  checks that are run on the GPU server
    tests/                    automated tests
    tools/                    generator that copies upstream methods verbatim
    docs/                     phase reports

## Setup on the server

Clone next to the Isaac Lab checkout, so the relative paths below work:

    cd ~/Documents/Coding/vivaan/drone-ws
    git clone <repo url> arl-newton-port

Every shell:

    source ~/Documents/Coding/vivaan/drone-ws/env.sh
    cd ~/Documents/Coding/vivaan/drone-ws/IsaacLab

The scripts and tests add `src/` to `sys.path` themselves and need no install. Training needs
Isaac Lab's CLI to find the task, which it does through the `isaaclab.tasks` entry point in
`pyproject.toml`; `--with-editable ../arl-newton-port` on the `uv run` command provides that
for one command without changing the Isaac Lab environment. The layout follows Isaac Lab's
external-project template (`src/<package>/{assets,tasks}`).

`uv run` syncs the environment to the extras named on the command. To keep Isaac Sim
installed between runs, pass `--extra isaacsim` on every command, including the Newton ones.
(Whether leaving it off actually uninstalls Isaac Sim has not been tested here.)

## Phase 1 checks

Run in this order. Each prints JSON between `=== RESULT BEGIN ===` and `=== RESULT END ===`
and, with `--out`, writes it to a file.

1. What Newton builds from the drone USD (bodies, joints, mass, inertia, centre of mass):

       uv run --extra isaacsim python ../arl-newton-port/scripts/phase1_check.py \
           --mode inspect --backend newton --out ../arl-newton-port/results/inspect_newton.json

2. The same on PhysX, for comparison:

       uv run --extra isaacsim python ../arl-newton-port/scripts/phase1_check.py \
           --mode inspect --backend physx --out ../arl-newton-port/results/inspect_physx.json

3. The ported drone, gravity off, constant thrust on all four rotors:

       uv run --extra isaacsim python ../arl-newton-port/scripts/phase1_check.py \
           --mode spawn --out ../arl-newton-port/results/spawn_newton.json

4. The copied upstream methods still match the checkout:

       uv run --extra isaacsim --with pytest python -m pytest \
           ../arl-newton-port/tests/test_upstream_copy.py -q

Create the output folder first: `mkdir -p ../arl-newton-port/results`.

`--with pytest` adds pytest for that one command; the Isaac Lab environment does not include it.

Results of the first three are in `results/` and discussed in `docs/phase1_report.md`.

## Phase 2 tests

Hand-calculation checks of the ported drone. Tolerances and their reasons are in each test's
docstring. The two simulation test files each start their own simulation (one without gravity,
one with), so each runs in its own pytest process:

    cd ~/Documents/Coding/vivaan/drone-ws/IsaacLab
    T=../arl-newton-port/tests; R=../arl-newton-port/results
    PYT="uv run --extra isaacsim --with pytest python -m pytest -q -s"

    $PYT $T/test_upstream_copy.py              2>&1 | tee $R/phase2_upstream_copy.log
    $PYT $T/test_newton_multirotor_dynamics.py 2>&1 | tee $R/phase2_dynamics.log
    $PYT $T/test_newton_multirotor_gravity.py  2>&1 | tee $R/phase2_gravity.log

`-s` shows the measured numbers, printed with a `[PHASE2]` prefix.

| File | Checks |
|---|---|
| `test_upstream_copy.py` | the ten copied methods match the Isaac Lab checkout |
| `test_newton_multirotor_dynamics.py` | mass and inertia, constant force, torque about each axis, motor step response |
| `test_newton_multirotor_gravity.py` | free fall, hover drift over 5 s |

## Phase 3: the task on Newton

Task name: `IsaacContrib-TrackPositionNoObstacles-ARL-Robot-1-Newton`. It inherits the original
config; the three differences are listed at the top of
`src/arl_newton_port/tasks/track_position/no_obstacle_newton_env_cfg.py`.

    cd ~/Documents/Coding/vivaan/drone-ws/IsaacLab
    R=../arl-newton-port/results
    RUN="uv run --extra isaacsim --with-editable ../arl-newton-port"
    TASK=IsaacContrib-TrackPositionNoObstacles-ARL-Robot-1-Newton

1. Registration, without starting a simulation:

       $RUN --with pytest python -m pytest -q ../arl-newton-port/tests/test_task_registration.py \
           2>&1 | tee $R/phase3_registration.log

2. The CLI sees the task:

       $RUN isaaclab list_envs --keyword ARL 2>&1 | tee $R/phase3_list_envs.log

3. Smoke training, 64 environments, 5 iterations:

       $RUN isaaclab train --rl_library rsl_rl --task $TASK --num_envs 64 --max_iterations 5 \
           --run_name newton_smoke 2>&1 | tee $R/phase3_smoke_train.log

4. The same with the browser viewer. Leave it running, open the tunnel from the laptop, then
   stop it with Ctrl+C:

       uv run --extra isaacsim --extra viser --with-editable ../arl-newton-port \
           isaaclab train --rl_library rsl_rl --task $TASK --num_envs 64 --max_iterations 2000 \
           --run_name newton_viser --viz viser

   On the laptop: `ssh -L 8080:localhost:8080 vrishabh.synology.me`, then open
   http://localhost:8080. Viser prints the address it serves on at start-up; 8080 is its
   default, so use the printed port if it differs.

Logs go to `IsaacLab/logs/rsl_rl/arl_robot_1_track_position_state_based/`, the same folder as
the PhysX baseline runs, because the agent config is shared. The run name tells them apart.

## Phase 4: parity with the PhysX original

One drone, identical open-loop thrust commands on each backend, no policy. Scenarios and
conditions are described at the top of `scripts/parity_rollout.py`.

    cd ~/Documents/Coding/vivaan/drone-ws/IsaacLab
    R=../arl-newton-port/results
    S=../arl-newton-port/scripts

    uv run --extra isaacsim python $S/parity_rollout.py --backend newton \
        --out $R/parity_newton.npz 2>&1 | tee $R/parity_newton.log
    uv run --extra isaacsim python $S/parity_rollout.py --backend physx \
        --out $R/parity_physx.npz 2>&1 | tee $R/parity_physx.log
    uv run --extra isaacsim python $S/parity_compare.py $R/parity_newton.npz $R/parity_physx.npz \
        --out $R/parity_report.md

The report gives, per scenario, the maximum and RMS difference in position, orientation,
linear velocity and angular velocity over 0-0.5 s, 0-1 s and 0-5 s, and the difference after
the first step alone.

That first comparison used one Newton substep and found a position lead over PhysX. Four
substeps remove it, and the task uses four (`docs/phase4_report.md`):

    uv run --extra isaacsim python $S/parity_rollout.py --backend newton --newton_substeps 4 \
        --out $R/parity_newton_sub4.npz 2>&1 | tee $R/parity_newton_sub4.log
    uv run --extra isaacsim python $S/parity_compare.py $R/parity_newton_sub4.npz \
        $R/parity_physx.npz --out $R/parity_report_sub4.md

## Phase 5: training comparison

Resets during a run are compared with `scripts/reset_parity.py` and `scripts/reset_compare.py`;
the commands are at the top of each script.

Three seeds, 4096 environments, 500 iterations, the settings of the PhysX runs
`baseline_seed1..3`. Check `nvidia-smi` first. One seed at a time, in the background:

    cd ~/Documents/Coding/vivaan/drone-ws/IsaacLab
    R=../arl-newton-port/results
    TASK=IsaacContrib-TrackPositionNoObstacles-ARL-Robot-1-Newton
    nohup bash -c 'for s in 1 2 3; do
        uv run --extra isaacsim --with-editable ../arl-newton-port \
            isaaclab train --rl_library rsl_rl --task '$TASK' --num_envs 4096 \
            --max_iterations 500 --seed $s --run_name newton_seed$s \
            > '$R'/phase5_newton_seed$s.log 2>&1
    done' > /dev/null 2>&1 &

Progress: `grep -c "Learning iteration" $R/phase5_newton_seed*.log`.

Results are in `docs/phase5_report.md`. Cross-check of one policy on both tasks:

    L=logs/rsl_rl/arl_robot_1_track_position_state_based
    E="uv run --extra isaacsim --with-editable ../arl-newton-port python ../arl-newton-port/scripts/eval_policy.py"
    PX=IsaacContrib-TrackPositionNoObstacles-ARL-Robot-1
    NW=IsaacContrib-TrackPositionNoObstacles-ARL-Robot-1-Newton
    CP=$(ls -d $L/*_baseline_seed1)/model_499.pt
    CN=$(ls -d $L/*_newton_seed1)/model_499.pt

    $E --task $PX --checkpoint $CP --out $R/eval_physxpolicy_on_physx.json   2>&1 | tee $R/eval_pp.log
    $E --task $NW --checkpoint $CP --out $R/eval_physxpolicy_on_newton.json  2>&1 | tee $R/eval_pn.log
    $E --task $PX --checkpoint $CN --out $R/eval_newtonpolicy_on_physx.json  2>&1 | tee $R/eval_np.log
    $E --task $NW --checkpoint $CN --out $R/eval_newtonpolicy_on_newton.json 2>&1 | tee $R/eval_nn.log

## Phase 6: navigation task with obstacles

Two tasks are added: `...-ARL-Robot-1-Newton` and, as a PhysX reference with the same fixed
obstacles, `...-ARL-Robot-1-KinematicObstacles` (`docs/phase6_report.md` explains why).

    cd ~/Documents/Coding/vivaan/drone-ws/IsaacLab
    R=../arl-newton-port/results
    RUN="uv run --extra isaacsim --with-editable ../arl-newton-port"
    NW=IsaacContrib-Navigation-3DObstacles-ARL-Robot-1-Newton
    PX=IsaacContrib-Navigation-3DObstacles-ARL-Robot-1
    PK=IsaacContrib-Navigation-3DObstacles-ARL-Robot-1-KinematicObstacles

Scripted-flight parity (16 drones flying straight ahead into the obstacles):

    P="$RUN python ../arl-newton-port/scripts/nav_parity.py"
    $P --task $NW --out $R/nav_newton.npz          2>&1 | tee $R/nav_newton.log
    $P --task $PK --out $R/nav_physx_kinematic.npz 2>&1 | tee $R/nav_physx_kinematic.log
    $RUN python ../arl-newton-port/scripts/nav_compare.py $R/nav_newton.npz \
        $R/nav_physx_kinematic.npz --out $R/nav_parity_report.md

Trained policies flown on both engines (no training; about a minute per run). `$CK` is a
`model_*.pt` from a navigation training run; add `--trace <file>.npz` to record the position and
contact force at every collision check:

    E="$RUN python ../arl-newton-port/scripts/eval_nav_policy.py"
    $E --task $NW --checkpoint $CK --out $R/navpol_on_newton.json > $R/navpol_on_newton.log 2>&1
    $E --task $PK --checkpoint $CK --out $R/navpol_on_physx.json  > $R/navpol_on_physx.log 2>&1
    $RUN python ../arl-newton-port/scripts/eval_nav_compare.py $R/navpol_on_newton.json \
        $R/navpol_on_physx.json

Collision size of the drone (801 drones at rest, 0.5 mm apart in distance from a wall):

    G="$RUN python ../arl-newton-port/scripts/graze_test.py"
    $G --task $NW --yaw 0 --out $R/graze_newton_yaw0.npz 2>&1 | grep GRAZE
    $G --task $PK --yaw 0 --out $R/graze_physx_yaw0.npz  2>&1 | grep GRAZE

Smoke training:

    $RUN isaaclab train --rl_library rsl_rl --task $NW --num_envs 64 --max_iterations 5 \
        --run_name nav_newton_smoke 2>&1 | tee $R/p6_smoke_train.log

Training comparison, about 14.5 hours on the RTX 5090. Check `nvidia-smi` first:

    nohup bash -c '
    run() { uv run --extra isaacsim --with-editable ../arl-newton-port isaaclab train \
        --rl_library rsl_rl --task $1 --num_envs 1024 --max_iterations 1500 --seed $2 \
        --run_name $3 > ../arl-newton-port/results/p6_train_$3.log 2>&1; }
    NW=IsaacContrib-Navigation-3DObstacles-ARL-Robot-1-Newton
    PX=IsaacContrib-Navigation-3DObstacles-ARL-Robot-1
    PK=IsaacContrib-Navigation-3DObstacles-ARL-Robot-1-KinematicObstacles
    run $NW 1 nav_newton_seed1
    run $PX 1 nav_physx_seed1
    run $PK 1 nav_physxkin_seed1
    for s in 2 3; do
      run $NW $s nav_newton_seed$s
      run $PX $s nav_physx_seed$s
    done
    ' > /dev/null 2>&1 &

Progress: `grep -c "Learning iteration" $R/p6_train_nav_*.log`.

## Phase 7: Crazyflie

`CRAZYFLIE_CFG` is a plain articulation with no thruster model, and Isaac Lab already runs it
on both backends (`isaaclab demo zoo`). Nothing is ported. This compares the stock asset
between backends under identical propeller forces:

    S=../arl-newton-port/scripts
    uv run --extra isaacsim python $S/crazyflie_parity.py --backend newton \
        --out $R/cf_newton.npz 2>&1 | tee $R/cf_newton.log
    uv run --extra isaacsim python $S/crazyflie_parity.py --backend physx \
        --out $R/cf_physx.npz 2>&1 | tee $R/cf_physx.log
    uv run --extra isaacsim python $S/parity_compare.py $R/cf_newton.npz $R/cf_physx.npz \
        --out $R/cf_parity_report.md

The same on equal terms (propellers at rest, PhysX damping off), and with one Newton substep:

    C="uv run --extra isaacsim python $S/crazyflie_parity.py"
    $C --backend newton --prop_speed_scale 0 --out $R/cf_newton_noprop.npz
    $C --backend newton --prop_speed_scale 0 --newton_substeps 1 --out $R/cf_newton_noprop_sub1.npz
    $C --backend physx --prop_speed_scale 0 --physx_no_damping --out $R/cf_physx_noprop.npz
    uv run --extra isaacsim python $S/parity_compare.py $R/cf_newton_noprop.npz \
        $R/cf_physx_noprop.npz --out $R/cf_parity_noprop.md
    uv run --extra isaacsim python $S/parity_compare.py $R/cf_newton_noprop_sub1.npz \
        $R/cf_physx_noprop.npz --out $R/cf_parity_noprop_sub1.md

## Regenerating the asset class

`src/arl_newton_port/assets/newton_multirotor.py` is generated. Edit
`tools/newton_multirotor.template.py`, then:

    python tools/build_newton_multirotor.py \
        <IsaacLab>/source/isaaclab_contrib/isaaclab_contrib/assets/multirotor/multirotor.py

## Known differences from the PhysX original

Listed at the top of `src/arl_newton_port/assets/newton_multirotor.py`. Found in later phases:

- Newton with one substep leads PhysX in position by 0.375 dt times the velocity change; the
  tasks use four substeps (`docs/phase4_report.md`).
- With more than one Newton substep, a force is held in a fixed world direction for the whole
  step, while the body poses of the later substeps move on. A body-frame force applied away
  from the centre of mass then gives a torque that damps rotation (measured on the Crazyflie).
  The port applies thrust at the centre of mass, so it is not affected
  (`docs/phase7_report.md`). Reported as Isaac Lab issue #9968 and fixed on `main` in #10004;
  v3.1.0 does not have the fix.
- Obstacles in the Newton navigation task are kinematic; stock PhysX pins dynamic ones
  (`docs/phase6_report.md`).
- Collisions are detected up to one physics step (0.01 s) earlier or later than on PhysX, and
  the contact force profile differs (`docs/phase6_report.md`).
- Trained navigation policies collide 1.7 points less often on Newton than on PhysX on average
  (7 paired runs, 0.4 to 2.7 points). Two runs of one engine differ by about as much. Unexplained
  (`docs/phase6_report.md`).
- Policies trained on Newton for position tracking ended less precise than PhysX-trained ones:
  5.4 cm against 2.8 cm after 500 iterations, 5.0 cm against 4.2 cm after the default 1500 (one
  seed). Each policy scores the same on both backends. Unexplained (`docs/phase5_report.md`).
