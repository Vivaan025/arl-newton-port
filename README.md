# arl-newton-port

Port of Isaac Lab's ARL Robot 1 multirotor from the Isaac Sim PhysX backend to Newton.
Targets Isaac Lab `v3.1.0` (commit `ea68a5be7`). The Isaac Lab checkout is not modified.

Status: Phase 1 (the ported asset class) has run on the server and met its exit check, see
`docs/phase1_report.md`. Phase 2 (hand-calculation tests) is written and not yet run.
`docs/phase0_report.md` has the design, the scope and the open risks.

## Layout

    src/arl_newton_port/assets/   NewtonMultirotor, its data class, the ARL Robot 1 Newton config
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

Nothing is installed yet. The scripts add `src/` to `sys.path` themselves. The layout follows
Isaac Lab's external-project template (`src/<package>/{assets,tasks}`); the `pyproject.toml`
with the `isaaclab.tasks` entry point is added in Phase 3, when there is a task to register.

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

## Regenerating the asset class

`src/arl_newton_port/assets/newton_multirotor.py` is generated. Edit
`tools/newton_multirotor.template.py`, then:

    python tools/build_newton_multirotor.py \
        <IsaacLab>/source/isaaclab_contrib/isaaclab_contrib/assets/multirotor/multirotor.py

## Known differences from the PhysX original

Listed at the top of `src/arl_newton_port/assets/newton_multirotor.py`. This list is extended as
each phase finds more.
