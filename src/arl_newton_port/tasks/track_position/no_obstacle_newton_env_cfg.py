"""Newton config for the no-obstacle position-tracking task.

Inherits the original ``NoObstacleEnvCfg`` and overrides only what the backend requires. Every
difference from the original is one of the three assignments in ``__post_init__`` below:

1. ``scene.robot.class_type``: the Newton multirotor instead of the PhysX one. Same USD,
   thrusters, allocation matrix and initial state.
2. ``sim.physics``: Newton with the MJWarp solver and four substeps, in place of ``PhysxCfg``.
   Physics dt (0.01 s) and decimation (10) are inherited unchanged. Four substeps match the four
   TGS position iterations the drone asset requests from PhysX: with one substep Newton's
   position ran ahead of PhysX by 0.375 * dt * (velocity change), 2.9 cm over a 15 m climb;
   with four the same climb differs by 0.34 mm (``docs/phase4_report.md``). The thrust is held
   constant across the substeps, as it is across the PhysX iterations.
3. ``sim.physics_material``: the backend-neutral material with the same friction of 1.0, in
   place of ``PhysxRigidBodyMaterialCfg``. The PhysX-only "multiply" combine modes have no
   counterpart here. Nothing touches anything in this task, so friction plays no part.

Observations, actions, rewards, terminations, events, commands, episode length, the scene and
``use_newton_actuators = False`` are all inherited.
"""

from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

from isaaclab.sim.spawners.materials.physics_materials_cfg import RigidBodyMaterialBaseCfg
from isaaclab.utils import configclass, replace

from isaaclab_tasks.contrib.drone_arl.track_position_state_based.config.arl_robot_1.no_obstacle_env_cfg import (
    NoObstacleEnvCfg,
)

from arl_newton_port.assets import NEWTON_MULTIROTOR_CLASS


NEWTON_SUBSTEPS = 4
"""Solver substeps per physics step, matching the PhysX asset's four position iterations."""


@configclass
class NoObstacleNewtonEnvCfg(NoObstacleEnvCfg):
    """The no-obstacle position-tracking task on Newton."""

    def __post_init__(self):
        # the original config: robot, thruster dt, sim dt, decimation, episode length
        super().__post_init__()
        # 1. same drone, Newton asset class
        self.scene.robot = replace(self.scene.robot, class_type=NEWTON_MULTIROTOR_CLASS)
        # 2. Newton physics
        self.sim.physics = NewtonCfg(solver_cfg=MJWarpSolverCfg(), num_substeps=NEWTON_SUBSTEPS)
        # 3. backend-neutral default material
        self.sim.physics_material = RigidBodyMaterialBaseCfg(static_friction=1.0, dynamic_friction=1.0)
