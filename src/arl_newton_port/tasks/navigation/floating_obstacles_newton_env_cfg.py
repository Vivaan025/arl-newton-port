"""Newton config for the navigation task with 3D obstacles, and its PhysX reference.

Both inherit the original ``FloatingObstacleEnvCfg``. Every difference from it is listed here.

``FloatingObstacleKinematicEnvCfg`` (PhysX) changes one thing:

1. ``scene.object_collection``: the 6 walls and 40 obstacles are kinematic bodies. The original
   spawns them as dynamic bodies and pins them with PhysX-only settings (zero maximum velocity,
   gravity off, damping); Newton reads none of those and the boxes fall. Consequence, on both
   engines: boxes stay exactly where the reset event writes them. On the original PhysX task
   boxes placed overlapping push each other apart afterwards (walls about 0.1 m, obstacles up
   to 0.7 m within 3 s in our run), so obstacle layouts differ slightly from the original task.

``FloatingObstacleNewtonEnvCfg`` adds the three changes of the position-tracking port:

2. ``scene.robot.class_type``: the Newton multirotor.
3. ``sim.physics``: Newton, MJWarp solver, four substeps (see ``docs/phase4_report.md``), in place
   of ``PhysxCfg(gpu_max_rigid_patch_count=2**21)``.
4. ``sim.physics_material``: the backend-neutral material with the same friction of 1.0.

The depth camera, contact sensor, velocity controller, observations, rewards, terminations,
events, curriculum and commands are inherited. Isaac Lab picks the Newton implementations of the
camera, contact sensor and obstacle collection from the physics config.
"""

import copy

from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

import isaaclab.sim as sim_utils
from isaaclab.sim.spawners.materials.physics_materials_cfg import RigidBodyMaterialBaseCfg
from isaaclab.utils import configclass, replace

from isaaclab_tasks.contrib.drone_arl.navigation.config.arl_robot_1.floating_obstacles_env_cfg import (
    FloatingObstacleEnvCfg,
)

from arl_newton_port.assets import NEWTON_MULTIROTOR_CLASS
from arl_newton_port.tasks.track_position.no_obstacle_newton_env_cfg import NEWTON_SUBSTEPS


@configclass
class FloatingObstacleKinematicEnvCfg(FloatingObstacleEnvCfg):
    """The stock PhysX navigation task with kinematic walls and obstacles."""

    def __post_init__(self):
        super().__post_init__()
        # 1. kinematic walls and obstacles; a private copy, the original is a shared default
        collection = copy.deepcopy(self.scene.object_collection)
        for obj_cfg in collection.rigid_objects.values():
            obj_cfg.spawn.rigid_props = [sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True)]
        self.scene.object_collection = collection


@configclass
class FloatingObstacleNewtonEnvCfg(FloatingObstacleKinematicEnvCfg):
    """The navigation task with 3D obstacles on Newton."""

    def __post_init__(self):
        super().__post_init__()
        # 2. same drone, Newton asset class
        self.scene.robot = replace(self.scene.robot, class_type=NEWTON_MULTIROTOR_CLASS)
        # 3. Newton physics
        self.sim.physics = NewtonCfg(solver_cfg=MJWarpSolverCfg(), num_substeps=NEWTON_SUBSTEPS)
        # 4. backend-neutral default material
        self.sim.physics_material = RigidBodyMaterialBaseCfg(static_friction=1.0, dynamic_friction=1.0)
