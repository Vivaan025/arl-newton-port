"""Navigation through 3D obstacles with ARL Robot 1: Newton version and a PhysX reference.

Two tasks are registered, both under new names so the stock PhysX task stays runnable:

* ``NEWTON_TASK_ID``: the navigation task on Newton.
* ``KINEMATIC_TASK_ID``: the stock task on PhysX with the one scene change the Newton version
  needs (kinematic obstacles). It exists so that the two engines can be compared on an identical
  scene.

The agent configs are the original ones, referenced in place and not copied.
"""

import gymnasium as gym

_UPSTREAM_AGENTS = "isaaclab_tasks.contrib.drone_arl.navigation.config.arl_robot_1.agents"

NEWTON_TASK_ID = "IsaacContrib-Navigation-3DObstacles-ARL-Robot-1-Newton"
KINEMATIC_TASK_ID = "IsaacContrib-Navigation-3DObstacles-ARL-Robot-1-KinematicObstacles"

for _task_id, _cfg in (
    (NEWTON_TASK_ID, "FloatingObstacleNewtonEnvCfg"),
    (KINEMATIC_TASK_ID, "FloatingObstacleKinematicEnvCfg"),
):
    gym.register(
        id=_task_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.floating_obstacles_newton_env_cfg:{_cfg}",
            "rl_games_cfg_entry_point": f"{_UPSTREAM_AGENTS}:rl_games_rough_ppo_cfg.yaml",
            "rsl_rl_cfg_entry_point": f"{_UPSTREAM_AGENTS}.rsl_rl_ppo_cfg:NavigationEnvPPORunnerCfg",
            "skrl_cfg_entry_point": f"{_UPSTREAM_AGENTS}:skrl_rough_ppo_cfg.yaml",
        },
    )
