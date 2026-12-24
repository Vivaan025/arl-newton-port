"""The Newton task is registered under its own name with the original agent configs.

Imports the task package only, which registers with Gymnasium and starts no simulation.
"""

import gymnasium as gym

import arl_newton_port.tasks  # noqa: F401
from arl_newton_port.tasks.track_position import TASK_ID

UPSTREAM_AGENTS = "isaaclab_tasks.contrib.drone_arl.track_position_state_based.config.arl_robot_1.agents"


def test_newton_task_is_registered():
    spec = gym.spec(TASK_ID)
    assert TASK_ID == "IsaacContrib-TrackPositionNoObstacles-ARL-Robot-1-Newton"
    assert spec.entry_point == "isaaclab.envs:ManagerBasedRLEnv"
    assert spec.kwargs["env_cfg_entry_point"] == (
        "arl_newton_port.tasks.track_position.no_obstacle_newton_env_cfg:NoObstacleNewtonEnvCfg"
    )
    # the agent configs are the original ones, not copies
    assert spec.kwargs["rsl_rl_cfg_entry_point"].startswith(UPSTREAM_AGENTS)
    assert spec.kwargs["rl_games_cfg_entry_point"].startswith(UPSTREAM_AGENTS)
    assert spec.kwargs["skrl_cfg_entry_point"].startswith(UPSTREAM_AGENTS)


def test_navigation_tasks_are_registered():
    from arl_newton_port.tasks.navigation import KINEMATIC_TASK_ID, NEWTON_TASK_ID

    agents = "isaaclab_tasks.contrib.drone_arl.navigation.config.arl_robot_1.agents"
    module = "arl_newton_port.tasks.navigation.floating_obstacles_newton_env_cfg"
    for task_id, cfg in (
        (NEWTON_TASK_ID, "FloatingObstacleNewtonEnvCfg"),
        (KINEMATIC_TASK_ID, "FloatingObstacleKinematicEnvCfg"),
    ):
        spec = gym.spec(task_id)
        assert spec.entry_point == "isaaclab.envs:ManagerBasedRLEnv"
        assert spec.kwargs["env_cfg_entry_point"] == f"{module}:{cfg}"
        assert spec.kwargs["rsl_rl_cfg_entry_point"].startswith(agents)
