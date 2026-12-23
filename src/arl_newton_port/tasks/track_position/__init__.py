"""State-based position tracking with ARL Robot 1, on Newton.

Registered under a new name so the PhysX original stays runnable for comparison. The agent
configs are the original ones, referenced in place and not copied.
"""

import gymnasium as gym

_UPSTREAM_AGENTS = "isaaclab_tasks.contrib.drone_arl.track_position_state_based.config.arl_robot_1.agents"

TASK_ID = "IsaacContrib-TrackPositionNoObstacles-ARL-Robot-1-Newton"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.no_obstacle_newton_env_cfg:NoObstacleNewtonEnvCfg",
        "rl_games_cfg_entry_point": f"{_UPSTREAM_AGENTS}:rl_games_ppo_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{_UPSTREAM_AGENTS}.rsl_rl_ppo_cfg:TrackPositionNoObstaclesEnvPPORunnerCfg",
        "skrl_cfg_entry_point": f"{_UPSTREAM_AGENTS}:skrl_ppo_cfg.yaml",
    },
)
