"""Newton multirotor asset.

Only the config is imported eagerly. ``NewtonMultirotor`` itself imports the Newton backend, so
it is referenced by its ``module:Class`` string from the config and imported on first use.
"""

from .arl_robot_1_newton import ARL_ROBOT_1_NEWTON_CFG, NEWTON_MULTIROTOR_CLASS

__all__ = ["ARL_ROBOT_1_NEWTON_CFG", "NEWTON_MULTIROTOR_CLASS"]
