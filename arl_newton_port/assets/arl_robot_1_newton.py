"""ARL Robot 1 configured to spawn as a Newton multirotor.

The original ``ARL_ROBOT_1_CFG`` is reused unchanged except for the asset class. The USD, the
thruster parameters, the allocation matrix and the initial state are all the upstream values.
"""

from isaaclab.utils import replace

from isaaclab_assets.robots.arl_robot_1 import ARL_ROBOT_1_CFG

NEWTON_MULTIROTOR_CLASS = "arl_newton_port.assets.newton_multirotor:NewtonMultirotor"
"""``module:Class`` path of the Newton multirotor, resolved when the asset is instantiated."""

ARL_ROBOT_1_NEWTON_CFG = replace(ARL_ROBOT_1_CFG, class_type=NEWTON_MULTIROTOR_CLASS)
"""ARL Robot 1 with the Newton asset class. Only ``class_type`` differs from the original."""
