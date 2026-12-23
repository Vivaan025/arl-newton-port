"""Data container for the Newton multirotor."""

from __future__ import annotations

import torch
from isaaclab_newton.assets.articulation.articulation_data import ArticulationData


class NewtonMultirotorData(ArticulationData):
    """Newton articulation data plus the thruster fields of the original ``MultirotorData``.

    The class adds class-level defaults only and no instance state of its own, so an existing
    Newton ``ArticulationData`` instance can be promoted to it in place (see
    :meth:`NewtonMultirotor._process_actuators_cfg`).

    Field names and meanings match ``isaaclab_contrib.assets.multirotor.MultirotorData``.
    All tensors have shape ``(num_instances, num_thrusters)``.
    """

    thruster_names: list[str] = None
    """Ordered thruster names, matching the column order of the thrust tensors."""

    default_thruster_rps: torch.Tensor = None
    """Default thruster speed [rev/s] from ``MultirotorCfg.init_state.rps``."""

    thrust_target: torch.Tensor = None
    """Commanded thrust per thruster [N], before the motor model."""

    computed_thrust: torch.Tensor = None
    """Thrust state of the motor model before clipping [N]."""

    applied_thrust: torch.Tensor = None
    """Thrust after clipping to the thrust range [N]. This is what reaches the simulation."""
