"""Newton versions of Isaac Lab's ARL Robot 1 drone tasks.

Importing this package registers the tasks with Gymnasium. Isaac Lab's CLI imports it through
the ``isaaclab.tasks`` entry point declared in ``pyproject.toml``.
"""

from . import navigation, track_position  # noqa: F401
