"""Regenerate arl_newton_port/assets/newton_multirotor.py.

The backend-neutral methods of Isaac Lab's ``Multirotor`` are copied character for character
from the original source file, so that the motor model plumbing and thrust mixing cannot drift.
Only the hand-written template below differs from upstream.

Usage:
    python tools/build_newton_multirotor.py <path to isaaclab_contrib/assets/multirotor/multirotor.py>
"""

import ast
import pathlib
import sys

COPIED = [
    "thruster_names",
    "num_thrusters",
    "allocation_matrix",
    "set_thrust_target",
    "_create_thruster_buffers",
    "_count_thrusters_from_config",
    "_process_thruster_cfg",
    "_apply_actuator_model",
    "_combine_thrusts",
    "_log_multirotor_info",
]

HERE = pathlib.Path(__file__).resolve().parent
TEMPLATE = HERE / "newton_multirotor.template.py"
OUTPUT = HERE.parent / "src" / "arl_newton_port" / "assets" / "newton_multirotor.py"
MARKER = "    # <<COPIED_METHODS>>\n"


def main() -> None:
    source_path = pathlib.Path(sys.argv[1])
    source = source_path.read_text(encoding="utf-8")
    lines = source.splitlines(keepends=True)
    tree = ast.parse(source)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Multirotor")
    nodes = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}
    chunks = []
    for name in COPIED:
        node = nodes[name]
        start = min([node.lineno] + [d.lineno for d in node.decorator_list]) - 1
        chunks.append("".join(lines[start : node.end_lineno]))
    template = TEMPLATE.read_text(encoding="utf-8")
    if MARKER not in template:
        raise SystemExit("marker not found in template")
    OUTPUT.write_text(template.replace(MARKER, "\n".join(chunks)), encoding="utf-8", newline="\n")
    print(f"wrote {OUTPUT} with {len(chunks)} copied methods")


if __name__ == "__main__":
    main()
