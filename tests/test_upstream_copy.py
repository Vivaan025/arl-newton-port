"""Check that the methods copied from Isaac Lab's ``Multirotor`` still match the installed source.

Both files are parsed as text, so neither Isaac Sim nor Newton is started. If Isaac Lab is
updated and one of these methods changes upstream, this test fails and names the method.
"""

import ast
import importlib.util
import pathlib

import pytest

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

PORT_FILE = pathlib.Path(__file__).resolve().parents[1] / "src" / "arl_newton_port" / "assets" / "newton_multirotor.py"


def _upstream_file() -> pathlib.Path:
    spec = importlib.util.find_spec("isaaclab_contrib")
    if spec is None or not spec.submodule_search_locations:
        pytest.skip("isaaclab_contrib is not installed in this environment")
    return pathlib.Path(list(spec.submodule_search_locations)[0]) / "assets" / "multirotor" / "multirotor.py"


def _method_sources(path: pathlib.Path, class_name: str) -> dict[str, str]:
    source = path.read_text(encoding="utf-8")
    lines = source.splitlines()
    cls = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == class_name)
    sources = {}
    for node in cls.body:
        if isinstance(node, ast.FunctionDef):
            start = min([node.lineno] + [d.lineno for d in node.decorator_list]) - 1
            sources[node.name] = "\n".join(lines[start : node.end_lineno])
    return sources


@pytest.mark.parametrize("name", COPIED)
def test_copied_method_matches_upstream(name):
    upstream = _method_sources(_upstream_file(), "Multirotor")
    port = _method_sources(PORT_FILE, "NewtonMultirotor")
    assert name in upstream, f"upstream Multirotor no longer has '{name}'"
    assert port[name] == upstream[name], f"'{name}' differs from upstream; rerun tools/build_newton_multirotor.py"
