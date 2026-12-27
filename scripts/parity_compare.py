"""Phase 4: compare two parity rollouts and report the differences.

Needs only NumPy; it starts no simulation.

For every scenario and each of position, orientation, linear velocity and angular velocity it
reports the maximum and RMS difference between the two runs over the windows 0-0.5 s, 0-1 s
and 0-5 s, and the difference after the first physics step alone. A first-step difference
points to a convention or parameter mismatch, not to the solvers drifting apart.

Usage::

    python scripts/parity_compare.py results/parity_newton.npz results/parity_physx.npz \
        --out results/parity_report.md
"""

import argparse
import json
import pathlib

import numpy as np

WINDOWS_S = (0.5, 1.0, 5.0)
QUANTITIES = (
    ("position", "m"),
    ("orientation", "rad"),
    ("linear velocity", "m/s"),
    ("angular velocity", "rad/s"),
)


def orientation_angle(quat_a: np.ndarray, quat_b: np.ndarray) -> np.ndarray:
    """Angle [rad] of the rotation between two (x, y, z, w) quaternions, per row.

    Uses the vector part of the relative quaternion with ``arctan2``, which stays accurate for
    very small angles. ``arccos`` of the dot product does not: with float32 inputs it cannot
    resolve angles below about 5e-4 rad.
    """
    quat_a = quat_a.astype(np.float64)
    quat_b = quat_b.astype(np.float64)
    quat_a = quat_a / np.linalg.norm(quat_a, axis=1, keepdims=True)
    quat_b = quat_b / np.linalg.norm(quat_b, axis=1, keepdims=True)
    vec_a, w_a = quat_a[:, :3], quat_a[:, 3:]
    vec_b, w_b = quat_b[:, :3], quat_b[:, 3:]
    # relative rotation conj(a) * b
    vec = w_a * vec_b - w_b * vec_a - np.cross(vec_a, vec_b)
    w = w_a[:, 0] * w_b[:, 0] + np.sum(vec_a * vec_b, axis=1)
    return 2.0 * np.arctan2(np.linalg.norm(vec, axis=1), np.abs(w))


def differences(a, b, scenario: str) -> dict[str, np.ndarray]:
    """Per-step difference magnitudes between two runs of one scenario."""
    return {
        "position": np.linalg.norm(a[f"{scenario}/pos"] - b[f"{scenario}/pos"], axis=1),
        "orientation": orientation_angle(a[f"{scenario}/quat"], b[f"{scenario}/quat"]),
        "linear velocity": np.linalg.norm(a[f"{scenario}/lin_vel_w"] - b[f"{scenario}/lin_vel_w"], axis=1),
        "angular velocity": np.linalg.norm(a[f"{scenario}/ang_vel_b"] - b[f"{scenario}/ang_vel_b"], axis=1),
    }


def model_lines(a, b) -> list[str]:
    """Comparison of the body and joint properties, for runs that recorded them (the Crazyflie)."""
    if "meta_body_mass" not in a.files or "meta_body_mass" not in b.files:
        return []
    lines = ["## Model", ""]
    for key, label in (("meta_body_names", "Body names"), ("meta_joint_names", "Joint names")):
        names_a, names_b = [str(n) for n in a[key]], [str(n) for n in b[key]]
        lines.append(f"- {label}: {'same, ' + str(names_a) if names_a == names_b else f'{names_a} against {names_b}'}")
    if a["meta_body_mass"].shape != b["meta_body_mass"].shape:
        return lines + ["- Body counts differ; properties not compared.", ""]
    for key, label, unit in (
        ("meta_body_mass", "body mass", "kg"),
        ("meta_body_inertia", "body inertia entry", "kg m^2"),
        ("meta_body_com_pos_b", "body centre-of-mass offset", "m"),
        ("meta_body_link_pos_w", "body position at start", "m"),
        ("meta_default_joint_vel", "default joint speed", "rad/s"),
    ):
        gap = float(np.abs(a[key].astype(np.float64) - b[key].astype(np.float64)).max())
        lines.append(f"- Largest difference in {label}: {gap:.3e} {unit} (largest value {float(np.abs(a[key]).max()):.3e})")
    return lines + [""]


def main():
    parser = argparse.ArgumentParser(description="Compare two parity rollouts.")
    parser.add_argument("run_a", type=str)
    parser.add_argument("run_b", type=str)
    parser.add_argument("--out", type=str, default=None, help="Optional path for the Markdown report.")
    args = parser.parse_args()

    a = np.load(args.run_a)
    b = np.load(args.run_b)
    dt = float(a["meta_dt"])
    assert dt == float(b["meta_dt"]), "the two runs use different time steps"
    scenarios = [str(s) for s in a["meta_scenarios"]]
    assert scenarios == [str(s) for s in b["meta_scenarios"]], "the two runs contain different scenarios"

    name_a, name_b = str(a["meta_backend"]), str(b["meta_backend"])
    lines = [
        f"# Parity: {name_a} against {name_b}",
        "",
        f"- {name_a}: `{a['meta_asset_class']}` on {a['meta_device']}, mass {float(a['meta_mass']):.6f} kg",
        f"- {name_b}: `{b['meta_asset_class']}` on {b['meta_device']}, mass {float(b['meta_mass']):.6f} kg",
        f"- dt {dt} s, hover thrust per rotor {float(a['meta_hover_thrust']):.6f} N",
        "",
        "Differences are magnitudes: Euclidean norm for vectors, rotation angle for orientation.",
        "",
    ]
    lines += model_lines(a, b)
    summary = {}
    for scenario in scenarios:
        command_gap = float(np.abs(a[f"{scenario}/command"] - b[f"{scenario}/command"]).max())
        thrust_gap = float(np.abs(a[f"{scenario}/applied_thrust"] - b[f"{scenario}/applied_thrust"]).max())
        diff = differences(a, b, scenario)
        final_a, final_b = a[f"{scenario}/pos"][-1], b[f"{scenario}/pos"][-1]
        travelled = float(np.linalg.norm(final_a - a[f"{scenario}/pos"][0]))
        lines += [
            f"## {scenario}",
            "",
            f"Largest command difference {command_gap:.2e} N, largest applied-thrust difference {thrust_gap:.2e} N.",
            f"Distance travelled by {name_a} over the run: {travelled:.4f} m.",
            "",
            "| Quantity | After step 1 | max 0-0.5 s | RMS 0-0.5 s | max 0-1 s | RMS 0-1 s | max 0-5 s | RMS 0-5 s |",
            "|---|---|---|---|---|---|---|---|",
        ]
        summary[scenario] = {"command_gap": command_gap, "applied_thrust_gap": thrust_gap, "travelled_m": travelled}
        quantities = QUANTITIES
        if f"{scenario}/joint_vel" in a.files and f"{scenario}/joint_vel" in b.files:
            diff["joint speed"] = np.abs(a[f"{scenario}/joint_vel"] - b[f"{scenario}/joint_vel"]).max(axis=1)
            quantities = QUANTITIES + (("joint speed", "rad/s"),)
        for quantity, unit in quantities:
            values = diff[quantity]
            cells = [f"{values[1]:.3e}"]
            entry = {"first_step": float(values[1])}
            for window in WINDOWS_S:
                stop = int(round(window / dt)) + 1
                segment = values[:stop]
                maximum, rms = float(segment.max()), float(np.sqrt(np.mean(segment**2)))
                cells += [f"{maximum:.3e}", f"{rms:.3e}"]
                entry[f"max_{window}s"] = maximum
                entry[f"rms_{window}s"] = rms
            lines.append(f"| {quantity} [{unit}] | " + " | ".join(cells) + " |")
            summary[scenario][quantity] = entry
        lines.append("")

    report = "\n".join(lines)
    print(report)
    if args.out:
        out = pathlib.Path(args.out)
        out.write_text(report + "\n", encoding="utf-8")
        out.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {out} and {out.with_suffix('.json')}")


if __name__ == "__main__":
    main()
