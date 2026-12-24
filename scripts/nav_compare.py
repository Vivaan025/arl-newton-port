"""Difference two ``nav_parity.py`` logs. NumPy only; needs no simulator.

    python nav_compare.py results/nav_newton.npz results/nav_physx_kinematic.npz --out results/nav_report.md

Per environment, the two runs are compared up to the step before the first reset on either
backend. After a reset the environments draw new start states and are no longer the same episode.
"""

import argparse
import json
import pathlib

import numpy as np


def first_reset(run) -> np.ndarray:
    """Step of the first reset per environment; number of steps + 1 if there was none."""
    done = run["collision"] | run["time_out"]
    steps = done.shape[0]
    return np.where(done.any(axis=0), done.argmax(axis=0) + 1, steps + 1)


def first_collision(run) -> np.ndarray:
    """Step of the first collision termination per environment; -1 if there was none."""
    hit = run["collision"]
    return np.where(hit.any(axis=0), hit.argmax(axis=0) + 1, -1)


def quat_angle(qa: np.ndarray, qb: np.ndarray) -> np.ndarray:
    """Rotation angle between unit quaternions (x, y, z, w), accurate for small angles."""
    xa, wa = qa[..., :3], qa[..., 3:]
    xb, wb = qb[..., :3], qb[..., 3:]
    vec = wa * xb - wb * xa - np.cross(xa, xb)
    w = np.abs((qa * qb).sum(-1))
    return 2.0 * np.arctan2(np.linalg.norm(vec, axis=-1), w)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_a", type=str)
    parser.add_argument("run_b", type=str)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    a, b = np.load(args.run_a), np.load(args.run_b)
    for key in ("meta_num_envs", "meta_seed", "meta_action", "meta_step_dt"):
        assert np.array_equal(a[key], b[key]), f"the two runs differ in {key}"
    name_a, name_b = str(a["meta_physics"]), str(b["meta_physics"])
    dt = float(a["meta_step_dt"])
    num_envs = int(a["meta_num_envs"])
    steps = a["collision"].shape[0]

    result = {"run_a": str(a["meta_task"]), "run_b": str(b["meta_task"]), "num_envs": num_envs, "steps": steps}
    lines = [
        f"# Navigation parity: {name_a} against {name_b}",
        "",
        f"- A: `{a['meta_task']}` ({name_a})",
        f"- B: `{b['meta_task']}` ({name_b})",
        f"- {num_envs} environments, seed {int(a['meta_seed'])}, action {a['meta_action'].tolist()}, "
        f"{steps} steps of {dt} s",
        "",
    ]

    # scene set-up
    d_obst = np.linalg.norm(a["obstacle_pos"] - b["obstacle_pos"], axis=-1)
    d_start = np.linalg.norm(a["pos"][0] - b["pos"][0], axis=-1)
    d_target = np.abs(a["target"] - b["target"])
    result["setup"] = {
        "obstacle_position_max_diff_m": float(d_obst.max()),
        "start_position_max_diff_m": float(d_start.max()),
        "target_max_diff": float(d_target.max()),
    }
    lines += [
        "## Scene after reset",
        "",
        f"- Largest obstacle position difference: {d_obst.max():.3e} m",
        f"- Largest drone start position difference: {d_start.max():.3e} m",
        f"- Largest target command difference: {d_target.max():.3e}",
        "",
    ]

    # collisions
    ca, cb = first_collision(a), first_collision(b)
    ra, rb = first_reset(a), first_reset(b)
    same = ca == cb
    both = (ca > 0) & (cb > 0)
    result["collisions"] = {
        "first_collision_step_a": ca.tolist(),
        "first_collision_step_b": cb.tolist(),
        "envs_same_first_collision_step": int(same.sum()),
        "envs_colliding_on_both": int(both.sum()),
        "max_step_difference_where_both": int(np.abs(ca - cb)[both].max()) if both.any() else None,
        "total_collisions_a": int(a["collision"].sum()),
        "total_collisions_b": int(b["collision"].sum()),
    }
    lines += [
        "## First collision per environment",
        "",
        "Step of the first collision termination, -1 if none.",
        "",
        "| Env | " + " | ".join(str(i) for i in range(num_envs)) + " |",
        "|---|" + "---|" * num_envs,
        f"| {name_a} | " + " | ".join(str(v) for v in ca) + " |",
        f"| {name_b} | " + " | ".join(str(v) for v in cb) + " |",
        "",
        f"Same first-collision step in {int(same.sum())} of {num_envs} environments. "
        f"Collision terminations over the whole run: {int(a['collision'].sum())} against {int(b['collision'].sum())}.",
        "",
    ]

    # trajectories, up to the step before the first reset on either backend
    horizon = np.minimum(ra, rb) - 1  # last comparable row index into pos (row 0 = after reset)
    horizon = np.minimum(horizon, steps)
    pos_d = np.linalg.norm(a["pos"] - b["pos"], axis=-1)
    vel_d = np.linalg.norm(a["lin_vel_w"] - b["lin_vel_w"], axis=-1)
    ang_d = np.linalg.norm(a["ang_vel_b"] - b["ang_vel_b"], axis=-1)
    rot_d = quat_angle(a["quat"], b["quat"])
    rows = np.arange(steps + 1)[:, None]
    valid = rows <= horizon[None, :]
    lines += [
        "## Drone state before the first reset",
        "",
        f"Comparable steps per environment: {horizon.tolist()}",
        "",
        "| Up to step | Envs not yet reset at that step | max position [m] | max orientation [rad] | max lin. vel. [m/s] "
        "| max ang. vel. [rad/s] |",
        "|---|---|---|---|---|---|",
    ]
    result["state"] = {}
    for upto in (1, 5, 10, 20, 50, steps):
        window = valid & (rows <= upto)
        envs = int((horizon >= upto).sum())
        if not window.any():
            continue
        entry = {
            "position_m": float(pos_d[window].max()),
            "orientation_rad": float(rot_d[window].max()),
            "lin_vel_m_s": float(vel_d[window].max()),
            "ang_vel_rad_s": float(ang_d[window].max()),
        }
        result["state"][str(upto)] = entry
        lines.append(
            f"| {upto} | {envs} | {entry['position_m']:.3e} | {entry['orientation_rad']:.3e} "
            f"| {entry['lin_vel_m_s']:.3e} | {entry['ang_vel_rad_s']:.3e} |"
        )
    lines.append("")

    # depth images
    lines += [
        "## Depth images",
        "",
        "Per saved step, over the environments that had not reset on either backend.",
        "",
        "| Step | Envs | max abs diff [m] | mean abs diff [m] | pixels differing > 1 cm | > 10 cm | mean depth [m] |",
        "|---|---|---|---|---|---|---|",
    ]
    result["depth"] = {}
    for k in [int(s) for s in a["meta_depth_steps"]]:
        key = f"depth_{k:03d}"
        if key not in b.files:
            continue
        da, db = a[key], b[key]
        keep = horizon[: da.shape[0]] >= k
        if not keep.any():
            lines.append(f"| {k} | 0 | - | - | - | - | - |")
            continue
        diff = np.abs(da[keep] - db[keep])
        entry = {
            "envs": int(keep.sum()),
            "max_abs_m": float(diff.max()),
            "mean_abs_m": float(diff.mean()),
            "fraction_over_1cm": float((diff > 0.01).mean()),
            "fraction_over_10cm": float((diff > 0.10).mean()),
            "mean_depth_m": float(da[keep].mean()),
        }
        result["depth"][str(k)] = entry
        lines.append(
            f"| {k} | {entry['envs']} | {entry['max_abs_m']:.3e} | {entry['mean_abs_m']:.3e} "
            f"| {entry['fraction_over_1cm']:.4%} | {entry['fraction_over_10cm']:.4%} | {entry['mean_depth_m']:.3f} |"
        )
    lines.append("")

    # reward
    rew_valid = valid[1:]
    rew_d = np.abs(a["reward"] - b["reward"])
    if rew_valid.any():
        result["reward_max_abs_diff"] = float(rew_d[rew_valid].max())
        lines += [f"Largest per-step reward difference before the first reset: {rew_d[rew_valid].max():.3e}", ""]

    text = "\n".join(lines)
    print(text)
    if args.out:
        out = pathlib.Path(args.out)
        out.write_text(text + "\n")
        out.with_suffix(".json").write_text(json.dumps(result, indent=2))
        print(f"wrote {out} and {out.with_suffix('.json')}")


if __name__ == "__main__":
    main()
