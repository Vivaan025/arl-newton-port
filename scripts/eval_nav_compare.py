"""Compare two ``eval_nav_policy.py`` results for the same checkpoint, seed and curriculum level.

Prints the collision and arrival rates on each backend and how many environments had the same
outcome on both. The two runs start from the same states, targets and obstacle layouts, so the
outcomes are paired environment by environment.

    python eval_nav_compare.py results/navpol_A_newton.json results/navpol_A_physx.json
"""

import json
import math
import sys


def main():
    a, b = (json.load(open(path)) for path in sys.argv[1:3])
    for key in ("num_envs", "seed", "curriculum_level", "policy_steps"):
        assert a[key] == b[key], f"{key} differs: {a[key]} against {b[key]}"
    n, no_collision = a["num_envs"], a["policy_steps"] + 1

    print(f"checkpoint A: {a['checkpoint']}")
    print(f"checkpoint B: {b['checkpoint']}")
    print(f"{n} environments, seed {a['seed']}, curriculum level {a['curriculum_level']}")
    print(f"{'':28s}{a['physics']:>14s}{b['physics']:>14s}")
    for label, key in (
        ("collided", "collided_fraction"),
        ("arrived", "arrived_fraction"),
        ("flew, did not arrive", "flew_but_not_arrived_fraction"),
    ):
        print(f"{label:28s}{100 * a[key]:13.1f}%{100 * b[key]:13.1f}%")
    print(f"{'mean reward sum':28s}{a['reward_sum']['mean']:14.3f}{b['reward_sum']['mean']:14.3f}")

    # One standard error of a rate measured on n independent environments, as a scale for the gap.
    p = (a["collided_fraction"] + b["collided_fraction"]) / 2
    print(f"sampling error of one collision rate: {100 * math.sqrt(p * (1 - p) / n):.1f} points")

    col_a = [s < no_collision for s in a["per_env_end_step"]]
    col_b = [s < no_collision for s in b["per_env_end_step"]]
    both = sum(x and y for x, y in zip(col_a, col_b))
    neither = sum(not x and not y for x, y in zip(col_a, col_b))
    only_a, only_b = sum(col_a) - both, sum(col_b) - both
    print(f"same outcome in {both + neither} of {n} environments ({100 * (both + neither) / n:.1f}%)")
    print(f"  collided on both {both}, on neither {neither}, only on A {only_a}, only on B {only_b}")
    gaps = sorted(
        abs(x - y) for x, y, cx, cy in zip(a["per_env_end_step"], b["per_env_end_step"], col_a, col_b) if cx and cy
    )
    if gaps:
        print(f"  collided on both: step of collision differs by median {gaps[len(gaps) // 2]}, max {gaps[-1]}")


if __name__ == "__main__":
    main()
