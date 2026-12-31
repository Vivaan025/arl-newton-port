"""Compare two ``reset_parity.py`` logs: is a drone after a reset the same on both backends?

For every quantity the script prints the largest difference between the two runs at 0, 1, 5, 20
and 45 steps after the start of each episode. Episode 1 starts from a fresh simulation, the
later ones from a reset during the run. If the reset path is equivalent on the two backends, the
later episodes show differences of the same size as episode 1.

    python reset_compare.py results/reset_newton.npz results/reset_physx.npz
"""

import sys

import numpy as np

OFFSETS = (0, 1, 5, 20, 45)
KEYS = ("pos", "quat", "lin_vel_w", "ang_vel_b", "applied_thrust", "obs", "reward")


def main():
    a, b = np.load(sys.argv[1]), np.load(sys.argv[2])
    assert np.array_equal(a["actions"], b["actions"]), "the two runs used different actions"
    done_a, done_b = a["done"].astype(bool), b["done"].astype(bool)
    print(
        f"resets: {int(done_a.sum())} in A, {int(done_b.sum())} in B, at the same step and drone: {int((done_a & done_b).sum())}"
    )
    if not np.array_equal(done_a, done_b):
        print("the runs reset at different times; only drones and episodes that match are compared")

    rows, envs = done_a.shape
    # Start row of every episode of every drone that is common to both runs.
    starts = {}
    for env in range(envs):
        if not np.array_equal(done_a[:, env], done_b[:, env]):
            continue
        for episode, row in enumerate([0, *np.flatnonzero(done_a[:, env])], start=1):
            starts.setdefault(episode, []).append((row, env))

    for key in KEYS:
        print(f"\n{key}: largest difference at steps after the start of the episode")
        print("  episode  drones  " + "".join(f"{f'+{o}':>12s}" for o in OFFSETS))
        for episode, items in sorted(starts.items()):
            cells = []
            for offset in OFFSETS:
                diffs = [
                    np.abs(a[key][row + offset, env] - b[key][row + offset, env]).max()
                    for row, env in items
                    if row + offset < rows and not done_a[row + 1 : row + offset + 1, env].any()
                ]
                cells.append(f"{max(diffs):12.3e}" if diffs else f"{'-':>12s}")
            print(f"  {episode:7d}  {len(items):6d}  " + "".join(cells))


if __name__ == "__main__":
    main()
