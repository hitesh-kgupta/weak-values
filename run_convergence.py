"""Running mean of the post-selected pointer converges to the weak value.

Reproduces the "Physics to Statistics" figure: a single reading is useless
because Delta >> |A_w|, but averaging over N post-selected particles shrinks
the uncertainty as Delta/sqrt(N) while the mean stays at A_w. Enough
particles therefore resolve a shift of 100 using an observable whose only
eigenvalues are +1 and -1.

Usage:  python run_convergence.py
Output: figures/convergence.png
"""

import matplotlib.pyplot as plt
import numpy as np

from weak_values import WeakMeasurement

A_W = 100.0
DELTA = 1000.0
N_MAX = 2_000_000
SEEDS = (0, 7, 42)


def main():
    wm = WeakMeasurement(A_w=A_W, Delta=DELTA)

    print(f"weak value A_w              = {A_W}")
    print(f"pointer width Delta         = {DELTA}")
    print(f"amplitudes c_+, c_-         = {wm.c_plus:.6f}, {wm.c_minus:.6f}")
    print(f"ratio c_+/c_-               = {wm.c_plus / wm.c_minus:.4f}")
    print(f"exact <q> (all orders)      = {wm.exact_mean_shift():.4f}")
    print(f"post-selection probability  = {wm.postselection_probability():.3e}")
    print(f"  -> ~1 particle in {1 / wm.postselection_probability():.0f} survives")

    fig, ax = plt.subplots(figsize=(8, 5))

    # theoretical +/- Delta/sqrt(N) band
    n_band = np.logspace(1, np.log10(N_MAX), 400)
    ax.fill_between(
        n_band,
        A_W - DELTA / np.sqrt(n_band),
        A_W + DELTA / np.sqrt(n_band),
        color="tab:green",
        alpha=0.18,
        label=r"theoretical $\pm\,\Delta/\sqrt{N}$ band",
    )

    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        q = wm.sample(N_MAX, rng)
        running = np.cumsum(q) / np.arange(1, N_MAX + 1)
        idx = np.unique(np.logspace(1, np.log10(N_MAX), 1200).astype(int)) - 1
        ax.plot(idx + 1, running[idx], lw=1.0, label=f"run (seed = {seed})")
        print(f"seed {seed:>2}: mean over {N_MAX} samples = {running[-1]:.3f}")

    ax.axhline(A_W, color="k", ls="--", lw=1.2, label=rf"$A_w = {A_W:.0f}$")
    ax.axhspan(-1, 1, color="grey", alpha=0.35, label="eigenvalue range $[-1,+1]$")

    ax.set_xscale("log")
    ax.set_xlim(10, N_MAX)
    ax.set_ylim(50, 150)
    ax.set_xlabel("number of post-selected samples $N$")
    ax.set_ylabel("running mean of pointer reading")
    ax.set_title(
        "Running mean converges to the weak value as $N$ grows\n"
        r"(law of large numbers; envelope shrinks as $1/\sqrt{N}$)",
        fontsize=11,
    )
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8, loc="upper right")

    fig.tight_layout()
    fig.savefig("figures/convergence.png", dpi=200)
    print("\nwrote figures/convergence.png")


if __name__ == "__main__":
    main()
