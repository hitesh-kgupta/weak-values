"""Empirical test of the AAV validity condition Delta >> |A_w|.

Sweeping the pointer width Delta and measuring the centroid of the
post-selected pointer distribution shows the shift converging to the
predicted weak value A_w only once Delta comfortably exceeds it.

Below that, the two branches of Phi_f(q) = c_+ phi(q-g) + c_- phi(q+g)
are resolved rather than overlapping, the first-order expansion fails, and
the measured shift falls short -- the regime Duck, Stevenson & Sudarshan
(1989) clarified in their critique of the original derivation.

Usage:  python run_validity_sweep.py
Output: figures/validity_sweep.png
"""

import matplotlib.pyplot as plt
import numpy as np

from weak_values import WeakMeasurement

A_W = 100.0
N_SAMPLES = 400_000
DELTAS = np.logspace(1.3, 4.0, 22)


def main():
    measured, exact, err = [], [], []

    for D in DELTAS:
        wm = WeakMeasurement(A_w=A_W, Delta=D)
        rng = np.random.default_rng(12345)
        q = wm.sample(N_SAMPLES, rng)
        measured.append(q.mean())
        err.append(q.std(ddof=1) / np.sqrt(N_SAMPLES))
        exact.append(wm.exact_mean_shift())
        print(
            f"Delta = {D:9.1f}   Delta/|A_w| = {D / A_W:7.2f}   "
            f"measured = {measured[-1]:8.2f}   exact = {exact[-1]:8.2f}"
        )

    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.axhline(A_W, color="k", ls="--", lw=1.2, label=rf"predicted $A_w = {A_W:.0f}$")
    ax.plot(DELTAS, exact, color="tab:blue", lw=1.5, label="exact (all orders in $g/\\Delta$)")
    ax.errorbar(
        DELTAS,
        measured,
        yerr=err,
        fmt="o",
        ms=5,
        capsize=3,
        lw=1,
        color="tab:red",
        label=f"Monte Carlo ($N = {N_SAMPLES:,}$ each, $\\pm\\,\\Delta/\\sqrt{{N}}$)",
    )
    ax.axvline(A_W, color="grey", ls=":", lw=1.2)
    ax.text(
        A_W * 1.1, 20, r"$\Delta = |A_w|$", rotation=90, fontsize=9, color="grey"
    )

    ax.set_xscale("log")
    ax.set_xlabel(r"pointer width $\Delta$")
    ax.set_ylabel(r"measured centroid shift $\langle q\rangle / g$")
    ax.set_title(
        r"Validity condition: the weak value is recovered only for $\Delta \gg |A_w|$",
        fontsize=11,
    )
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=9, loc="lower right")

    fig.tight_layout()
    fig.savefig("figures/validity_sweep.png", dpi=200)
    print("\nwrote figures/validity_sweep.png")


if __name__ == "__main__":
    main()
