"""
Weak values in the Aharonov-Albert-Vaidman (AAV) setup.

Physical setup (AAV 1988, PRL 60(14), section III):

  - A spin-1/2 particle is pre-selected in |i>, weakly coupled to a Gaussian
    pointer via H = g(t) p A, and post-selected in |f>.
  - The observable is A = sigma_z, with eigenvalues a = +1, -1.
  - The pointer starts in phi(q) = (2 pi D^2)^(-1/4) exp(-q^2 / (4 D^2)),
    so |phi(q)|^2 is a Gaussian of standard deviation D.

After the weak interaction the joint state is entangled; projecting onto |f>
leaves the *unnormalised* post-selected pointer wavefunction

    Phi_f(q) = c_+ phi(q - g) + c_- phi(q + g),      c_a = <f|a><a|i>

This module works with that exact expression rather than its first-order
expansion, so the finite-D corrections to the pointer shift are kept.

The weak value is

    A_w = (c_+ - c_-) / (c_+ + c_-)

and for D >> |A_w| the post-selected pointer distribution is approximately
Gaussian with mean g * A_w -- which may lie far outside the eigenvalue
range [-1, +1]. That is the whole point of the effect.

Reference:
  [1] Aharonov, Albert & Vaidman, PRL 60, 1351 (1988)
  [2] Duck, Stevenson & Sudarshan, Phys. Rev. D 40, 2112 (1989)
  [3] Ferrie & Combes, PRL 113, 120404 (2014)  -- the critical view
"""

from dataclasses import dataclass

import numpy as np

__all__ = ["WeakMeasurement", "amplitudes_for_weak_value"]


def amplitudes_for_weak_value(A_w):
    """Pre/post-selection amplitudes c_+, c_- giving a target weak value.

    Take |f> = |+x> = (|+z> + |-z>)/sqrt(2) and

        |i> = cos(theta)|+z> + sin(theta)|-z>,   theta = pi/4 - arctan(A_w)

    Then c_a = <f|a><a|i> gives

        A_w = (c_+ - c_-) / (c_+ + c_-) = tan(pi/4 - theta)

    as required. For A_w = 100 this yields c_+ / c_- ~ -101/99: two nearly
    equal and opposite amplitudes whose near-cancellation in the denominator
    is what produces the anomalously large pointer shift.
    """
    theta = np.pi / 4 - np.arctan(A_w)
    c_plus = np.cos(theta) / np.sqrt(2)
    c_minus = np.sin(theta) / np.sqrt(2)
    return c_plus, c_minus


@dataclass
class WeakMeasurement:
    """One AAV weak-measurement configuration.

    Parameters
    ----------
    A_w : float
        Target weak value of sigma_z.
    Delta : float
        Standard deviation of the initial pointer position distribution.
        The AAV validity condition is Delta >> |A_w| * g.
    g : float
        Coupling strength (the shift each eigenvalue would produce in a
        strong measurement). Defaults to 1, so pointer readings are in
        units of the eigenvalue spacing.
    """

    A_w: float = 100.0
    Delta: float = 1000.0
    g: float = 1.0

    def __post_init__(self):
        self.c_plus, self.c_minus = amplitudes_for_weak_value(self.A_w)

    # -- pointer wavefunction ------------------------------------------------

    def _phi(self, q):
        """Initial Gaussian pointer wavefunction, real and normalised."""
        return (2 * np.pi * self.Delta**2) ** -0.25 * np.exp(
            -(q**2) / (4 * self.Delta**2)
        )

    def pointer_wavefunction(self, q):
        """Post-selected pointer wavefunction Phi_f(q) (unnormalised)."""
        return self.c_plus * self._phi(q - self.g) + self.c_minus * self._phi(
            q + self.g
        )

    def pointer_density(self, q):
        """|Phi_f(q)|^2, unnormalised. This is the sampling target."""
        return self.pointer_wavefunction(q) ** 2

    # -- exact analytic results ----------------------------------------------

    def postselection_probability(self):
        """Probability that a particle survives post-selection.

            P = c_+^2 + c_-^2 + 2 c_+ c_- exp(-g^2 / 2 D^2)

        For A_w = 100, D = 1000 this is ~1e-4: roughly one particle in ten
        thousand survives. The large pointer shift is not free.
        """
        overlap = np.exp(-self.g**2 / (2 * self.Delta**2))
        return (
            self.c_plus**2
            + self.c_minus**2
            + 2 * self.c_plus * self.c_minus * overlap
        )

    def exact_mean_shift(self):
        """Exact <q> of the post-selected pointer, to all orders in g/D.

            <q> = g (c_+^2 - c_-^2) / P

        This tends to g * A_w as D -> infinity, and deviates measurably
        once the validity condition Delta >> |A_w| is relaxed.
        """
        return (
            self.g
            * (self.c_plus**2 - self.c_minus**2)
            / self.postselection_probability()
        )

    # -- sampling ------------------------------------------------------------

    def sample(self, n, rng, batch=1_000_000):
        """Draw n pointer readings from |Phi_f(q)|^2 by rejection sampling.

        Sampling the squared wavefunction directly -- rather than sampling
        the two eigenvalue branches and mixing them classically -- is what
        preserves the interference term 2 c_+ c_- phi(q-g) phi(q+g). That
        cross term is the entire effect; a classical mixture of the two
        branches would give a mean inside [-1, +1].

        The proposal is a Gaussian centred on the exact mean shift and 1.4x
        wider than the target. Centring on the exact mean rather than on
        g * A_w matters once Delta is comparable to |A_w|: there the pointer
        distribution is no longer centred near g * A_w (it becomes bimodal,
        with a node where the two branches cancel), and a proposal centred
        on g * A_w would reject almost everything.
        """
        loc = self.exact_mean_shift()
        scale = 1.4 * self.Delta

        # Bound M such that target(q) <= M * proposal(q) everywhere.
        grid = np.linspace(loc - 8 * scale, loc + 8 * scale, 200_001)
        proposal_pdf = np.exp(-((grid - loc) ** 2) / (2 * scale**2)) / (
            scale * np.sqrt(2 * np.pi)
        )
        M = 1.05 * np.max(self.pointer_density(grid) / proposal_pdf)

        out = np.empty(n)
        filled = 0
        while filled < n:
            m = min(batch, int(1.6 * (n - filled)) + 1000)
            q = rng.normal(loc, scale, m)
            prop = np.exp(-((q - loc) ** 2) / (2 * scale**2)) / (
                scale * np.sqrt(2 * np.pi)
            )
            keep = q[rng.random(m) < self.pointer_density(q) / (M * prop)]
            take = min(len(keep), n - filled)
            out[filled : filled + take] = keep[:take]
            filled += take
        return out
