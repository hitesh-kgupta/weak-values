# Weak values: how a spin-½ can read 100

A Monte Carlo simulation of the Aharonov–Albert–Vaidman (AAV) weak measurement
protocol, reproducing the result that a weak measurement of σ_z on a
pre- and post-selected spin-½ particle yields a pointer shift of **100** —
far outside the eigenvalue range [−1, +1].

Course project, Department of Physics, IIT Delhi (Jan–May 2026), supervised by
Prof. Suprit Singh. Simulation and numerics by Hitesh Kumar Gupta; project with
Manav Vaibhav Bakshi and Tushar.

## The effect

A spin-½ particle is prepared in |i⟩, coupled weakly to a Gaussian pointer of
width Δ via `H = g(t) p̂ Â`, and post-selected in |f⟩. Projecting the entangled
state onto |f⟩ leaves the unnormalised pointer wavefunction

```
Φ_f(q) = c₊ φ(q − g) + c₋ φ(q + g),        c_a = ⟨f|a⟩⟨a|i⟩
```

whose centroid sits at `g·A_w` with

```
A_w = (c₊ − c₋) / (c₊ + c₋)
```

For A_w = 100 the amplitudes are in the ratio c₊/c₋ ≈ −101/99. Their near
cancellation in the denominator — *not* any anomalous eigenvalue — is what
produces the large shift. The effect is interference, and it costs something:
the post-selection probability is ≈ 1.0 × 10⁻⁴, so roughly one particle in ten
thousand survives.

## Why rejection sampling

The simulation samples `|Φ_f(q)|²` directly rather than sampling the two
eigenvalue branches and mixing them classically. That distinction is the whole
point: the cross term `2c₊c₋ φ(q−g) φ(q+g)` carries the quantum interference,
and a classical mixture of the two branches would give a mean inside [−1, +1].

Sampling the squared wavefunction preserves it.

## Results

![Running mean converging to the weak value](figures/convergence.png)

![Validity condition sweep](figures/validity_sweep.png)

**`figures/convergence.png`** — a single reading is uninformative because
Δ ≫ |A_w|, but averaging over N post-selected particles shrinks the uncertainty
as Δ/√N while the mean stays at A_w. Three independent seeds converge to
99.75 ± 0.7 against an exact value of 99.751.

**`figures/validity_sweep.png`** — sweeping Δ confirms the AAV validity
condition Δ ≫ |A_w|. At Δ = 20 the measured shift is only 13.8; by Δ = 1000 it
is 99.75. Monte Carlo points track the exact all-orders result across the full
range, and the growing error bars show the cost of large Δ: better accuracy per
particle, more particles needed.

| Δ | Δ/\|A_w\| | measured shift | exact |
|---:|---:|---:|---:|
| 20 | 0.2 | 13.77 | 13.75 |
| 118 | 1.2 | 84.79 | 84.75 |
| 385 | 3.9 | 98.43 | 98.34 |
| 1000 | 10 | 99.90 | 99.72 |

The exact centroid is computed analytically to all orders in g/Δ,

```
⟨q⟩ = g (c₊² − c₋²) / (c₊² + c₋² + 2c₊c₋ e^(−g²/2Δ²))
```

which the simulation reproduces without using it as an input.

## Running

```bash
pip install -r requirements.txt
python run_convergence.py       # figures/convergence.png   (~1 min)
python run_validity_sweep.py    # figures/validity_sweep.png
python -m pytest test_weak_values.py -q
```

## Files

| file | contents |
|---|---|
| `weak_values.py` | pointer wavefunction, exact analytic results, rejection sampler |
| `run_convergence.py` | law-of-large-numbers convergence figure |
| `run_validity_sweep.py` | Δ sweep testing the validity condition |
| `test_weak_values.py` | checks sampler against analytic mean, variance, normalisation |

## A caveat worth stating

Weak values are not universally read as physically meaningful. Ferrie and
Combes (2014) argue they are a statistical artifact of post-selection, and the
position taken here is the conservative one: the weak value is an effective
pointer shift conditioned on both preparation and post-selection, not an
intrinsic property of an individual particle or of the ensemble.

## References

1. Y. Aharonov, D. Z. Albert, L. Vaidman, *How the result of a measurement of a
   component of the spin of a spin-½ particle can turn out to be 100*,
   Phys. Rev. Lett. **60**, 1351 (1988).
2. I. M. Duck, P. M. Stevenson, E. C. G. Sudarshan, *The sense in which a "weak
   measurement" of a spin-½ particle's spin component yields a value 100*,
   Phys. Rev. D **40**, 2112 (1989).
3. C. Ferrie, J. Combes, *Weak value amplification is suboptimal for estimation
   and detection*, Phys. Rev. Lett. **113**, 120404 (2014).
4. O. Hosten, P. Kwiat, *Observation of the spin Hall effect of light via weak
   measurements*, Science **319**, 787 (2008).
