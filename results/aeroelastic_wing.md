# The coupled aeroelastic wing — application result

The submission's primary application. Two served Tesseracts hold the two halves of a static
aeroelastic problem; a cross-component check qualifies the gradient providers once; the verified
coupled gradient then tailors the wing.

Every number below is recomputed by the scripts named at the foot of this report.

## Model

Prandtl lifting line in Glauert's Fourier form, coupled to a linear finite-element cantilever
torsion beam. With `y = -(b/2) cos t` and `Γ = 2bV Σ Aₙ sin(nt)`,

```
Σ Aₙ sin(n t) [ sin(t) + n μ ] = μ sin(t) α_tot(t),      μ = a₀c/(4b)
K(s) θ = Pᵀ (w ⊙ τ),      τ = L'(y) · e · c
```

The two meshes deliberately differ — 40 cosine aerodynamic stations against 24 uniform torsion
elements — because in real aeroelasticity they never match. Transfer is conservative in both
directions, so virtual work is preserved rather than only one direction being consistent.

Reference wing: span 16 m, chord 1 m (AR 16), `GJ` = 2.0×10⁵ N·m², elastic axis 0.15c behind the
aerodynamic centre, sea level, 80 m/s, trimmed to `C_L` = 0.50.

**Design variables**: three geometric-twist control points and three log-stiffness control points.
**Objective**: induced drag plus a structural-mass proxy, at fixed trimmed lift.

## Components

| component | physics | differentiation | never sees |
|---|---|---|---|
| `aero.A1` | lifting-line aerodynamics | **JAX autodiff** | that a structure exists |
| `struct.S1` | cantilever torsion | **hand-derived adjoint, NumPy** | what a lift coefficient is |

The forward state is a partitioned fixed point between them. The gradient is that loop transposed:
the aerodynamic VJP feeds the structural VJP feeds the aerodynamic VJP until the adjoint of the
incidence converges. Neither component has a route that avoids the other.

## Validation, against closed forms

| check | target | result |
|---|---|---|
| elliptic wing lift slope | `C_L = a₀α/(1 + a₀/πAR)` | 1.4e-16 relative |
| elliptic wing induced drag | `C_Di = C_L²/(πAR)` | 0.0 relative in float64 |
| cantilever torsion, tip rotation | `θ = t₀L²/(2GJ)` | 1.3e-14 relative (console; not persisted) |
| **strip-theory divergence** | `q_D = π²GJ/(4a₀ec²L²)` | **1.1e-06 relative** |
| **Glauert's rectangular δ at AR 8** | 0.0676, published | **0.0676, nothing fitted** |
| lifting line vs strip theory | should raise `q_D` | 1.291×, correct direction |

Two of these are independent corroboration rather than self-consistency: Glauert's published
monoplane table is reproduced without anything being fitted to it, and the finite-span correction
moves divergence in the direction the literature requires.

## The composition, measured

| | |
|---|---|
| partitioned fixed point vs monolithic coupled solve | **1.6e-12** relative, worst case |
| coupled adjoint across HTTP vs monolithic gradient | **9.0e-11** relative, worst case |
| observed contraction factor of the fixed point | **q/q_D**, to four digits |

The last is worth stating plainly: the number of times the two services must talk is set by how
close the wing is to aeroelastic divergence — 12, 30 and 57 round trips at q/q_D = 0.099, 0.397 and
0.621.

## Gradient qualification

The aerodynamic component is a complete, correct solver with its own derivative endpoints. Asked
for a gradient it returns the exact derivative **of the rigid-wing objective**. The only thing wrong
with it is that the aircraft is not rigid, and no endpoint on that component can say so.

Run **in process**, against callables rather than URLs: the coupled objective is not itself a
served Tesseract, so the four-way comparison is made locally. The **crossed-rigid** row is the one
that also ran over HTTP, inside the served vertical, where it returned the same FAIL at order 1.00.

| pair | verdict | worst fitted Taylor order |
|---|---|---|
| coupled objective + coupled gradient | **PASS** at every point | 1.96 |
| **rigid objective + rigid gradient** | **PASS** at every point | **2.00** |
| coupled objective + rigid gradient | **FAIL** at every point | **1.00** |
| coupled objective + frozen-deformation gradient | **FAIL** at every point | 1.00 |

Order 1 is the analytic signature of a gradient that is not a derivative of the objective it is
paired with. **Cost: 12 evaluations of the coupled objective, once, before the optimizer starts.**

**Driven by the aerodynamic component's own gradient, the same served pipeline reaches a different
wing.** Its own rigid model scores that wing **0.9345** — effectively a tie with the coupled result.
The real coupled aircraft scores it **1.0851: 16.2 % worse**, carrying **19.9 % more induced drag**
at the same trimmed lift and the same structure. Both arms end at the stiffness bound with an
identical mass proxy, so the comparison isolates the aerodynamic consequence alone.

Along the straight path between the two designs the aerodynamic-only gradient fails the descent
test at every one of 41 sampled points — "uphill" here means the measured-to-claimed slope ratio
falls below the same η₁ = 0.01 the diagnostic uses, not merely below zero — with a worst cosine of **−0.997** against the coupled gradient. The slope ratio
reaches −24.4 at the left endpoint, where that gradient sits at its own optimum and the ratio is
ill-conditioned.

## Role selection

**Live per-iteration checking was evaluated and rejected for this application.** It costs +108 %
against a blind switch when a coupled adjoint is available and +30.4 % when it is not, because the
approximate gradient reaches the reference design on 0 of 6 starts — so the switch should happen
immediately and a diagnostic that decides *when* costs more than the answer is worth. A one-time
provider qualification was retained. Full matrix:
`aeroelastic_baseline_matrix.md`.

## Optimization result

L-BFGS-B with box bounds, every objective and gradient crossing the service boundary.

| | |
|---|---|
| objective | 1.3500 → **0.9336**, **30.8 % better** |
| iterations | **30** |
| trimmed lift | `C_L` = **0.5000**, held fixed |
| induced drag | `C_Di` = 0.004987 |
| built-in tip washout | **5.7°** |
| divergence margin | q/q_D = 0.747 |
| structural mass proxy | 0.4966, at the lower stiffness bound |
| wall time | 79.4 s |

| service | `apply` | `vector_jacobian_product` |
|---|---|---|
| `aero.A1` | **12,225** | **2,227** |
| `struct.S1` | **12,225** | **2,227** |

![Two wings, and where the aerodynamic-only gradient stops describing one of them](../docs/figures/aeroelastic_wings.png)

## Limitations

- **Reduced order.** Lifting line plus a torsion beam. Not Navier–Stokes, not a full aircraft, and
  not valid at low aspect ratio, with sweep, in compressible flow, or near stall.
- **Static aeroelasticity only.** No mass axis, so no flutter. On an unswept wing of this
  arrangement flutter can precede divergence, and this model is silent about that — silence is not
  a claim of safety.
- **Synthetic benchmark.** A defensible reference case, not a measured aircraft, and sized by a
  single 1 g cruise objective rather than by the manoeuvre, gust and strength cases that set real
  wing stiffness.
- **The optimizer spends divergence margin.** Both arms drive torsional stiffness to their lower
  bound and end at `q/q_D` = 0.747 against 0.371 at the starting design. The bound stops them, not a
  stability constraint.
- **Qualification is local and directional.** It certifies the pairing at the points and directions
  tested. It is not a proof of global correctness.
- **No cost advantage is claimed for continuous checking**; the opposite was measured.
- **No novelty is claimed for the aerostructural solver.** OpenAeroStruct and MACH-Aero already do
  coupled aerostructural optimisation with analytic coupled adjoints.
- **No container image was built.** Components are served process-level via `tesseract-runtime`.
  - **Update, 2026-08-09.** Both headline components now build with
    `tesseract build`, serve as containers with the port published, and return values matching the
    source they were built from at exactly zero relative error over six checks. Still true: the
    demo path serves process-level, the four-component build path has never run end to
    end, and no image has been pushed anywhere.

## Reproduce

```bash
.venv/bin/python scripts/aeroelastic_demo.py                       # replay, under a second
.venv/bin/python scripts/aeroelastic_demo.py --live                # serve, qualify, optimize
.venv/bin/python experiments/aeroelastic_spike/validate.py         # closed-form checks
.venv/bin/python experiments/aeroelastic_spike/verify_adjoint.py   # the hand adjoint, three ways
.venv/bin/python experiments/aeroelastic_spike/qualification.py    # the four pairs
```

## Evidence

`aeroelastic_baseline_matrix.md` ·
[`aeroelastic_qualification.md`](aeroelastic_qualification.md) ·
`aeroelastic_served_vertical.md` ·
decision ·
sources
