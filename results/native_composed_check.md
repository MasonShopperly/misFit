# The platform's own checker, asked the cross-component question

**Verdict: `NATIVE_DISCRIMINATES`.** Run 2026-08-06. The points, the pairings and the invocation
parameters were frozen before the composed component existed. Record:
[`../aeroelastic/records/native_composed_check.json`](../aeroelastic/records/native_composed_check.json),
re-derived line by line by
[`../aeroelastic/verification/check_native_composed.py`](../aeroelastic/verification/check_native_composed.py).

## 1. An earlier claim here was wrong

The following was the assumption this experiment was built to test:

> `tesseract-runtime check-gradients` compares a derivative endpoint against finite differences of
> the **same module's** `apply`. It therefore cannot ask whether a derivative belongs to the
> assembled coupled objective, because that objective lives in neither component.

The first sentence is true. The second does not follow from it. It is a statement about where the
component boundary was drawn, and this project drew that boundary in exactly one place and never
tried the other.

`coupled.C1` draws it round the composition. It exposes the assembled trimmed objective as one
Tesseract and holds **no physics**: no `aero_struct` import, no solver, no autodiff, not one copy of
either component. It holds two HTTP clients, the partitioned fixed point, the two-point trim, the
transposed adjoint loop, and the 40×3 matrix that maps three design control points onto forty
spanwise stations — the *design* parameterisation, which belongs to neither component because the
design vector does not exist inside either one.

Then the platform's own instrument is pointed at it: its own central differences, its own default
`eps = 1e-4` and `rtol = 0.1`, its own index sampling, its own three endpoints.

## 2. Result

Three operating points × three declared pairings × three derivative endpoints, 60 sampled indices
per endpoint, seed `20260806`.

| point | `q/q_D` | pairing | jacobian | jvp | vjp | failures |
|---|---|---|---|---|---|---|
| `before-a` | 0.371 | matched-coupled | passed | passed | passed | 0 / 180 |
| `before-a` | 0.371 | matched-rigid | passed | passed | passed | 0 / 180 |
| `before-a` | 0.371 | **crossed-rigid** | **failed** | **failed** | **failed** | **180 / 180** |
| `inside-a` | 0.612 | matched-coupled | passed | passed | passed | 0 / 180 |
| `inside-a` | 0.612 | matched-rigid | passed | passed | passed | 0 / 180 |
| `inside-a` | 0.612 | **crossed-rigid** | **failed** | **failed** | **failed** | **180 / 180** |
| `design` | 0.747 | matched-coupled | passed | passed | passed | 0 / 180 |
| `design` | 0.747 | matched-rigid | passed | passed | passed | 0 / 180 |
| `design` | 0.747 | **crossed-rigid** | **failed** | **failed** | **failed** | **102 / 180** |

**Both providers are correct, and the platform says so.** `matched-rigid` — the rigid gradient
against the *rigid* objective — passes everywhere. The rigid provider is not a broken gradient; it
is the exact derivative of a different model. Only the **pairing** fails.

## 3. What the rejection actually says at the design point

The platform prints the value it rejected. At the committed optimized design:

| design index | rigid gradient, declared | coupled objective, central difference |
|---|---|---|
| 0 — root twist | **+2.951** | −1.69e−06 |
| 1 — mid twist | **−0.844** | +1.13e−06 |
| 2 — tip twist | **−2.107** | +5.59e−07 |
| 3 — root stiffness | +0.0435 | +0.0412 |
| 4 — mid stiffness | +0.0869 | +0.0891 |
| 5 — tip stiffness | +0.0435 | +0.0435 |

The rigid provider asserts a strong descent direction in twist at a point where the coupled
objective is **stationary to six decimal places**. Follow it and the optimizer walks away from the
optimum with full confidence.

**And three of the six components agree.** The stiffness sensitivities are dominated by the mass
term, which is identical in both models, so they land inside the platform's 10 % tolerance and pass.
That is why `design` reports 102 of 180 failures and not 180: **a check that had sampled only the
stiffness indices at this point would not have fired.** The discrimination comes from the twist
components, and it is the *coverage* of the platform's sampling — not the sharpness of its
criterion — that catches it here. At `before-a` and `inside-a` all six components are rejected, so
this is a property of the design point, not of the method.

## 4. What it cost

Counted, not estimated — every HTTP call the facade made is recorded.

| invocation | `apply` evaluations | A1 calls | S1 calls | wall |
|---|---|---|---|---|
| `design` / matched-coupled | 13 | 15,282 | 15,282 | 74.9 s |
| `design` / **crossed-rigid** | 13 | 5,580 | 5,580 | 28.6 s |
| `design` / matched-rigid | 13 | 165 | 165 | 1.7 s |

Thirteen evaluations of the assembled objective — twelve central-difference perturbations plus the
base point — cover **all six design components on all three derivative endpoints**. The component
call counts differ by two orders of magnitude between pairings because the coupled objective is a
fixed point whose round-trip count is set by `q/q_D`, while the rigid objective is one call.

The 13 evaluations are set by `--max-evals`, **not** by the design dimension: the platform samples
indices, so the same six-index budget applies at six design variables or six thousand. That is
worth stating precisely because the opposite claim — that finite differences are expensive in high
dimension — is the wrong argument here and this project must not make it.

## 5. What this does not show

- **Nothing about containers.** `coupled.C1` is exercised through `TESSERACT_API_PATH`, exactly as
  [`run_platform_checker_ae.py`](../aeroelastic/verification/run_platform_checker_ae.py) exercises A1 and S1. No
  image was built and none was served.
- **Nothing about the fourth pairing.** `crossed-frozen`, the fourth row of the committed
  qualification table, is defined by `jax.lax.stop_gradient` on the coupled state and has no served
  expression. It was **not attempted**.
- **Nothing past divergence.** The frozen point `after` (`q/q_D = 1.0085`) is excluded and stated as
  excluded: past divergence the partitioned fixed point does not converge, so the facade cannot
  evaluate the objective there at all. That is a limitation of partitioned coupling and of this
  experiment, not of the checker.
- **Nothing about whether this route beats the alternatives.** Stock `scipy.optimize.check_grad`,
  handed the same two served callables, reaches the same three verdicts in far fewer evaluations.
  This experiment measures what the platform's own tool says about the assembled objective, not
  which instrument is cheapest.

## 6. The first execution recorded nothing, and that is in the record

The driver's first run produced exactly the verdict table above and **was refused**: the HTTP call
counter reported zero calls to both components in all nine invocations, because the runtime imports
the API module more than once and the empty instance's `atexit` handler clobbered the working
instance's totals. By the rule set beforehand — a facade that answers without asking A1 and S1 has
tested nothing — the coverage guard withheld the record rather than publishing nine invocations at
zero calls.

The counter fix and the raised `--max-failures` are recording-only changes, and "recording-only" is
an assertion until it is proved. The driver carries the first run's nine (verdict, failures, checks)
triples as `PRIOR_RUN` and **fails if any of them fails to reproduce**. They all reproduced.
