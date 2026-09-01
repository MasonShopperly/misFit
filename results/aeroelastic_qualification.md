# Gradient qualification and heuristic comparison

Run 2026-08-06. The design points, the probe directions and every comparator threshold were frozen
before any check or comparator was evaluated; the thresholds and their motivations are tabulated
below as they were fixed.

Two questions are answered here, and they are different questions. The first is whether a supplied
gradient is a derivative of the objective it is paired with. The second is whether a cheap
aeroelastic state variable can predict where that gradient stops being a useful descent direction.
Neither is the submission's headline; the validity boundary in
[`validity_regime.md`](validity_regime.md) is.

The check used below is `scripts/misfit_check.run_check`. The aeroelastic objective is not a served
Tesseract, so it is given callables rather than URLs; the criterion, the sweep and the verdict logic
are unchanged. The submission's own qualification runs through the platform's
`tesseract-runtime check-gradients` against the composed Tesseract instead
([`native_composed_check.md`](native_composed_check.md)).

## Derivative-pair sanity check

Four objective/gradient pairings, six design points, four probe directions each.

| pair | objective | gradient | verdict at every point | fitted order, min–max over 24 probes |
|---|---|---|---|---|
| `matched-coupled` | coupled | coupled adjoint | **PASS** 6/6 | 1.964 – 2.004 |
| `matched-rigid` | rigid | rigid | **PASS** 6/6 | 2.000 – 2.000 |
| `crossed-rigid` | coupled | rigid | **FAIL** 6/6 | **1.000 – 1.000** |
| `crossed-frozen` | coupled | frozen-deformation | **FAIL** 6/6 | **1.000 – 1.000** |

The range is reported rather than a single figure because the worst `matched-coupled` probe fits
1.964, not 2.00: these are least-squares orders over finite-difference remainders near machine
precision, where cancellation moves the third decimal. Order 1 is the analytic signature of a
gradient that is not a derivative of the objective it is paired with, and the two crossed rows sit
there to within 2e-04.

24 objective calls and 1 gradient call per point, per pair.

Each provider passes against its own model. The rigid gradient is a correct gradient — of the rigid
model, at order 2.00, at every point tested, including points deep inside the region where it is
useless for the coupled problem. The failure is in the pairing rather than in either component, so
nothing local to either one can detect it; the crossed pairings are the only rows that do.

## Step usefulness is a different question

`crossed-rigid` FAILS at every point, including the two where the
[validity map](../aeroelastic/records/validity_map.json) shows the rigid gradient is still
a good descent direction (r̂ ≈ 1.73).

That is not a contradiction. The two tests ask different things:

- **The Taylor-order check** asks whether this gradient is the derivative of this objective. The
  answer is no, everywhere, and it is no from the first iteration.
- **The r̂ criterion** asks whether a step along this direction is still worth taking. The answer is
  yes until the design reaches the washout band.

A gradient can be the wrong derivative and still point downhill. Which question matters depends on
what is being decided: the first qualifies a provider once, before an optimizer starts; the second
would have to be asked at every iteration, and nothing here measures whether that would be worth
its cost.

## Predeclared aeroelastic heuristics

If a cheap state variable predicted the invalid region, no derivative-level check would be needed to
find it. Four candidates were predeclared and scored against the committed validity map's firing
set: **31 firing of 289 designs.**

These are the four as they were frozen, before any of them was evaluated. Each threshold has a
stated physical motivation; **none of the four numbers is established by a citation**, and saying
otherwise would overstate them. What predeclaration buys here is that no threshold could be chosen
to fit an outcome, not that the literature nominated these values.

| comparator | formula | threshold | motivation for the number |
|---|---|---|---|
| dynamic-pressure ratio | `q / q_D(s)` | 0.80 | a conventional divergence margin; flight is kept below it |
| maximum elastic twist | `max ｜θ_e｜` | 5° | the small-angle limit past which a linear aeroelastic model stops being defensible |
| twist cancellation ratio | `max ｜θ_e｜ / max ｜θ_geo｜` | 1.0 | **this study's own account of the mechanism** — elastic washin comparable to geometric washout |
| load redistribution | `‖l_coupled − l_rigid‖ / ‖l_rigid‖` | 0.25 | a quarter of the load moved, a conventional point at which a rigid load distribution is no longer representative |

Each is evaluated on the same 289-design grid as the committed validity map and scored against that
map's firing set as ground truth. The map is produced by
[`validity_map.py`](../aeroelastic/studies/validity_map.py); a re-run reproduces all 289
classifications and both counts.

| comparator | threshold | TP | FP | FN | TN | accuracy | needs |
|---|---|---|---|---|---|---|---|
| dynamic-pressure ratio | 0.80 | 9 | 42 | 22 | 216 | **0.7785** | coupled state |
| maximum elastic twist | 5° | 12 | 68 | 19 | 190 | 0.6990 | coupled state |
| twist cancellation ratio | 1.0 | 10 | **181** | 21 | 77 | **0.3010** | coupled state |
| load redistribution | 0.25 | 9 | 61 | 22 | 197 | 0.7128 | coupled + rigid |

None of the four discriminates. The best, dynamic-pressure ratio, misses **22 of 31** true firings
while raising 42 false alarms, at an accuracy a constant "never fires" beats outright at 0.893, since
only 10.7 % of designs fire.

The twist-cancellation ratio scores worst, at 0.3010 with 181 false positives, and it was
predeclared because the validity map's shape suggests elastic washin cancelling geometric washout is
the mechanism. As a description of where firing happens that still looks right. As a predictor it is
the weakest of the four. A correct account of a mechanism is not the same thing as a usable
threshold on it, and it was scored at the value it was predeclared at rather than tuned afterwards.

No threshold was adjusted after scoring, and none of the four is reported with a post-hoc best
value.

## What this does and does not establish

The region where the rigid gradient stops differentiating the coupled objective is not predicted by
any of the four aeroelastic state variables tested. All four are functions of operating-point state,
while the governing quantity — Carter's relative gradient error — has a design-space norm in its
denominator that operating-point state cannot see
([`validity_regime.md`](validity_regime.md) §7).

Four comparators are not the space of possible heuristics. A fifth, built with knowledge of the map,
could do better; that would be a fitted threshold rather than a predeclared one, and nothing here
excludes it. The result is that four obvious candidates, chosen in advance, do not work on this wing.

## Reproduce

```bash
.venv/bin/python aeroelastic/studies/validity_map.py    # the firing set, ~13 min
.venv/bin/python aeroelastic/studies/qualification.py   # ~4 min
```
