# Cross-component qualification separates the pairs perfectly; no physics heuristic replaces it

Run 2026-08-06. The points and thresholds were fixed **before any check or comparator was
evaluated**.

The check is the shipped one: `scripts/misfit_check.run_check`, the same core the CLI wraps. What
differs is the transport — the aeroelastic objective is not yet a served Tesseract, so the check is
given callables rather than URLs. The criterion, the sweep and the verdict logic are unchanged.

## Part 1 — four pairs, six frozen points

| pair | objective | gradient | verdict at every point | fitted order |
|---|---|---|---|---|
| `matched-coupled` | coupled | coupled adjoint | **PASS** 6/6 | 2.00 |
| `matched-rigid` | **rigid** | rigid | **PASS** 6/6 | 2.00 |
| `crossed-rigid` | coupled | rigid | **FAIL** 6/6 | **1.00** |
| `crossed-frozen` | coupled | frozen-deformation | **FAIL** 6/6 | **1.00** |

24 objective calls and 1 gradient call per point, per pair.

This is the engineering result the study was written to test, and it holds exactly:

> **Each provider passes its own component-local derivative test. The cross-component check
> identifies the pair that is not a derivative relationship at all.**

The rigid gradient is a correct gradient — of the rigid model, at order 2.00, at every point
including deep inside the region where it is useless for the coupled problem. Nothing local to
either component can see the defect; only the crossed pairing does.

## The distinction that matters, and it is not a contradiction

`crossed-rigid` FAILS at **every** point, including the two where the
[validity map](../experiments/aeroelastic_spike/validity_map.json) shows the rigid gradient is
still a perfectly good descent direction (r̂ ≈ 1.73).

These answer different questions.

- The **Taylor-order check** asks *is this gradient the derivative of this objective?* The answer is
  no, everywhere, and it has been no since the first iteration.
- The **r̂ futility certificate** asks *is a step along this direction still worth taking?* The
  answer is yes until the design reaches the washout band.

The first is a **provider-qualification** question, answered once, cheaply, before an optimizer
starts. The second is a **step-usefulness** question, and the
baseline matrix shows asking it every iteration costs more than
acting on the answer is worth.

## Part 2 — no predeclared physics comparator predicts the invalid region

Scored against the committed validity map's firing set: **31 firing of 289 designs.** The map is
produced by [`validity_map.py`](../experiments/aeroelastic_spike/validity_map.py); a re-run
reproduces all 289 classifications and both counts.

| comparator | threshold and source | TP | FP | FN | TN | accuracy | needs |
|---|---|---|---|---|---|---|---|
| dynamic-pressure ratio | 0.80, divergence margin | 9 | 42 | 22 | 216 | **0.7785** | coupled state |
| maximum elastic twist | 5°, small-angle limit | 12 | 68 | 19 | 190 | 0.6990 | coupled state |
| **twist cancellation ratio** | 1.0, the mechanism | 10 | **181** | 21 | 77 | **0.3010** | coupled state |
| load redistribution | 0.25, representativeness | 9 | 61 | 22 | 197 | 0.7128 | coupled + rigid |

**None works.** The best, dynamic-pressure ratio, misses **22 of 31** true firings while raising 42
false alarms — an accuracy that a constant "never fires" beats outright at 0.893, since only 10.7 %
of designs fire.

**The comparator that scored worst was my own.** The twist-cancellation ratio was predeclared
because the validity map's shape suggested elastic washin cancelling geometric washout is the
mechanism. As a *description* of where firing happens that still looks right; as a *predictor* it is
the weakest of the four, at 0.3010 with 181 false positives. A correct account of a mechanism is not
the same thing as a usable threshold on it, and the threshold was scored as fixed
beforehand rather than tuned afterwards.

No threshold was adjusted after scoring. None of the four is reported with a post-hoc best value,
because none came close enough for one to be interesting.

## What follows

The region where a simplified gradient stops differentiating the coupled objective is **not**
predictable from the obvious aeroelastic state variables. That is an argument for a derivative-level
check and against a domain heuristic — and it is an argument for using that check **once, to
qualify a provider**, not every iteration to time a switch.

## Reproduce

```bash
.venv/bin/python experiments/aeroelastic_spike/validity_map.py    # the firing set, ~13 min
.venv/bin/python experiments/aeroelastic_spike/qualification.py   # ~4 min
```
