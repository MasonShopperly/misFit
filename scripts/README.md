# scripts

Tooling that consumes the committed records. Nothing here produces evidence — the experiment
drivers live in [`aeroelastic/`](../aeroelastic/README.md).

← [repository root](../README.md) · full route: [`docs/reproduce.md`](../docs/reproduce.md)

| file | role | what it does |
|---|---|---|
| [`aeroelastic_demo.py`](aeroelastic_demo.py) | **run this first** | replays the committed run in under a second and prints every headline table, labelled with where its numbers came from. `--live` serves both components and recomputes, comparing field by field; `--self-test` checks the comparison semantics against planted cases |
| [`check_native_composed.py`](check_native_composed.py) | verify | re-derives every number in [`results/native_composed_check.md`](../results/native_composed_check.md) from its record and fails if any disagrees. No ports, under a second |
| [`make_media.py`](make_media.py) | regenerate | redraws the four published figures from the records. `--check` is a developer byte-comparison, not part of the reproduction route |
| [`misfit_check.py`](misfit_check.py) | legacy | a Taylor-ladder gradient check, no longer used and **not** this submission's qualification route |

## On `misfit_check.py`

Nothing about it is claimed as new: the mechanism is dolfin-adjoint's `taylor_test` criterion,
itself MINPACK-1 `chkder` (1980) with an h-ladder attached, and `scipy.optimize.check_grad` answers
the same question in two evaluations. The submission qualifies through the platform's own
`tesseract-runtime check-gradients` run against `coupled.C1`
([report](../results/native_composed_check.md)).

It ships for one reason: two committed records were produced by it —
[`served_optimize.json`](../aeroelastic/served_optimize.json) step 1 and Part 1 of
[`qualification.json`](../aeroelastic/qualification.json) — and reproducing them requires it
unchanged.
