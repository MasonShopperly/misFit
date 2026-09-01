# aeroelastic

The wing: the three Tesseracts, the shared physics and objective, the drivers that produce every
committed record, and the records themselves.

← [repository root](../README.md) · model and mathematics:
[`technical_writeup.md` §1–§2](../technical_writeup.md#1-problem-and-model) · how to run any of
this: [`docs/reproduce.md`](../docs/reproduce.md)

## Components

Each directory is a Tesseract build context and has its own README.

| | role | differentiation |
|---|---|---|
| [`a1_aero/`](a1_aero/README.md) | `aero.A1`, lifting-line aerodynamics | JAX autodiff |
| [`s1_structure/`](s1_structure/README.md) | `struct.S1`, cantilever torsion beam | hand-derived adjoint, NumPy and SciPy |
| [`c1_coupled/`](c1_coupled/README.md) | `coupled.C1`, the assembled objective | none of its own; delegates to A1 and S1 |

## Shared code

| file | what it is |
|---|---|
| [`aero_struct.py`](aero_struct.py) | the physics: lifting line, torsion beam, transfer, trim, the coupled fixed point |
| [`model.py`](model.py) | the reference wing, the flight condition and the trimmed objective every experiment is scored on |

## Experiments

Each writes the record beside it and is reported in [`results/`](../results/README.md).

| driver | record | report |
|---|---|---|
| [`validity_map.py`](validity_map.py) | [`validity_map.json`](validity_map.json) | the 289-design sweep behind the 31 and the 30 |
| [`validity_regime.py`](validity_regime.py) | [`validity_regime.json`](validity_regime.json) | [validity regime](../results/validity_regime.md) |
| [`qualification.py`](qualification.py) | [`qualification.json`](qualification.json) | [qualification](../results/aeroelastic_qualification.md) |
| [`sweep_speed.py`](sweep_speed.py) | [`speed_sweep.json`](speed_sweep.json) | the re-scoring across speed, and the ~57 m/s reversal |
| [`run_served_optimize.py`](run_served_optimize.py) | [`served_optimize.json`](served_optimize.json) | [application result](../results/aeroelastic_wing.md) |
| [`run_native_composed_check.py`](run_native_composed_check.py) | [`native_composed_check.json`](native_composed_check.json) | [composed derivative check](../results/native_composed_check.md) |
| [`run_platform_checker_ae.py`](run_platform_checker_ae.py) | [`platform_checker_ae.json`](platform_checker_ae.json) | `check-gradients` on each component alone: 0 failures in 14,994 |
| [`make_wing_figure.py`](make_wing_figure.py) | [`wing_figure.json`](wing_figure.json) | draws `docs/figures/aeroelastic_wings.png` |

## Verification

| file | what it checks | record |
|---|---|---|
| [`validate.py`](validate.py) | the solvers against closed-form theory | [`validation.json`](validation.json) |
| [`verify_adjoint.py`](verify_adjoint.py) | `struct.S1`'s hand adjoint three ways: dot-product identity, finite differences, a JAX reference | console |
| [`run_served.py`](run_served.py) | the coupled forward solve and transposed adjoint over HTTP against a monolithic reference | [`served_verification.json`](served_verification.json) |

`run_served.py`, `run_served_optimize.py` and `run_native_composed_check.py` bind ports 8811 and
8812 and must be run one at a time. `served/` appears when they run and holds only server logs and
call counts, which are ignored by git.
