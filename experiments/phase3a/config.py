# SPDX-License-Identifier: Apache-2.0
"""Frozen configuration for the gated trust-region experiment.

Every constant below was fixed before any decisive result was inspected, and each carries the
published source it is taken from. Nothing here is edited in light of an outcome; a later change
appears as a separate commit with its reason.

None of these is a *detection* threshold. The gradient-trust signal is a sign test with no tunable
tolerance, and the stationarity certificate reuses the optimizer's own gradient tolerance rather
than introducing a new one.

`TRConfig` and `TR` are what the aeroelastic drivers use, by way of
[`experiments/phase3b`](../phase3b). The problem, port and accounting constants describe the
synthetic coarse-gradient test problem this optimizer was developed and validated against; that
study is not part of this release and its driver is not included.
"""
from __future__ import annotations

from dataclasses import dataclass

# --------------------------------------------------------------- the synthetic test problem
D_DIM = 8
N_FINE = 399                 # the objective grid
N_COARSE_DEFAULT = 19        # the gradient source -- the deliberately corrupted one
SEED = 20260803              # fixes the 8 starts, so every arm is scored on the same points
N_STARTS = 8

PORT_OBJECTIVE = 8801
PORT_GRADIENT = 8802
PORT_VERIFIER = 8803

# --------------------------------------------------------------------------- verifier
# Held fixed across every arm so that the observable is identical and the arms are comparable.
H_FD = 1e-5                  # central-difference probe step
NOISE_FLOOR = 1e-9           # relative to |J|; a priori from CD error analysis, not fitted


@dataclass(frozen=True)
class TRConfig:
    """Trust-region constants.

    eta_1, eta_2, gamma_1, gamma_2 are the values printed for the Basic Trust-Region algorithm in
    Conn, Gould & Toint, *Trust-Region Methods*, SIAM (2000), Algorithm BTR (ch. 6), which are also
    the values used in the worked example of Nocedal & Wright, *Numerical Optimization* 2nd ed.,
    ch. 4. They are textbook defaults, adopted without modification.
    """

    # --- acceptance and radius update (CGT Algorithm BTR)
    eta_1: float = 0.01      # accept the step if rho >= eta_1
    eta_2: float = 0.9       # "very successful": expand the radius
    gamma_1: float = 0.5     # contraction factor
    gamma_2: float = 2.0     # expansion factor

    # --- radius bounds. delta_0 is a *problem-scale* choice, not a tuned one: the design-space
    #     distance from the frozen starts to the reference design has median 2.45, so delta_0 = 0.1
    #     is a conservative ~4% of that. Swept over {0.01, 0.1, 1.0} as a required sensitivity check.
    delta_0: float = 0.1
    delta_max: float = 10.0
    delta_min: float = 1e-12   # below this, report radius_collapse -- a loud failure, not convergence

    # --- termination
    gtol_rel: float = 1e-6     # stop when ||g_k|| <= gtol_rel * max(1, ||g_0||)
    maxiter: int = 200         # a budget, not a threshold; how often it binds is reported

    # --- quasi-Newton memory
    memory: int = 5                    # standard L-BFGS memory
    curvature_eps: float = 1e-8        # skip pair unless s.y > curvature_eps * ||s|| * ||y||

    # --- subproblem solver
    subproblem_tol: float = 1e-10      # |‖s‖ - delta| / delta at the boundary solution
    subproblem_maxit: int = 100


TR = TRConfig()

# --------------------------------------------------------------------------- gate policies
# off      : no probe at all -- the ungated trust-region baseline (its ratio test is still active)
# observe  : probe every iteration, record the verdict, ACT ON NOTHING. Produces a bitwise-identical
#            trajectory to `off` and is the instrument for the redundancy question: it pairs each
#            probe verdict with the rho the ratio test computed for the same step.
# m1       : act on the per-iteration directional-consistency probe
# m2       : act only on the stationarity certificate at the proposed stopping point
# m1m2     : both
GATE_MODES = ("off", "observe", "m1", "m2", "m1m2")

# --------------------------------------------------------------------------- accounting
# One "objective-equivalent unit" is one evaluation of the fine objective J. A gradient call is
# counted as one unit as well (a VJP costs about one forward solve plus one adjoint solve; counting
# it as one is the convention throughout). The driver-side apply count, the verifier-side apply
# count and the gradient count are reported separately as well as combined, so a reader can
# re-derive any of the three from the record rather than trusting the total.
FD_GRADIENT_APPLIES = 2 * D_DIM      # central differences: the no-derivative-endpoint fallback
