# SPDX-License-Identifier: Apache-2.0
"""Frozen configuration for the bounded-recovery trust-region experiment.

Every constant was fixed before the experiment was evaluated and is not edited in response to an
implementation detail or an outcome. A later change appears as a separate commit with an explicit
rationale.

No new fitted threshold is introduced here. The futility certificate reuses `eta_1` structurally --
it asks whether the ratio test's own acceptance threshold is reachable at all -- and readmission
reuses `eta_2`. `n_read` and `t_max` are declared heuristic rather than derived, and are swept.

The aeroelastic drivers import `TR`, `RecoveryConfig` and the reason codes from here. The problem,
port and sweep constants describe the synthetic coarse-gradient test problem this optimizer was
validated against; that study is not part of this release and its driver is not included.
"""
from __future__ import annotations

from dataclasses import dataclass

# --------------------------------------------------------------- the synthetic test problem
D_DIM = 8
N_FINE = 399
N_COARSE_DEFAULT = 19
SEED = 20260803              # fixes the starts, so every arm is scored on the same points
N_STARTS = 8

PORT_OBJECTIVE = 8801
PORT_GRADIENT = 8802
PORT_VERIFIER = 8803
PORT_HARMLESS = 8804

# --------------------------------------------------------------------------- verifier (unchanged)
H_FD = 1e-5
NOISE_FLOOR = 1e-9


@dataclass(frozen=True)
class TRConfig:
    """Trust-region constants, identical to the gated experiment's so the two compare directly.

    Conn, Gould & Toint, *Trust-Region Methods*, SIAM (2000), Algorithm BTR (ch. 6). The radius
    update is untouched here, and no radius bound is claimed.
    """

    eta_1: float = 0.01
    eta_2: float = 0.9
    gamma_1: float = 0.5
    gamma_2: float = 2.0
    delta_0: float = 0.1
    delta_max: float = 10.0
    delta_min: float = 1e-12
    gtol_rel: float = 1e-6
    maxiter: int = 200
    memory: int = 5
    curvature_eps: float = 1e-8
    subproblem_tol: float = 1e-10
    subproblem_maxit: int = 100


TR = TRConfig()


@dataclass(frozen=True)
class RecoveryConfig:
    """Bounded-recovery and unlatching policy.

    `k_cap` is swept, not tuned: criteria are scored at the primary K only, and the whole
    trade-off curve is a reported result rather than a selection device.
    """

    k_cap: int = 8                  # primary arm. math.inf reproduces the unbounded latch
    c_purchase: int = 16            # applies per replacement gradient: 2d central differences
    n_read: int = 3                 # consecutive readmission probes AND consecutive rho >= eta_1
    t_max: int = 4                  # mode-transition cap; on exceeding, latch and record
    min_dwell: int = 3              # == n_read: the minimum dwell before a mode may change again


RECOVERY = RecoveryConfig()

# --------------------------------------------------------------------------- frozen sweeps
K_SWEEP = (1, 2, 4, 8, 16, float("inf"))
K_PRIMARY = 8
C_SWEEP = (16, 9)                   # central differences (2d) and forward differences (d+1)
C_PRIMARY = 16

# --------------------------------------------------------------------------- arms
ARMS = ("off", "p3a", "p3b", "diag")
REGIMES = ("correct", "harmful", "harmless")
METHODS = {"tr": False, "trlb": True}          # name -> quasi_newton. `tr` is diagnostic only
CLAIM_METHOD = "trlb"

# --------------------------------------------------------------------------- reason codes
RC_FUTILE = "futile_no_admissible_radius"
RC_READMIT = "readmit_supplied"
RC_OSCILLATION = "oscillation_capped"
RC_CAP = "purchase_cap_exhausted"
RC_DD_NONNEG = "dd_supplied_nonnegative"
RC_ENTER = "enter_replacement"

REASON_CODES = (RC_FUTILE, RC_READMIT, RC_OSCILLATION, RC_CAP, RC_DD_NONNEG, RC_ENTER)

# --------------------------------------------------------------------------- modes
MODE_SUPPLIED = "supplied"
MODE_REPLACEMENT = "replacement"
