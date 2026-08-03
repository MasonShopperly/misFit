# SPDX-License-Identifier: Apache-2.0
"""Trust-region optimizer whose model may be built from an untrustworthy, opaque gradient.

An earlier design gated an optimizer by *substituting* a finite-difference gradient underneath
scipy's L-BFGS-B. That corrupted the quasi-Newton curvature memory -- the pairs (s, y) were formed
from gradients of two different functions -- and on one corruption left the objective 1.73x worse
than no test at all. This module removes that failure by construction:

  * the optimizer owns the gradient source explicitly; nothing is swapped inside a callback;
  * every curvature pair is tagged with the epoch of the source that produced it, and the memory is
    flushed when the source changes, so B_k always approximates the Hessian of ONE fixed function;
  * step acceptance is the standard trust-region ratio test, whose `ared` comes from the true
    objective and whose `pred` comes from the current epoch's model -- one coherent objective/model
    relationship per state.

The interface-only trust signal never edits the gradient in place. It can only (M1) declare the
current model invalid, which forces an explicit, logged escalation of the gradient source, or
(M2) refuse to certify a proposed stopping point.

Nothing in this module may query a derivative endpoint of the *objective* component: `ObjectiveClient`
exposes `J` only. The supplied gradient comes from a separate `GradientClient`. Keeping the two
apart is what makes the gradient genuinely external to the optimizer rather than something the
optimizer could recompute for itself.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from .config import TR, TRConfig


# =============================================================================== TR subproblem
def solve_tr_subproblem(
    g: np.ndarray, B: np.ndarray, delta: float, cfg: TRConfig = TR
) -> tuple[np.ndarray, float, str]:
    """Exact solution of   min_s  g^T s + 1/2 s^T B s   subject to  ||s|| <= delta.

    Nocedal & Wright Theorem 4.1 (More & Sorensen 1983): s* is a solution iff there exists
    lambda >= 0 with (B + lambda I) positive semidefinite, (B + lambda I) s* = -g and
    lambda (delta - ||s*||) = 0.

    d = 8 here, so a symmetric eigendecomposition costs microseconds against an 8 ms HTTP round
    trip. Solving the subproblem exactly is therefore *cheaper to justify* than a dogleg or
    Steihaug approximation, and removes an entire class of "was the step computation the
    confounder?" objections.

    Returns (s, lambda, kind) with kind in {interior, boundary, hard_case}.
    """
    g = np.asarray(g, dtype=np.float64)
    lam_e, Q = np.linalg.eigh(np.asarray(B, dtype=np.float64))   # ascending eigenvalues
    gh = Q.T @ g
    lam_min = float(lam_e[0])

    def norm_s(lmb: float) -> float:
        return float(np.linalg.norm(gh / (lam_e + lmb)))

    # 1. Interior (unconstrained) solution, admissible only when B is positive definite.
    if lam_min > 0.0:
        sh = -gh / lam_e
        if np.linalg.norm(sh) <= delta:
            return Q @ sh, 0.0, "interior"

    # 2. Hard case: B indefinite (or singular) *and* g has no component on the lowest eigenspace.
    #    Unreachable in this study -- B is I, or an L-BFGS matrix built from curvature pairs that
    #    passed a positive-curvature test -- but implemented and unit-tested so the solver is
    #    correct rather than merely sufficient.
    lo = max(0.0, -lam_min)
    deg = np.isclose(lam_e, lam_min, rtol=0.0, atol=1e-14)
    if lam_min <= 0.0 and np.linalg.norm(gh[deg]) <= 1e-14 * max(1.0, np.linalg.norm(gh)):
        sh = np.zeros_like(gh)
        far = ~deg
        sh[far] = -gh[far] / (lam_e[far] - lam_min)
        nrm = float(np.linalg.norm(sh))
        if nrm <= delta:
            sh[0] += np.sqrt(max(delta * delta - nrm * nrm, 0.0))
            return Q @ sh, lo, "hard_case"

    # 3. Boundary solution: ||s(lambda)|| is strictly decreasing in lambda, so bisect.
    #    Bisection rather than safeguarded Newton: at d = 8 the cost is irrelevant and bisection
    #    has no failure mode to reason about.
    hi = max(lo + 1.0, float(np.linalg.norm(g)) / max(delta, 1e-300) + abs(lam_min))
    guard = 0
    while norm_s(hi) > delta and guard < 200:
        hi *= 2.0
        guard += 1
    lo_b = lo + 1e-300
    for _ in range(cfg.subproblem_maxit):
        mid = 0.5 * (lo_b + hi)
        if norm_s(mid) > delta:
            lo_b = mid
        else:
            hi = mid
    lmb = 0.5 * (lo_b + hi)
    return Q @ (-gh / (lam_e + lmb)), lmb, "boundary"


# =============================================================================== curvature memory
class CurvatureMemory:
    """Epoch-tagged limited-memory BFGS curvature history.

    The epoch tag is what prevents the substitution defect described in the module docstring. A pair
    (s, y) is only meaningful as curvature information for the function whose gradient produced y.
    `flush` is called whenever the gradient source changes, so the pairs held at any moment all
    describe the same function.
    """

    def __init__(self, m_max: int, epoch: int = 0, curvature_eps: float = TR.curvature_eps):
        self.m_max = int(m_max)
        self.epoch = int(epoch)
        self.curvature_eps = float(curvature_eps)
        self.pairs: list[tuple[np.ndarray, np.ndarray]] = []
        self.n_skipped = 0
        self.n_flushes = 0

    def push(self, s: np.ndarray, y: np.ndarray, epoch: int) -> bool:
        if epoch != self.epoch:
            raise AssertionError(
                f"curvature pair from epoch {epoch} offered to memory at epoch {self.epoch}; "
                "curvature memory must never mix pairs across epochs"
            )
        sy = float(s @ y)
        if sy <= self.curvature_eps * float(np.linalg.norm(s)) * float(np.linalg.norm(y)):
            self.n_skipped += 1
            return False
        self.pairs.append((np.array(s, np.float64), np.array(y, np.float64)))
        if len(self.pairs) > self.m_max:
            self.pairs.pop(0)
        return True

    def flush(self, new_epoch: int) -> None:
        self.pairs.clear()
        self.epoch = int(new_epoch)
        self.n_flushes += 1

    def dense_B(self, d: int) -> np.ndarray:
        """B_k as a dense matrix, by applying the BFGS update to B_0 = gamma^-1 I.

        gamma = s.y / y.y from the most recent pair is the standard L-BFGS initial scaling
        (Nocedal & Wright eq. 7.20). Forming the d x d matrix explicitly is legitimate only because
        d = 8; it makes the exact subproblem solve above available and keeps the code inspectable.
        """
        if not self.pairs:
            return np.eye(d)
        s_last, y_last = self.pairs[-1]
        gamma = float(s_last @ y_last) / float(y_last @ y_last)
        B = np.eye(d) / gamma
        for s, y in self.pairs:
            Bs = B @ s
            sBs = float(s @ Bs)
            sy = float(s @ y)
            if sBs <= 0.0 or sy <= 0.0:          # cannot happen after the push filter; be safe
                continue
            B = B - np.outer(Bs, Bs) / sBs + np.outer(y, y) / sy
        return 0.5 * (B + B.T)                    # symmetrise against round-off


# =============================================================================== records
@dataclass
class IterationRecord:
    k: int
    J: float
    g_norm: float
    delta: float
    step_norm: float
    step_kind: str
    pred: float
    ared: Optional[float]
    rho: Optional[float]
    outcome: str                       # accept_very_successful | accept | reject_ratio | ...
    epoch: int
    source: str                        # supplied | refreshed
    probe_verdict: Optional[str] = None
    probe_dd_supplied: Optional[float] = None
    probe_dd_independent: Optional[float] = None
    probe_rel_discrepancy: Optional[float] = None
    probe_acted_on: bool = False
    event: Optional[str] = None


@dataclass
class TRResult:
    m: list
    J: float
    status: str
    n_iter: int
    n_accept: int
    n_reject_ratio: int
    n_probe_reject: int
    n_refresh: int
    n_memory_flush: int
    n_curvature_skip: int
    delta_final: float
    delta_history: list
    g_norm_final: float
    gtol: float
    verdicts: dict
    events: list
    history: list = field(default_factory=list)


# =============================================================================== the method
def trust_region_minimize(
    objective,                       # ObjectiveClient: .J(m) -> float   (apply only)
    gradient,                        # GradientClient:  .grad(m) -> ndarray
    verifier,                        # VerifierClient:  .check(m, p, dd_supplied, J) -> dict | None
    m0: np.ndarray,
    *,
    quasi_newton: bool,
    gate_mode: str = "off",
    cfg: TRConfig = TR,
    fd_gradient: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    keep_history: bool = True,
) -> TRResult:
    """Trust-region minimisation of `objective` using a gradient supplied by `gradient`.

    gate_mode:
      off      -- no probe. The ratio test is still active; this is the honest baseline.
      observe  -- probe every iteration, record, act on nothing. Trajectory is bitwise identical
                  to `off`; the record pairs each probe verdict with the rho for the same step.
      m1       -- act on the per-iteration directional-consistency probe.
      m2       -- act only on the stationarity certificate at the proposed stopping point.
      m1m2     -- both.

    Escalation policy on a probe rejection is *latching*: the supplied source has failed its
    accuracy requirement, so we escalate to a finite-difference gradient of the objective, flush the
    curvature memory, open a new epoch and do not return to the source that failed. Latching makes
    perpetual rejection impossible by construction -- there is at most one M1 escalation per run --
    at the price of paying 2d applies per iteration thereafter. That cost is measured, not assumed.
    """
    if gate_mode not in ("off", "observe", "m1", "m2", "m1m2"):
        raise ValueError(f"unknown gate_mode {gate_mode!r}")
    use_m1 = gate_mode in ("m1", "m1m2")
    use_m2 = gate_mode in ("m2", "m1m2")
    probe_every_iter = use_m1 or gate_mode == "observe"
    if (use_m1 or use_m2) and fd_gradient is None:
        raise ValueError("a gated run needs an fd_gradient escalation path")

    m = np.array(m0, dtype=np.float64)
    d = m.size
    delta = float(cfg.delta_0)
    epoch = 0
    source = "supplied"
    mem = CurvatureMemory(cfg.memory, epoch=epoch)

    J = objective.J(m)
    g = np.asarray(gradient.grad(m), dtype=np.float64)
    gtol = cfg.gtol_rel * max(1.0, float(np.linalg.norm(g)))

    n_accept = n_reject = n_probe_reject = n_refresh = 0
    verdicts = {"pass": 0, "reject": 0, "indeterminate": 0}
    events: list[str] = []
    history: list[dict] = []
    delta_history: list[float] = []
    status = "maxiter"
    k = 0

    def grad_at(x: np.ndarray) -> np.ndarray:
        return (np.asarray(gradient.grad(x), np.float64) if source == "supplied"
                else np.asarray(fd_gradient(x), np.float64))

    def escalate(reason: str) -> None:
        """Switch to the finite-difference gradient of the objective and open a new epoch."""
        nonlocal source, epoch, g, n_refresh
        source = "refreshed"
        epoch += 1
        mem.flush(epoch)
        g = np.asarray(fd_gradient(m), np.float64)
        n_refresh += 1
        events.append(f"{reason}@k={k}")

    while k < cfg.maxiter:
        gn = float(np.linalg.norm(g))
        delta_history.append(delta)

        # ---------------------------------------------------------- proposed stopping point (M2)
        if gn <= gtol:
            if use_m2 and source == "supplied" and gn > 0.0:
                p = -g / gn
                rec = verifier.check(m, p, float(g @ p), J)
                verdicts[rec["verdict"]] = verdicts.get(rec["verdict"], 0) + 1
                dd = float(rec["dd_independent"])
                if keep_history:
                    history.append(IterationRecord(
                        k=k, J=J, g_norm=gn, delta=delta, step_norm=0.0, step_kind="none",
                        pred=0.0, ared=None, rho=None, outcome="stationarity_check", epoch=epoch,
                        source=source, probe_verdict=rec["verdict"],
                        probe_dd_supplied=float(rec["dd_supplied"]), probe_dd_independent=dd,
                        probe_rel_discrepancy=float(rec["rel_discrepancy"]), probe_acted_on=True,
                    ).__dict__)
                # The certificate reuses the optimizer's OWN gradient tolerance. It introduces no
                # new constant: the optimizer claims ||grad J|| <= gtol; the probe measures the true
                # directional derivative along the same direction and either corroborates that
                # claim or refutes it.
                if abs(dd) <= gtol:
                    status = "converged_certified"
                    break
                escalate("m2_false_stationarity")
                n_probe_reject += 1
                k += 1
                continue
            status = "converged" if source == "supplied" else "converged_after_refresh"
            break

        if gn == 0.0:
            status = "gradient_zero"
            break

        # ---------------------------------------------------------- candidate step
        B = mem.dense_B(d) if quasi_newton else np.eye(d)
        s, lam, kind = solve_tr_subproblem(g, B, delta, cfg)
        sn = float(np.linalg.norm(s))
        pred = -(float(g @ s) + 0.5 * float(s @ B @ s))
        if not np.isfinite(pred) or pred <= 0.0:
            status = "nonpositive_predicted_reduction"
            break

        rec_fields: dict = {}
        acted = False

        # ---------------------------------------------------------- M1 / observe probe
        if probe_every_iter and sn > 0.0:
            p = s / sn
            rec = verifier.check(m, p, float(g @ p), J)
            verdicts[rec["verdict"]] = verdicts.get(rec["verdict"], 0) + 1
            rec_fields = dict(
                probe_verdict=rec["verdict"],
                probe_dd_supplied=float(rec["dd_supplied"]),
                probe_dd_independent=float(rec["dd_independent"]),
                probe_rel_discrepancy=float(rec["rel_discrepancy"]),
            )
            if use_m1 and rec["verdict"] == "reject":
                acted = True
                n_probe_reject += 1
                if source == "supplied":
                    if keep_history:
                        history.append(IterationRecord(
                            k=k, J=J, g_norm=gn, delta=delta, step_norm=sn, step_kind=kind,
                            pred=pred, ared=None, rho=None, outcome="probe_reject_escalate",
                            epoch=epoch, source=source, probe_acted_on=True, **rec_fields).__dict__)
                    escalate("m1_probe_reject")
                    k += 1
                    continue
                # The escalated gradient itself proposes an ascent direction: either we are at a
                # point where the finite-difference probe is noise-dominated, or J is not smooth
                # here. Reporting a loud failure is the honest response; silently continuing is not.
                status = "probe_reject_after_refresh"
                if keep_history:
                    history.append(IterationRecord(
                        k=k, J=J, g_norm=gn, delta=delta, step_norm=sn, step_kind=kind, pred=pred,
                        ared=None, rho=None, outcome=status, epoch=epoch, source=source,
                        probe_acted_on=True, **rec_fields).__dict__)
                break

        # ---------------------------------------------------------- trial point and ratio test
        J_trial = objective.J(m + s)
        ared = J - J_trial
        rho = ared / pred

        if rho >= cfg.eta_1:
            g_new = grad_at(m + s)
            mem.push(s, g_new - g, epoch)
            m = m + s
            J = J_trial
            g = g_new
            n_accept += 1
            outcome = "accept_very_successful" if rho >= cfg.eta_2 else "accept"
        else:
            n_reject += 1
            outcome = "reject_ratio"

        if keep_history:
            history.append(IterationRecord(
                k=k, J=J, g_norm=gn, delta=delta, step_norm=sn, step_kind=kind, pred=pred,
                ared=ared, rho=rho, outcome=outcome, epoch=epoch, source=source,
                probe_acted_on=acted, **rec_fields).__dict__)

        # ---------------------------------------------------------- radius update (CGT BTR)
        if rho >= cfg.eta_2:
            delta = min(cfg.gamma_2 * delta, cfg.delta_max)
        elif rho < cfg.eta_1:
            delta = cfg.gamma_1 * delta
        if delta < cfg.delta_min:
            status = "radius_collapse"
            break

        k += 1

    return TRResult(
        m=m.tolist(), J=float(objective.J(m)), status=status, n_iter=k, n_accept=n_accept,
        n_reject_ratio=n_reject, n_probe_reject=n_probe_reject, n_refresh=n_refresh,
        n_memory_flush=mem.n_flushes, n_curvature_skip=mem.n_skipped, delta_final=delta,
        delta_history=[round(x, 15) for x in delta_history],
        g_norm_final=float(np.linalg.norm(g)), gtol=gtol, verdicts=verdicts, events=events,
        history=history,
    )
