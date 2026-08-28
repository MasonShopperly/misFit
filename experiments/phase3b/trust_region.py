# SPDX-License-Identifier: Apache-2.0
"""Trust-region optimizer: supplied gradient + futility certificate + bounded recovery.

The subproblem solver and the epoch-tagged curvature memory are IMPORTED UNCHANGED from the gated
optimizer in `phase3a`, so the optimizer core is provably identical and the arms are comparable.

Responsibilities are kept apart, so that neither the classifier nor the state machine is folded
into an optimizer conditional where it could not be read or tested on its own:

    futility.classify      pure classifier: probe record -> verdict.        No state, no I/O.
    recovery.RecoveryState mode, purchase budget, dwell, hysteresis, cap.   No numerics.
    clients.RecoveryGradientProvider  the only place a replacement gradient is computed.
    ledger.CostLedger      every cost category counted at its call site.    No inference.
    this module            numerics and sequencing only.

THE RADIUS. There is no radius bound here and none is claimed. Delta is updated by the standard
CGT BTR rule, byte-identical to the gated optimizer. The single deviation is F1, the FUTILITY
FLOOR: on an iteration where the certificate fires, Delta is left UNCHANGED, because contracting it
would be provably futile and is how the gated design drove Delta to 1e-12. The trust signal never
touches Delta in any other way, and never touches rho, eta_1, eta_2, gamma_1 or gamma_2 at all.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from phase3a.trust_region import CurvatureMemory, solve_tr_subproblem   # noqa: E402

from .config import (                                                    # noqa: E402
    MODE_REPLACEMENT, MODE_SUPPLIED, RC_CAP, RC_DD_NONNEG, RC_FUTILE, TR, TRConfig,
)
from .futility import classify                                           # noqa: E402
from .recovery import PurchaseCapExhausted, RecoveryState                # noqa: E402


@dataclass
class IterationRecord:
    """Recorded for EVERY run and EVERY start, never for start 0 alone.

    An earlier version recorded only start 0.
    """

    k: int
    J: float
    g_norm: float
    delta: float
    step_norm: float
    step_kind: str
    pred: float
    ared: Optional[float]
    rho: Optional[float]
    outcome: str
    mode: str
    epoch: int
    purchases_used: int
    r_hat: Optional[float] = None
    dd_supplied: Optional[float] = None
    dd_independent: Optional[float] = None
    probe_usable: Optional[bool] = None
    reason_code: Optional[str] = None
    r_hat_gdir: Optional[float] = None       # `diag` arm only: the raw-gradient-direction probe


@dataclass
class TRResult:
    m: list
    J: float
    status: str
    n_iter: int
    n_futility_fired: int
    n_readmissions: int
    n_transitions: int
    latched: bool
    purchases_used: int
    cap_hit: bool
    delta_final: float
    delta_min_seen: float
    g_norm_final: float
    gtol: float
    events: list
    transitions: list
    ledger: dict
    history: list = field(default_factory=list)


def _default_assess(rec: dict, cfg: TRConfig):
    """Classify a probe locally. The default, and bitwise unchanged.

    `assess` is an injected dependency so that a caller can substitute an assessment read straight
    off a served component's response, making the component rather than a duplicate local test the
    thing that causes an arbitration. Injecting it rather than rewriting this function is what
    leaves the default path untouched and therefore comparable.
    """
    return classify(float(rec["dd_supplied"]), float(rec["dd_independent"]), cfg,
                    probe_verdict=rec.get("verdict"))


def trust_region_minimize(
    objective,                 # ObjectiveClient  (apply only)
    gradient,                  # GradientClient   (the component under test)
    verifier,                  # VerifierClient   (interface-only probe)
    provider,                  # RecoveryGradientProvider
    state: RecoveryState,      # recovery / unlatching state machine
    ledger,                    # CostLedger
    m0: np.ndarray,
    *,
    quasi_newton: bool,
    arm: str,                  # off | p3b | diag
    cfg: TRConfig = TR,
    assess=None,               # (record, cfg) -> FutilityVerdict; None = classify locally
) -> TRResult:
    if arm not in ("off", "p3b", "diag"):
        raise ValueError(f"arm {arm!r} is not handled by this solver; it accepts off, p3b or diag")
    probes = arm in ("p3b", "diag")

    m = np.array(m0, dtype=np.float64)
    d = m.size
    delta = float(cfg.delta_0)
    delta_min_seen = delta
    mem = CurvatureMemory(cfg.memory, epoch=state.epoch)

    J = objective.J(m, tag="initial")
    g = np.asarray(gradient.grad(m), dtype=np.float64)
    gtol = cfg.gtol_rel * max(1.0, float(np.linalg.norm(g)))

    history: list[dict] = []
    n_futility = 0
    n_readmit = 0
    cap_hit = False
    status = "maxiter"
    k = 0

    def record(**kw) -> None:
        history.append(IterationRecord(
            k=k, J=J, g_norm=float(np.linalg.norm(g)), delta=delta, mode=state.mode,
            epoch=state.epoch, purchases_used=state.purchases_used, **kw).__dict__)

    while k < cfg.maxiter:
        state.tick()
        gn = float(np.linalg.norm(g))
        delta_min_seen = min(delta_min_seen, delta)

        if gn <= gtol:
            status = ("converged" if state.mode == MODE_SUPPLIED else "converged_in_recovery")
            break
        if gn == 0.0:
            status = "gradient_zero"
            break

        # ------------------------------------------------------------------ candidate step
        B = mem.dense_B(d) if quasi_newton else np.eye(d)
        s, lam, kind = solve_tr_subproblem(g, B, delta, cfg)
        sn = float(np.linalg.norm(s))
        pred = -(float(g @ s) + 0.5 * float(s @ B @ s))
        if not np.isfinite(pred) or pred <= 0.0:
            status = "nonpositive_predicted_reduction"
            record(step_norm=sn, step_kind=kind, pred=pred, ared=None, rho=None, outcome=status)
            break

        probe_fields: dict = {}
        verdict = None

        # ------------------------------------------------------------------ probe (zero extra cost)
        if probes and sn > 0.0:
            p = s / sn
            rec = verifier.check(m, p, float(g @ p), J)
            verdict = (assess or _default_assess)(rec, cfg)
            state.observe_probe(verdict.readmissible)
            probe_fields = dict(
                r_hat=verdict.r_hat, dd_supplied=verdict.dd_supplied,
                dd_independent=verdict.dd_independent, probe_usable=verdict.usable,
            )
            if arm == "diag" and gn > 0.0:
                pg = -g / gn
                rg = verifier.check(m, pg, float(g @ pg), J)
                vg = (assess or _default_assess)(rg, cfg)
                probe_fields["r_hat_gdir"] = vg.r_hat

            if not verdict.usable and verdict.reason_code == RC_DD_NONNEG:
                status = RC_DD_NONNEG
                record(step_norm=sn, step_kind=kind, pred=pred, ared=None, rho=None,
                       outcome=status, reason_code=RC_DD_NONNEG, **probe_fields)
                break

        # ------------------------------------------------------------------ FUTILITY CERTIFICATE
        # The design puts the reason code and F1 ("do not contract Delta this iteration")
        # UNCONDITIONALLY under r_hat < eta_1; ONLY the purchase is conditional on the budget.
        # An earlier revision gated both behind the minimum-dwell check, so on 8 of 17 certificate
        # iterations in the smoke matrix Delta was contracted anyway -- reintroducing exactly the
        # contraction §0.1 identifies as the road to radius_collapse, inside the arm built to
        # prevent it. The flag below fixes that.
        futility_this_iter = bool(verdict is not None and verdict.usable and verdict.futile)
        if futility_this_iter:
            if state.mode == MODE_REPLACEMENT:
                # The replacement gradient itself proposes a futile direction: either the FD probe is
                # noise-dominated here or J is not smooth. A loud stop is the honest response.
                status = "futile_after_recovery"
                record(step_norm=sn, step_kind=kind, pred=pred, ared=None, rho=None,
                       outcome=status, reason_code=RC_FUTILE, **probe_fields)
                break
            if state.may_leave_supplied():
                n_futility += 1
                try:
                    idx = state.request_purchase(k)
                except PurchaseCapExhausted:
                    cap_hit = True
                    status = RC_CAP
                    record(step_norm=sn, step_kind=kind, pred=pred, ared=None, rho=None,
                           outcome=status, reason_code=RC_CAP, **probe_fields)
                    break
                g = np.asarray(provider.compute(m, idx), np.float64)
                state.enter_replacement(k)
                ledger.n_state_transitions = state.n_transitions
                mem.flush(state.epoch)
                record(step_norm=sn, step_kind=kind, pred=pred, ared=None, rho=None,
                       outcome="futility_enter_replacement", reason_code=RC_FUTILE, **probe_fields)
                k += 1
                continue          # F1: Delta deliberately UNCHANGED. Contraction would be futile.

        # ------------------------------------------------------------------ trial point + ratio test
        # Budget is checked BEFORE the trial evaluation is spent. In REPLACEMENT mode with no
        # purchases left, an accepted step could not be followed by a gradient, so the run is over
        # either way -- evaluating first would burn an objective call that can never be used and
        # would leave it unattributable in the frozen closure identity.
        if state.mode == MODE_REPLACEMENT and not state.can_purchase():
            cap_hit = True
            status = RC_CAP
            state.events.append(f"{RC_CAP}@k={k}")
            record(step_norm=sn, step_kind=kind, pred=pred, ared=None, rho=None,
                   outcome=status, reason_code=RC_CAP, **probe_fields)
            break

        J_trial = objective.J(m + s, tag="trial")
        ared = J - J_trial
        rho = ared / pred
        state.observe_rho(rho)

        readmitted_now = False
        if rho >= cfg.eta_1:
            # Readmission is evaluated HERE, at the accept boundary, so the supplied-gradient fetch
            # REPLACES the purchase we would otherwise have made rather than adding a call. That
            # keeps the frozen closure identity n_grad_supplied = 1 + n_accept_supplied exact
            # without changing it, and it saves a purchase. The frozen readmission
            # CONDITIONS are unchanged; only the point in the iteration at which they are
            # applied is an implementation choice.
            if state.mode == MODE_REPLACEMENT and state.readmission_due():
                state.readmit(k)
                ledger.n_state_transitions = state.n_transitions
                mem.flush(state.epoch)
                n_readmit += 1
                readmitted_now = True

            if state.mode == MODE_SUPPLIED:
                g_new = np.asarray(gradient.grad(m + s), np.float64)
                ledger.n_accept_supplied += 1
            else:
                try:
                    idx = state.request_purchase(k)
                except PurchaseCapExhausted:
                    cap_hit = True
                    status = RC_CAP
                    record(step_norm=sn, step_kind=kind, pred=pred, ared=ared, rho=rho,
                           outcome=status, reason_code=RC_CAP, **probe_fields)
                    break
                g_new = np.asarray(provider.compute(m + s, idx), np.float64)
                ledger.n_accept_replacement += 1
            mem.push(s, g_new - g, state.epoch)
            m = m + s
            J = J_trial
            g = g_new
            ledger.n_accept += 1
            outcome = "accept_very_successful" if rho >= cfg.eta_2 else "accept"
            if readmitted_now:
                outcome = "accept_readmit_supplied"
        else:
            ledger.n_reject_ratio += 1
            outcome = "reject_ratio"

        record(step_norm=sn, step_kind=kind, pred=pred, ared=ared, rho=rho, outcome=outcome,
               reason_code=(RC_FUTILE if futility_this_iter else
                            ("readmit_supplied" if readmitted_now else None)), **probe_fields)

        # ------------------------------------------------------------------ radius update (CGT BTR)
        if rho >= cfg.eta_2:
            delta = min(cfg.gamma_2 * delta, cfg.delta_max)
        elif rho < cfg.eta_1 and not futility_this_iter:
            delta = cfg.gamma_1 * delta          # F1: never contract on a certificate iteration
        if delta < cfg.delta_min:
            status = "radius_collapse"
            break

        k += 1

    J_final = objective.J(m, tag="final")
    return TRResult(
        m=m.tolist(), J=float(J_final), status=status, n_iter=k,
        n_futility_fired=n_futility, n_readmissions=n_readmit,
        n_transitions=state.n_transitions, latched=state.latched,
        purchases_used=state.purchases_used, cap_hit=cap_hit,
        delta_final=delta, delta_min_seen=delta_min_seen,
        g_norm_final=float(np.linalg.norm(g)), gtol=gtol,
        events=list(state.events), transitions=[t.__dict__ for t in state.transitions],
        ledger=ledger.as_dict(), history=history,
    )
