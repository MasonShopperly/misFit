#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
"""Local operational pilot: the misFit loop on the coupled aeroelastic objective.

Weights and bounds here are CHOSEN rather than measured -- that is what a pilot is for. The
They are fixed before the comparison runs.

The optimizer is this project's own `phase3b.trust_region`, unmodified, because it is the right
instrument and not merely a convenient one. A trust region answers a bad gradient by contracting
the radius; the futility certificate is precisely the statement that no radius will do, so the
gradient must change instead. L-BFGS-B, used in the first operational probe, simply quit on the
ascent direction and discarded the signal.

ARMS, all scored on the same trimmed coupled objective:
    control  coupled gradient throughout                     the right answer
    off      rigid gradient, no assessment                   what goes wrong
    p3b      rigid gradient + misFit probe and arbitration   what the diagnostic buys

    .venv/bin/python experiments/aeroelastic_spike/pilot.py
"""
from __future__ import annotations

import dataclasses
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(EXPERIMENTS))

import jax                                                                # noqa: E402
import jax.numpy as jnp                                                   # noqa: E402
import numpy as np                                                        # noqa: E402

import aero_struct as A                                                   # noqa: E402
from aero_struct import RHO, Wing                                         # noqa: E402
from phase3b.config import TR, RecoveryConfig                             # noqa: E402
from phase3b.ledger import CostLedger                                     # noqa: E402
from phase3b.recovery import RecoveryState                                # noqa: E402
from phase3b.trust_region import trust_region_minimize                    # noqa: E402

W = Wing()
V = 80.0                    # q/q_D = 0.371 at the reference stiffness
CL_TARGET = 0.5             # the aircraft is flown at its weight; the wing is trimmed to it
H_FD = 1e-6
W_MASS = 0.35               # provisional -- the drag/mass exchange rate
W_DIV = 20.0                # divergence-margin penalty, active above q/q_D = 0.7
DIV_MARGIN = 0.70
W_STALL = 20.0              # stall-margin penalty, active above section cl = 1.1
CL_MAX = 1.1
N_STARTS = 6
SEED = 20260806
C_PURCHASE_FD = 12          # 2d applies, if the accurate gradient had to be rebuilt by differences


def _terms(x, mode):
    t_ctrl, s_ctrl = x[:3], x[3:]
    solver = A.solve_coupled if mode == "coupled" else A.solve_rigid
    _, a_n, cl, cdi, alpha = A.solve_trimmed(W, t_ctrl, s_ctrl, V, CL_TARGET, solver)
    # The constraints are evaluated on the coupled aircraft in both cases. A rigid model that
    # cannot see its own divergence margin is a modelling limitation, not a licence to ignore it.
    theta_c, a_c, _, _ = A.solve_coupled(W, t_ctrl, s_ctrl, alpha, V)
    q_ratio = (0.5 * RHO * V ** 2) / A.divergence_q(W, s_ctrl)
    cl_sec = jnp.max(A.sectional_cl(W, a_c, V))
    pen = (W_DIV * jnp.maximum(0.0, q_ratio - DIV_MARGIN) ** 2
           + W_STALL * jnp.maximum(0.0, cl_sec - CL_MAX) ** 2)
    return cdi, A.mass_proxy(W, s_ctrl), pen, q_ratio, cl_sec, alpha, theta_c


def make_objective(mode, cdi_ref, mass_ref):
    def j(x):
        cdi, mass, pen, *_ = _terms(x, mode)
        return cdi / cdi_ref + W_MASS * mass / mass_ref + pen
    return j


REFS = None


def refs():
    global REFS
    if REFS is None:
        cdi, mass, *_ = _terms(jnp.zeros(6), "coupled")
        REFS = (float(cdi), float(mass))
    return REFS


class Obj:
    """apply-only, exactly as the served objective would be."""

    def __init__(self, led):
        self.led = led
        self.f = jax.jit(make_objective("coupled", *refs()))

    def J(self, m, tag="other"):
        self.led.objective_apply(1, tag=tag)
        return float(self.f(jnp.asarray(m, dtype=jnp.float64)))


class Grad:
    def __init__(self, led, mode):
        self.led = led
        self.g = jax.jit(jax.grad(make_objective(mode, *refs())))

    def grad(self, m):
        self.led.supplied_gradient()
        return np.asarray(self.g(jnp.asarray(m, dtype=jnp.float64)), dtype=np.float64)


class Probe:
    """What tesseract.T3 computes: a central difference of the coupled objective along p.

    Two applies.
    """

    def __init__(self, led, obj):
        self.led, self.obj = led, obj

    def check(self, m, p, dd_supplied, J_at_m):
        m = np.asarray(m, np.float64)
        p = np.asarray(p, np.float64)
        jp = float(self.obj.f(jnp.asarray(m + H_FD * p)))
        jm = float(self.obj.f(jnp.asarray(m - H_FD * p)))
        self.led.verifier_probe(2)
        dd = (jp - jm) / (2.0 * H_FD)
        scale = max(abs(float(J_at_m)), 1e-30)
        verdict = ("indeterminate" if abs(dd) <= 1e-9 * scale
                   else "reject" if dd >= 0.0 else "pass")
        return {"dd_supplied": float(dd_supplied), "dd_independent": dd, "verdict": verdict,
                "rel_discrepancy": 0.0, "n_apply_calls": 2}


class CoupledAdjointProvider:
    """The accurate provider: implicit differentiation of the coupled system.

    Cost is one linear solve of the size already being solved, INDEPENDENT of the number of design
    variables -- which is the whole argument for an adjoint. A supplier with no derivative endpoint
    forces the alternative: rebuild the gradient from 2d objective applies, which is 12 here. This
    provider costs a small multiple of one apply instead, and `c_purchase` is set from a measurement
    rather than assumed.
    """

    def __init__(self, led, c_purchase):
        self.led = led
        self.g = jax.jit(jax.grad(make_objective("coupled", *refs())))
        self.c = c_purchase

    def compute(self, m, purchase_index):
        assert purchase_index and purchase_index > 0, "authorisation required"
        self.led.n_purchases += 1
        return np.asarray(self.g(jnp.asarray(m, dtype=jnp.float64)), dtype=np.float64)


def starts(n):
    rng = np.random.default_rng(SEED)
    tw = rng.normal(0.0, 0.02, (n, 3))            # rad, about +-1.2 deg
    st = rng.normal(0.0, 0.25, (n, 3))            # log GJ ratio
    return [np.concatenate([tw[i], st[i]]) for i in range(n)]


def measure_purchase_cost():
    """How many objective applies is one coupled-adjoint call worth? Measured, not asserted."""
    import time
    x = jnp.zeros(6)
    f = jax.jit(make_objective("coupled", *refs()))
    g = jax.jit(jax.grad(make_objective("coupled", *refs())))
    f(x).block_until_ready(); g(x).block_until_ready()
    t0 = time.perf_counter()
    for _ in range(50):
        f(x).block_until_ready()
    t_f = (time.perf_counter() - t0) / 50
    t0 = time.perf_counter()
    for _ in range(50):
        g(x).block_until_ready()
    t_g = (time.perf_counter() - t0) / 50
    return t_g / t_f, t_f, t_g


def run(arm, start, c_purchase):
    led = CostLedger(c_purchase=c_purchase)
    obj = Obj(led)
    mode = "coupled" if arm == "control" else "rigid"
    gsrc = Grad(led, mode)
    state = RecoveryState(cfg=RecoveryConfig(k_cap=math.inf, c_purchase=c_purchase), tr=TR)
    tr_arm = "off" if arm in ("off", "control") else "p3b"
    r = trust_region_minimize(obj, gsrc, Probe(led, obj), CoupledAdjointProvider(led, c_purchase),
                              state, led, np.asarray(start), quasi_newton=True, arm=tr_arm, cfg=TR)
    out = dataclasses.asdict(r)
    out.pop("history", None)
    out["ledger"] = led.as_dict()
    x = jnp.asarray(r.m)
    cdi, mass, pen, q_ratio, cl_sec, alpha, theta = _terms(x, "coupled")
    out.update({"arm": arm, "CDi": float(cdi), "mass": float(mass), "penalty": float(pen),
                "q_over_qd": float(q_ratio), "cl_sec_max": float(cl_sec),
                "alpha_deg": float(alpha) * 180.0 / math.pi,
                "tip_twist_deg": float(theta[-1]) * 180.0 / math.pi, "x": [float(v) for v in x]})
    return out


def main() -> int:
    ratio, t_f, t_g = measure_purchase_cost()
    c_purchase = max(1, int(round(ratio)))
    print(f"reference wing: q/q_D = {0.5 * RHO * V ** 2 / float(A.divergence_q(W, jnp.zeros(3))):.3f} "
          f"at V = {V:.0f} m/s, trimmed to CL = {CL_TARGET}")
    print(f"coupled adjoint costs {ratio:.2f} objective applies "
          f"({t_g * 1e3:.2f} ms vs {t_f * 1e3:.2f} ms) -> c_purchase = {c_purchase} "
          f"(a 2d finite-difference provider would cost {C_PURCHASE_FD})\n")

    rows = []
    print(f"{'start':>5} {'arm':>8} {'J':>10} {'vs ctl':>8} {'CDi':>9} {'mass':>7} "
          f"{'q/q_D':>6} {'cl_max':>7} {'fired':>6} {'buys':>5} {'cost':>6} {'status':>18}")
    for i, s in enumerate(starts(N_STARTS)):
        by_arm = {}
        for arm in ("control", "off", "p3b"):
            r = run(arm, s, c_purchase)
            by_arm[arm] = r
            rows.append({"start": i, **r})
            print(f"{i:>5} {arm:>8} {r['J']:>10.5f} "
                  f"{r['J'] / by_arm['control']['J']:>7.3f}x {r['CDi']:>9.6f} {r['mass']:>7.4f} "
                  f"{r['q_over_qd']:>6.3f} {r['cl_sec_max']:>7.4f} "
                  f"{r['n_futility_fired']:>6d} {r['ledger']['n_purchases']:>5d} "
                  f"{r['ledger']['cost_objective_equivalent']:>6d} {r['status']:>18}")
        print()

    ctl = {r["start"]: r["J"] for r in rows if r["arm"] == "control"}
    off = [r["J"] / ctl[r["start"]] for r in rows if r["arm"] == "off"]
    gat = [r["J"] / ctl[r["start"]] for r in rows if r["arm"] == "p3b"]
    fired = sum(1 for r in rows if r["arm"] == "p3b" and r["n_futility_fired"] > 0)
    false_pos = sum(r["n_futility_fired"] for r in rows if r["arm"] == "control")
    cost_ctl = [r["ledger"]["cost_objective_equivalent"] for r in rows if r["arm"] == "control"]
    cost_gat = [r["ledger"]["cost_objective_equivalent"] for r in rows if r["arm"] == "p3b"]
    print(f"ungated harmful / control : median {float(np.median(off)):.3f}x  "
          f"worst {max(off):.3f}x")
    print(f"gated   harmful / control : median {float(np.median(gat)):.3f}x  "
          f"worst {max(gat):.3f}x")
    print(f"diagnostic fired on       : {fired}/{N_STARTS} starts")
    print(f"false positives (control) : {false_pos}")
    print(f"recovery cost vs control  : median "
          f"{float(np.median([a / b for a, b in zip(cost_gat, cost_ctl)])):.3f}x")
    (HERE / "pilot.json").write_text(json.dumps(
        {"v": V, "cl_target": CL_TARGET, "w_mass": W_MASS, "c_purchase": c_purchase,
         "adjoint_cost_ratio": ratio, "rows": rows}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
