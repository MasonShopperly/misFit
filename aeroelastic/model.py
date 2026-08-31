#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
"""The reference wing, the flight condition and the trimmed coupled objective.

Every experiment in this repository is scored on the same objective at the same condition, so the
constants and the objective live here and are imported rather than restated. Changing a value here
changes every result that follows, which is why nothing else defines them locally.

    W_MASS      the drag/mass exchange rate in the objective
    W_DIV       divergence-margin penalty, active above q/q_D = 0.70
    W_STALL     stall-margin penalty, active above section c_l = 1.1
    H_FD        the finite-difference step the directional derivatives use

Both penalties are evaluated on the coupled aircraft in both modes. A rigid model that cannot see
its own divergence margin is a modelling limitation, not a licence to ignore it.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(EXPERIMENTS))

import jax.numpy as jnp                                                   # noqa: E402

import aero_struct as A                                                   # noqa: E402
from aero_struct import RHO, Wing                                         # noqa: E402

W = Wing()
V = 80.0                    # q/q_D = 0.371 at the reference stiffness
CL_TARGET = 0.5             # the aircraft is flown at its weight; the wing is trimmed to it
H_FD = 1e-6
W_MASS = 0.35               # the drag/mass exchange rate
W_DIV = 20.0                # divergence-margin penalty, active above q/q_D = 0.7
DIV_MARGIN = 0.70
W_STALL = 20.0              # stall-margin penalty, active above section cl = 1.1
CL_MAX = 1.1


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
