# SPDX-License-Identifier: Apache-2.0
"""Shared PDE kernel: 1-D steady variable-coefficient advection-diffusion.

Copied unchanged from the solver used for the earlier trust-region runs. The order of the
arithmetic matters: the objective feeds a trust region, and one ULP can flip an accepted step.

Load-bearing details, each of which has a way of being silently broken by a refactor:

  * `jax.config.update("jax_enable_x64", True)` MUST run before any jnp array is created -- before
    OBS, M_TRUE and DATA. JAX defaults to float32 on this install; a linter hoisting the imports
    above it would silently change every number with no error raised.
  * `N_DATA = 399` is decoupled from the caller's grid ON PURPOSE. DATA is fine-grid in BOTH T1 and
    T2 -- the coarse component compares a 19-point solve against 399-point observations, which is
    what makes its gradient wrong in the interesting way. Making T2 "self-consistent" would
    redefine the harmful regime entirely.
  * DATA is computed eagerly at import, OUTSIDE jit, and closed over as a concrete constant.
  * The dense assembly + `jnp.linalg.solve` must not become a tridiagonal or sparse solve.
  * DROP_CHAIN_RULE's `exp(sg(lin)) + (lin - sg(lin))` is bitwise `exp(lin)` in the forward
    direction; that identity is what makes the harmless provider indistinguishable through `apply`.
"""
import os

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

# ---------------------------------------------------------------- configuration
N_GRID = int(os.environ.get("SPIKE_N", "399"))     # interior nodes for THIS instance
N_DATA = 399                                        # grid used to synthesise observations
D_DIM = 8
A_ADV = 1.0
LAM = 1e-6
OBS = jnp.linspace(0.05, 0.95, 25)
M_TRUE = -3.0 + jnp.array([0.0, -0.4, -0.9, -1.2, -1.1, -0.7, -0.3, 0.0])
# Optional deliberate defect: omit the dnu/dlog(nu) chain-rule factor (secondary corruption).
DROP_CHAIN_RULE = os.environ.get("SPIKE_DROP_CHAIN_RULE", "0") == "1"


def _hat(x):
    c = jnp.linspace(0.0, 1.0, D_DIM)
    w = c[1] - c[0]
    return jnp.clip(1.0 - jnp.abs((x[:, None] - c[None, :]) / w), 0.0, 1.0)


def _nu_faces(m, xf):
    lin = _hat(xf) @ m
    if DROP_CHAIN_RULE:
        # exp'(z) replaced by 1 in the derivative path while keeping the forward value exact
        return jnp.exp(jax.lax.stop_gradient(lin)) + (lin - jax.lax.stop_gradient(lin))
    return jnp.exp(lin)


def _solve(m, n):
    h = 1.0 / (n + 1)
    x = jnp.linspace(0.0, 1.0, n + 2)
    xf = 0.5 * (x[:-1] + x[1:])
    nf = _nu_faces(m, xf)
    lo = -nf[:-1] / h**2 - A_ADV / (2 * h)
    up = -nf[1:] / h**2 + A_ADV / (2 * h)
    di = (nf[:-1] + nf[1:]) / h**2
    mat = jnp.diag(di) + jnp.diag(up[:-1], 1) + jnp.diag(lo[1:], -1)
    rhs = jnp.zeros(n).at[-1].add(-up[-1] * 1.0)
    ui = jnp.linalg.solve(mat, rhs)
    return x, jnp.concatenate([jnp.zeros(1), ui, jnp.ones(1)])


def _observe(m, n):
    x, u = _solve(m, n)
    return jnp.interp(OBS, x, u)


DATA = _observe(M_TRUE, N_DATA)          # noise-free synthetic observations
