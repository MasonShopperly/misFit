# SPDX-License-Identifier: Apache-2.0
"""tesseract.T1 — the fine objective, N=399.

The component every other component is allowed to probe, and the objective the trust region accepts
against. It keeps its derivative endpoints deliberately: the correct-gradient CONTROL arm takes its
supplied gradient from T1's own VJP, so stripping them would silently delete the control. Opacity is
therefore enforced in the clients, which never call the endpoint they are not given, not by the absence of
an endpoint.

T1 holds no coarse-gradient logic. The grid is pinned here as a module constant; the shared kernel
is grid-PARAMETERIZED, which is a property of the PDE solver, not of the coarse gradient.
"""
import sys
from pathlib import Path
from typing import Any

import equinox as eqx
import jax.numpy as jnp
from pydantic import BaseModel

# The kernel lives one level up in the repository and at /app in the built image (staged there by
# build_config.package_data). Resolve whichever exists -- it is the same file either way, so this
# changes where the module is found and never what it computes.
for _root in (Path(__file__).resolve().parent.parent, Path("/app")):
    if (_root / "kernel" / "pde.py").is_file():
        sys.path.insert(0, str(_root))
        break
from kernel.pde import D_DIM, DATA, LAM, _observe   # noqa: E402  (kernel sets x64 before any array)

from tesseract_core.runtime import Array, Differentiable, Float64   # noqa: E402
from tesseract_core.runtime.jax_recipes import (                    # noqa: E402
    jax_abstract_eval, jax_apply, jax_jacobian, jax_jvp, jax_vjp,
)

N_GRID = 399

class InputSchema(BaseModel):
    m: Differentiable[Array[(D_DIM,), Float64]]


class OutputSchema(BaseModel):
    J: Differentiable[Array[(), Float64]]


@eqx.filter_jit
def apply_jit(inputs: dict) -> dict:
    m = inputs["m"]
    r = _observe(m, N_GRID) - DATA
    return {"J": 0.5 * jnp.sum(r**2) + 0.5 * LAM * jnp.sum(m**2)}


def apply(inputs: InputSchema) -> OutputSchema:
    return OutputSchema(**jax_apply(apply_jit, inputs))


def jacobian(inputs: InputSchema, jac_inputs: set[str], jac_outputs: set[str]):
    return jax_jacobian(apply_jit, inputs, jac_inputs, jac_outputs)


def jacobian_vector_product(inputs: InputSchema, jvp_inputs: set[str],
                            jvp_outputs: set[str], tangent_vector: dict[str, Any]):
    return jax_jvp(apply_jit, inputs, jvp_inputs, jvp_outputs, tangent_vector)


def vector_jacobian_product(inputs: InputSchema, vjp_inputs: set[str],
                            vjp_outputs: set[str], cotangent_vector: dict[str, Any]):
    return jax_vjp(apply_jit, inputs, vjp_inputs, vjp_outputs, cotangent_vector)


def abstract_eval(abstract_inputs):
    return jax_abstract_eval(apply_jit, abstract_inputs)

