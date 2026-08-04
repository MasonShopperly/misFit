# SPDX-License-Identifier: Apache-2.0
"""tesseract.T2 — the supplied-gradient provider under test.

A genuinely separate component, not a mode flag inside T1: its own directory, its own process, its
own pinned grid. A consumer of the HTTP interface cannot tell how finely it discretizes, and that
opacity is the premise of the whole project.

Instantiated three ways by the experiment, exactly as the reference run does:
    harmful   SPIKE_N=19                          coarse sensitivities against fine-grid data
    harmless  SPIKE_N=399 SPIKE_DROP_CHAIN_RULE=1 fine grid, exp' factor dropped in the AD path
    correct   -- not this component at all; the control takes T1's own VJP

T2 cannot reach T1: it holds no URL and imports no T1 module. It computes its OWN objective on its
OWN grid and differentiates that.
"""
import os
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
from kernel.pde import D_DIM, DATA, LAM, _observe   # noqa: E402

from tesseract_core.runtime import Array, Differentiable, Float64   # noqa: E402
from tesseract_core.runtime.jax_recipes import (                    # noqa: E402
    jax_abstract_eval, jax_apply, jax_jacobian, jax_jvp, jax_vjp,
)

# Pinned per instance at serve time, exactly as the reference run pinned it.
N_GRID = int(os.environ.get("SPIKE_N", "19"))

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

