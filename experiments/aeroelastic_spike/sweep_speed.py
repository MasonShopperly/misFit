#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
"""Both committed designs, re-scored across flight speed. The headline gap is a one-point number.

WHY THIS EXISTS. The submission's headline is that the aerodynamic-only design carries 19.9 % more
induced drag than the coupled one at equal lift and equal structure. That is measured at ONE
operating point -- 80 m/s, C_L = 0.50, q/q_D = 0.747 -- and the obvious question is:
does the advantage survive off design?

It does not. Below about 57 m/s the ranking REVERSES and the aerodynamic-only design is the better
of the two. That is not a defect in the result; it is the result being honest about itself. At low
dynamic pressure the wing barely deforms, the rigid model is nearly right, and a design tailored
for a wing that bends is carrying tailoring it does not need. The coupled design wins where the
coupling matters and loses where it does not, which is exactly what a coupled design should do.

Nothing here is re-optimized. Both design vectors are read from the committed record and re-trimmed
to the same C_L at each speed, so the only thing that varies is the operating point.

    .venv/bin/python experiments/aeroelastic_spike/sweep_speed.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import jax.numpy as jnp                                                   # noqa: E402
import numpy as np                                                        # noqa: E402

import aero_struct as A                                                   # noqa: E402
from aero_struct import RHO, Wing                                         # noqa: E402
from pilot import CL_TARGET                                               # noqa: E402

W = Wing()
SPEEDS = [30.0, 40.0, 50.0, 55.0, 56.0, 57.0, 58.0, 60.0, 70.0, 80.0, 90.0]


def score(x, v):
    t, s = jnp.asarray(x[:3]), jnp.asarray(x[3:])
    _, _, cl, cdi, _ = A.solve_trimmed(W, t, s, v, CL_TARGET, A.solve_coupled)
    return float(cdi), float(cl), 0.5 * RHO * v ** 2 / float(A.divergence_q(W, s))


def main() -> int:
    sv = json.loads((HERE / "served_optimize.json").read_text())
    xc = np.asarray(sv["optimize"]["x"])
    xa = np.asarray(sv["aero_only"]["x"])

    rows = []
    for v in SPEEDS:
        cdi_c, cl_c, r = score(xc, v)
        cdi_a, cl_a, _ = score(xa, v)
        rows.append({"v": v, "q_over_qd": r, "cdi_coupled": cdi_c, "cdi_aero_only": cdi_a,
                     "excess_pct": 100.0 * (cdi_a / cdi_c - 1.0),
                     "cl_coupled": cl_c, "cl_aero_only": cl_a})

    print(f"{'V m/s':>7} {'q/q_D':>7} {'CDi coupled':>13} {'CDi aero-only':>14} {'excess %':>9}")
    for r in rows:
        print(f"{r['v']:7.0f} {r['q_over_qd']:7.3f} {r['cdi_coupled']:13.6f} "
              f"{r['cdi_aero_only']:14.6f} {r['excess_pct']:9.2f}")

    # the crossover: the lowest tabulated speed at which the coupled design is already ahead
    ahead = [r for r in rows if r["excess_pct"] > 0]
    cross = min(r["v"] for r in ahead) if ahead else None
    below = [r for r in rows if r["excess_pct"] < 0]
    worst = min(below, key=lambda r: r["excess_pct"]) if below else None

    print(f"\n  crossover between {max(r['v'] for r in rows if r['excess_pct'] < 0):.0f} and "
          f"{cross:.0f} m/s -- below it the aerodynamic-only design is the better one")
    if worst:
        print(f"  worst case for the coupled design: {worst['excess_pct']:+.1f} % at "
              f"{worst['v']:.0f} m/s (q/q_D = {worst['q_over_qd']:.3f})")
    print(f"  every row trimmed to C_L = {CL_TARGET}; no design was re-optimized")

    out = {"speeds": rows, "crossover_v": cross,
           "design_point_v": 80.0,
           "note": "both committed designs re-trimmed at each speed; nothing re-optimized"}
    (HERE / "speed_sweep.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"\nwrote {HERE / 'speed_sweep.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
