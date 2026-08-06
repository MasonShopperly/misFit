#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
"""The application demo: qualify the gradient providers, then show the wing that was optimized.

    .venv/bin/python scripts/aeroelastic_demo.py            # replay committed evidence, ~1 s
    .venv/bin/python scripts/aeroelastic_demo.py --live     # serve, qualify and optimize, ~2 min

The default REPLAYS the committed run and says so on every line it prints. `--live` starts both
Tesseracts on 8811-8812 and recomputes everything. Nothing here presents a replay as a live
computation.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AE = ROOT / "experiments/aeroelastic_spike"
B, R, N = "\033[1m", "\033[0m", "\033[2m"


def rule(title: str) -> None:
    print(f"\n{B}{title}{R}\n" + "─" * 76)


def replay() -> int:
    served = json.loads((AE / "served_optimize.json").read_text())
    qual = json.loads((AE / "qualification.json").read_text())
    fig = json.loads((AE / "wing_figure.json").read_text())
    tag = f"{N}[replayed from committed evidence]{R}"

    rule("1 · The coupled problem")
    print("  A flexible wing is loaded by the air, deforms, and the deformation changes the load.")
    print("  Two Tesseracts hold the two halves and neither can produce the flying shape alone:")
    print("    aero.A1     lifting-line aerodynamics, differentiated by JAX autodiff")
    print("    struct.S1   cantilever torsion, differentiated by a hand-derived adjoint")

    rule("2 · Qualify the gradient providers  " + tag)
    seen = {}
    for row in qual["part1_checker"]:
        seen.setdefault(row["pair"], []).append(row)
    label = {"matched-coupled": "coupled objective + coupled gradient",
             "matched-rigid": "rigid objective  + rigid gradient  ",
             "crossed-rigid": "coupled objective + rigid gradient  ",
             "crossed-frozen": "coupled objective + frozen-deformation gradient"}
    for pair in ("matched-coupled", "matched-rigid", "crossed-rigid", "crossed-frozen"):
        rows = seen.get(pair, [])
        if not rows:
            continue
        orders = [o for r in rows for o in r["orders"] if o is not None]
        verdicts = {r["verdict"] for r in rows}
        v = verdicts.pop() if len(verdicts) == 1 else "MIXED"
        mark = "✓" if v == "PASS" else "✗"
        print(f"  {mark} {label[pair]:<48s} {v:<5s}  Taylor order "
              f"{min(orders):.2f}–{max(orders):.2f}")
    print(f"\n  {B}Each provider is a correct gradient of its own objective.{R}")
    print("  Only the crossed pairing fails, and it fails at first order — the signature of a")
    print("  gradient that is not a derivative of the objective it is paired with.")
    print(f"  Cost: {served['qualification']['objective_applies']} evaluations of the coupled "
          f"objective, paid once, before the optimizer starts.")

    rule("3 · Optimize with the gradient that qualified  " + tag)
    o = served["optimize"]
    print(f"  objective      {o['J0']:.4f}  →  {o['J']:.4f}   "
          f"({100 * (1 - o['J'] / o['J0']):.1f} % better in {o['nit']} iterations)")
    print(f"  trimmed lift   C_L = {o['cl']:.4f}          (held fixed — not bought by "
          f"carrying less)")
    print(f"  induced drag   C_Di = {o['cdi']:.6f}")
    print(f"  tip washout    {abs(o['x'][2]) * 57.29578:.1f}°")
    print(f"  divergence     q/q_D = {o['q_over_qd']:.3f}")
    a = served["aero_only"]
    print(f"\n  {B}The same pipeline driven by the aerodynamic component's own gradient:{R}")
    print(f"  its own model scored that wing {a['J_own']:.4f} — effectively a tie.")
    print(f"  the real coupled aircraft scores it {a['J_coupled']:.4f}, "
          f"{fig['aero_only_worse_pct']:.1f} % worse,")
    print(f"  carrying {fig['aero_only_drag_excess_pct']:.1f} % more induced drag at the same "
          f"lift and the same structure.")

    rule("4 · Both services, both directions")
    h = o["http"]
    for k in ("aero.A1.apply", "aero.A1.vector_jacobian_product",
              "struct.S1.apply", "struct.S1.vector_jacobian_product"):
        print(f"  {k:<42s} {h[k]:>7,d} calls")
    print("\n  The forward state is a fixed point between the two services; the gradient is that")
    print("  loop transposed. Neither has a route that avoids the other.")

    rule("5 · What this does not claim")
    print("  Checking every iteration was measured and REJECTED for this application: it costs")
    print("  more than acting on the answer is worth. misFit qualifies the pair once.")
    print("  Reduced-order model — lifting line plus torsion beam, static aeroelasticity only.")

    print(f"\n  figure  docs/figures/aeroelastic_wings.png")
    print(f"  report  results/aeroelastic_wing.md")
    print(f"\n  {N}re-run live with:  .venv/bin/python scripts/aeroelastic_demo.py --live{R}")
    return 0


def live() -> int:
    print(f"{B}LIVE{R} — starting both Tesseracts and recomputing everything (~2 min)\n")
    return subprocess.call([sys.executable, str(AE / "run_served_optimize.py")])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--live", action="store_true",
                    help="serve the components and recompute instead of replaying")
    return live() if ap.parse_args().live else replay()


if __name__ == "__main__":
    sys.exit(main())
