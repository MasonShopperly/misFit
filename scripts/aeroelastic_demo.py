#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
"""The application demo: qualify the gradient providers, then show the wing that was optimized.

    .venv/bin/python scripts/aeroelastic_demo.py            # replay committed evidence, ~1 s
    .venv/bin/python scripts/aeroelastic_demo.py --live     # serve, qualify and optimize, ~2 min

The default REPLAYS the committed run and says so on every line it prints. `--live` starts both
Tesseracts on 8811-8812 and recomputes everything. Nothing here presents a replay as a live
computation.

`--live` writes its record to a scratch file and then COMPARES it, field by field, against the
committed one. It used to overwrite the committed record, which had two costs. A reader who
followed the README's own instructions was left with a modified working tree --
over `wall_s`, a stopwatch reading, since every other field reproduced exactly. And the run threw
away the only interesting thing it had just established: that it reproduces. Now it reports that
as a verdict, and the tree is untouched.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AE = ROOT / "experiments/aeroelastic_spike"
B, R, N = "\033[1m", "\033[0m", "\033[2m"


def rule(title: str) -> None:
    print(f"\n{B}{title}{R}\n" + "─" * 76)


def replay(served_path: Path | None = None) -> int:
    """Print the demo from a served-optimize record.

    `served_path` selects WHICH record section 3 and 4 come from, and nothing else. Sections 2 and
    5 read `qualification.json` and `wing_figure.json`, which are committed studies produced by
    other drivers -- a live re-run does not reproduce them, and tagging them as live would be the
    cross-run splice this project has already published once. So each section is tagged with where
    its own numbers came from, individually.
    """
    live = served_path is not None
    served = json.loads((served_path or AE / "served_optimize.json").read_text())
    qual = json.loads((AE / "qualification.json").read_text())
    fig = json.loads((AE / "wing_figure.json").read_text())
    tag = f"{N}[replayed from committed evidence]{R}"
    now = f"{N}[recomputed live, just now]{R}" if live else tag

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
    # Deliberately the COMMITTED record, not `served`: this section is tagged as committed
    # evidence, so every number under that tag must be committed evidence. The live run prints its
    # own qualification cost as it happens.
    committed = json.loads((AE / "served_optimize.json").read_text())
    print(f"  Cost: {committed['qualification']['objective_applies']} evaluations of the coupled "
          f"objective, paid once, before the optimizer starts.")
    # Say which rows crossed a network and which did not. The four-way matrix is computed IN
    # PROCESS; only the crossed-rigid row also ran across a URL inside the served pipeline. A
    # reader looking at four rows beside a served demo would otherwise reasonably assume all four.
    print(f"\n  {N}the four-way matrix above is computed in process "
          f"(experiments/aeroelastic_spike/qualification.py).{R}")
    print(f"  {N}the crossed-rigid row is the one that ALSO runs across a URL in the served "
          f"pipeline,{R}")
    print(f"  {N}where it returns the same FAIL at order 1.00 -- see section 4.{R}")

    rule("3 · Optimize with the gradient that qualified  " + now)
    o = served["optimize"]
    print(f"  objective      {o['J0']:.4f}  →  {o['J']:.4f}   "
          f"({100 * (1 - o['J'] / o['J0']):.1f} % better in {o['nit']} iterations)")
    print(f"  trimmed lift   C_L = {o['cl']:.4f}          (held fixed — not bought by "
          f"carrying less)")
    print(f"  induced drag   C_Di = {o['cdi']:.6f}")
    a = served["aero_only"]
    print(f"  washout        {abs(o['x'][0] - o['x'][2]) * 57.29578:.1f}° root to tip"
          f"   (aerodynamic-only: {abs(a['x'][0] - a['x'][2]) * 57.29578:.1f}°)")
    print(f"  divergence     q/q_D = {o['q_over_qd']:.3f}")
    print(f"\n  {B}The same pipeline driven by the aerodynamic component's own gradient:{R}")
    print(f"  its own model scored that wing {a['J_own']:.4f} — effectively a tie.")
    print(f"  the two simulators together score it {a['J_coupled']:.4f}, "
          f"{fig['aero_only_worse_pct']:.1f} % worse,")
    print(f"  carrying {fig['aero_only_drag_excess_pct']:.1f} % more induced drag at the same "
          f"lift and the same structure.")

    rule("4 · Both services, both directions  " + now)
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
    if not live:
        print(f"\n  {N}re-run live with:  .venv/bin/python scripts/aeroelastic_demo.py --live{R}")
    return 0


# `wall_s` is how long this machine took. It is the one field that MUST differ between two honest
# runs, and it is the only exemption -- everything else is a physical or accounting result and a
# difference in any of it is a reproduction failure, not noise.
TIMING_FIELDS = {"wall_s"}


def flatten(node, prefix=""):
    """Every leaf of the record, as dotted paths, so the comparison cannot skip a nested field."""
    if isinstance(node, dict):
        for k, v in node.items():
            yield from flatten(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from flatten(v, f"{prefix}[{i}]")
    else:
        yield prefix, node


def compare(live_path: Path, committed_path: Path) -> int:
    """Field by field against the committed record. Returns the number of real disagreements."""
    a = dict(flatten(json.loads(live_path.read_text())))
    b = dict(flatten(json.loads(committed_path.read_text())))
    only = sorted(set(a) ^ set(b))
    same, timing, differ = 0, [], []
    for k in sorted(set(a) & set(b)):
        if k.split(".")[-1] in TIMING_FIELDS:
            timing.append((k, b[k], a[k]))
        elif a[k] == b[k]:
            same += 1
        else:
            differ.append((k, b[k], a[k]))

    rule("Live against committed")
    print(f"  {same} of {same + len(differ)} comparable fields reproduce EXACTLY, "
          f"bit for bit, across the network.")
    for k, was, now in timing:
        print(f"  {N}{k}: {was} -> {now}   (wall-clock; exempt, this is a stopwatch reading){R}")
    for k, was, now in differ:
        print(f"  DIFFERS  {k}: committed {was!r}, live {now!r}")
    for k in only:
        print(f"  SHAPE    {k}: present in only one of the two records")
    if differ or only:
        print(f"\n  {B}{len(differ) + len(only)} disagreement(s). The committed evidence and this "
              f"machine do not agree.{R}")
    else:
        print(f"\n  {B}The committed evidence is exactly what this machine just computed.{R}")
    print(f"  {N}the committed record was not modified; the live one is at {live_path}{R}")
    return len(differ) + len(only)


def live() -> int:
    print(f"{B}LIVE{R} — starting both Tesseracts and recomputing everything (~2 min)\n",
          flush=True)
    committed = AE / "served_optimize.json"
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "served_optimize.live.json"
        rc = subprocess.call([sys.executable, str(AE / "run_served_optimize.py"),
                              "--out", str(out)])
        if rc != 0 or not out.is_file():
            print(f"\n{B}LIVE RUN FAILED{R} (exit {rc}). The committed evidence is untouched.")
            return rc or 1
        bad = compare(out, committed)
        print()
        replay(out)
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--live", action="store_true",
                    help="serve the components and recompute instead of replaying")
    return live() if ap.parse_args().live else replay()


if __name__ == "__main__":
    sys.exit(main())
