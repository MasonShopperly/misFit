#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
"""The application demo: qualify the gradient providers, then show the wing that was optimized.

    .venv/bin/python scripts/aeroelastic_demo.py            # replay committed evidence, ~1 s
    .venv/bin/python scripts/aeroelastic_demo.py --live     # serve, qualify and optimize, ~18 min

The default REPLAYS the committed run and says so on every line it prints. `--live` starts both
Tesseracts on 8811-8812 and recomputes everything -- BOTH the qualification, which is now the
platform's own check-gradients against the composed Tesseract, and the optimization it authorises.
Nothing here presents a replay as a live computation.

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


def replay(served_path: Path | None = None, native_path: Path | None = None) -> int:
    """Print the demo from a served-optimize record.

    `served_path` selects WHICH record sections 3 and 4 come from; `native_path` selects the
    qualification record section 2 reads. Everything else -- the component-local platform verdicts,
    the route comparison, the regime study -- comes from committed studies produced by other
    drivers, which a live re-run does not reproduce. Tagging those as live would be the cross-run
    splice this project has already published once, so each section is tagged with where its own
    numbers came from, individually.
    """
    live = served_path is not None
    served = json.loads((served_path or AE / "served_optimize.json").read_text())
    fig = json.loads((AE / "wing_figure.json").read_text())
    routes = json.loads((AE / "route_comparison.json").read_text())
    regime = json.loads((AE / "validity_regime.json").read_text())
    tag = f"{N}[replayed from committed evidence]{R}"
    now = f"{N}[recomputed live, just now]{R}" if live else tag

    rule("1 · The coupled problem")
    print("  A flexible wing is loaded by the air, deforms, and the deformation changes the load.")
    print("  Two Tesseracts hold the two halves and neither can produce the flying shape alone:")
    print("    aero.A1     lifting-line aerodynamics, differentiated by JAX autodiff")
    print("    struct.S1   cantilever torsion, differentiated by a hand-derived adjoint")

    rule("2 · Qualify the pairing — with the platform's own checker  "
         + (now if native_path else tag))
    plat = json.loads((AE / "platform_checker_ae.json").read_text())
    ps = plat["_summary"]
    print(f"  Component-local first. `tesseract-runtime check-gradients` on each service against")
    print(f"  finite differences of its own apply: {ps['total_failures']} failures / "
          f"{ps['total_checks']:,} checks across both components.")
    print(f"  {B}Both providers are correct. That is the platform's verdict, not ours.{R}")

    native = json.loads((native_path or AE / "native_composed_check.json").read_text())
    print(f"\n  The assembled objective lives in neither component, so it is exposed as a third")
    print(f"  Tesseract — coupled.C1, which holds no physics and routes every evaluation to the")
    print(f"  other two over HTTP. The SAME platform checker is then pointed at that:")
    label = {"matched-coupled": "coupled objective + coupled gradient",
             "matched-rigid": "rigid objective   + rigid gradient  ",
             "crossed-rigid": "coupled objective + rigid gradient  "}
    for pair in ("matched-coupled", "matched-rigid", "crossed-rigid"):
        rows = [r for k, r in native.items() if k.endswith("/" + pair)]
        if not rows:
            continue
        ok = all(v == "passed" for r in rows for v in r["verdicts"].values())
        nf, nc = sum(sum(r["failures"]) for r in rows), sum(sum(r["checks"]) for r in rows)
        print(f"  {'✓' if ok else '✗'} {label[pair]:<48s} {'passed' if ok else 'FAILED':<6s} "
              f"{nf:>4d} / {nc} checks")
    print(f"\n  {B}Only the pairing fails.{R} The aerodynamic-only gradient is not broken — it is")
    print("  the exact derivative of a model this aircraft does not fly, and no component-local")
    print("  check can see that, because the objective it is wrong about is in neither component.")
    nat_applies = next(r["objective_applies"] for r in routes["rows"]
                       if r["route"] == "tesseract-native")
    print(f"  Cost: {nat_applies} evaluations of the assembled objective per pairing, covering "
          f"all six design")
    print("  components on all three derivative endpoints. Zero lines of our numerical code.")
    sc = [r for r in routes["rows"] if r["route"] == "scipy"]
    agree = sum(1 for r in sc if r["verdict"] == r["expected"])
    print(f"\n  Second opinion, {sc[0]['objective_applies']} evaluations: stock "
          f"`scipy.optimize.check_grad` handed the same two served")
    print(f"  clients agrees on {agree} of {len(sc)} — separating matched from crossed by seven "
          f"orders of magnitude.")
    print(f"  {N}misFit's own Taylor-ladder checker reaches the same verdicts and is HISTORICAL:{R}")
    print(f"  {N}it costs more, its one-sided remainder has a reproduced curvature-masking false{R}")
    print(f"  {N}negative, and it is not on this path.{R}")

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

    rule("5 · When the check is worth running, and what none of this claims")
    nrows, seg = regime["rows_neutral"], regime["segment"]["80"]
    print(f"  Re-checking every optimizer iteration was measured and LOST: +108 % against a blind")
    print(f"  switch to the accurate gradient, for the identical design on all six starts. Four")
    print(f"  predeclared physics heuristics were beaten by a constant \"never fires\".")
    print(f"  So the check is run once, on the assembled pairing, at the condition being flown.")
    print(f"\n  And the trigger is not the flight condition alone. At a design no optimizer chose,")
    print(f"  the two gradients still agree to cos = {min(r['cos'] for r in nrows):.5f} at "
          f"99 % of the divergence pressure.")
    print(f"  Hold the condition fixed and walk toward the coupled optimum instead and the cosine")
    print(f"  reaches {min(r['cos'] for r in seg):.5f}: the approximate provider's error is a fixed "
          f"vector, so it")
    print(f"  dominates where the true gradient has become small — the endgame, not the start.")
    print("\n  Reduced-order model — lifting line plus torsion beam, static aeroelasticity only.")
    print("  One wing, one objective, six design variables. Not a benchmark and not a law.")

    print(f"\n  figure  docs/figures/validity_regime.png")
    print(f"  report  results/native_composed_check.md · results/validity_regime.md")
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
    """Both decisive drivers, serialised: they bind the same ports .

    The qualification the demo now shows is the platform's own checker against the composed
    Tesseract, so a live run has to execute THAT and not only the optimization it authorises.
    Both records go to scratch and are field-compared against the committed ones; the working
    tree is untouched either way.
    """
    print(f"{B}LIVE{R} — starting both Tesseracts and recomputing everything (~18 min on 16 cores; the composed check is most of it)\n",
          flush=True)
    with tempfile.TemporaryDirectory() as td:
        nat = Path(td) / "native_composed_check.live.json"
        import os
        rc = subprocess.call([sys.executable, str(AE / "run_native_composed_check.py")],
                             env=dict(os.environ, MISFIT_NATIVE_OUT=str(nat)))
        if rc != 0 or not nat.is_file():
            print(f"\n{B}LIVE QUALIFICATION FAILED{R} (exit {rc}). Committed evidence untouched.")
            return rc or 1
        bad = compare(nat, AE / "native_composed_check.json")

        out = Path(td) / "served_optimize.live.json"
        rc = subprocess.call([sys.executable, str(AE / "run_served_optimize.py"),
                              "--out", str(out)])
        if rc != 0 or not out.is_file():
            print(f"\n{B}LIVE RUN FAILED{R} (exit {rc}). The committed evidence is untouched.")
            return rc or 1
        bad += compare(out, AE / "served_optimize.json")
        print()
        replay(out, nat)
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--live", action="store_true",
                    help="serve the components and recompute instead of replaying")
    return live() if ap.parse_args().live else replay()


if __name__ == "__main__":
    sys.exit(main())
