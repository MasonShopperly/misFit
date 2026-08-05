#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
"""misfit-check: cross-component derivative-consistency check for served Tesseracts.

WHAT IT DETECTS. Two services can each be internally consistent -- each passing the
official per-component `tesseract-runtime check-gradients` -- while the gradient one
serves is not the derivative of the objective the other serves. This tool tests that
CROSS-component relationship, URL-only, using the Taylor-remainder order sweep whose
decisive prototype matrix is committed in results/taylor_remainder_prototype.md
(correct pair -> order ~2 PASS; wrong-gradient pair -> order 1.0 FAIL; noise -> withheld).

COMPLEMENTARITY, not competition:
  1. `tesseract-runtime check-gradients` verifies each component against ITSELF;
  2. this tool tests the derivative relationship ACROSS components;
  3. misFit's in-loop policy uses a cheaper one-step probe for live arbitration.

WHAT A VERDICT MEANS. PASS: along the tested directions at the tested point, the
supplied directional derivative matches the objective to second order. FAIL: the
remainder decays at first order -- the analytic signature of a wrong gradient along
that direction. INCONCLUSIVE: the sweep hit a noise floor or mixed orders; no verdict
is issued rather than a wrong one. NONE of these is a proof of global gradient
correctness: the test sees finitely many directions at one point.

    .venv/bin/python scripts/misfit_check.py OBJECTIVE_URL GRADIENT_URL \\
        --point '[-3.0, -3.4, ...]' [--direction gradient|diagonal|'[...]']... \\
        [--json out.json]

Exit codes (stable contract): 0 PASS on every direction; 2 FAIL on any direction;
3 INCONCLUSIVE (no FAIL, not all PASS); 4 connection/configuration failure;
5 malformed service response; 1 internal error.
Cost: 6 objective applies per direction + 1 gradient call, printed. The step schedule,
floor, plateau and verdict rules are the decisive prototype's, imported from its
harness -- one source of truth (experiments/taylor_probe/run_taylor.py).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

EXIT_PASS, EXIT_INTERNAL, EXIT_FAIL, EXIT_INCONCLUSIVE = 0, 1, 2, 3
EXIT_CONNECT, EXIT_MALFORMED = 4, 5


def build_pair(url_obj: str, url_grad: str):
    from tesseract_core import Tesseract
    to, tg = Tesseract.from_url(url_obj), Tesseract.from_url(url_grad)

    def J(m):
        out = to.apply({"m": np.asarray(m, np.float64)})
        if "J" not in out:
            raise MalformedResponse(f"objective response lacks 'J': keys {list(out)}")
        return float(np.asarray(out["J"]))

    def g(m):
        out = tg.vector_jacobian_product(
            {"m": np.asarray(m, np.float64)}, vjp_inputs=["m"], vjp_outputs=["J"],
            cotangent_vector={"J": np.float64(1.0)})
        if "m" not in out:
            raise MalformedResponse(f"gradient response lacks 'm': keys {list(out)}")
        return np.asarray(out["m"], dtype=np.float64)
    return J, g


class MalformedResponse(Exception):
    pass


def run_check(J, g, m, directions: dict) -> dict:
    """Core check over callables; the CLI wraps this with URL clients.
    directions: name -> vector (unnormalized; sweep normalizes)."""
    from experiments.taylor_probe.run_taylor import sweep
    m = np.asarray(m, dtype=np.float64)
    gv = g(m)
    out = {"point": m.tolist(), "supplied_gradient": gv.tolist(),
           "directions": {}, "gradient_calls": 1}
    for name, d in directions.items():
        out["directions"][name] = sweep(J, gv, m, d, name)
    verdicts = [v["verdict"] for v in out["directions"].values()]
    out["verdict"] = ("FAIL" if "FAIL" in verdicts else
                      "PASS" if verdicts and all(v == "PASS" for v in verdicts) else
                      "INCONCLUSIVE")
    out["objective_applies_total"] = sum(
        v.get("objective_applies", 0) for v in out["directions"].values())
    out["limitation"] = ("finitely many directions at one point; NOT a proof of "
                         "global gradient correctness. Near a stationary point the "
                         "test loses power (see the committed prototype record).")
    out["recommended_next"] = {
        "FAIL": "do not trust this gradient source for this objective; if it is one of "
                "several providers, arbitrate away from it (misFit's in-loop policy) "
                "and run the official per-component checker on each side to localize",
        "PASS": "consistent along the tested directions; for component-local assurance "
                "run tesseract-runtime check-gradients on each service's own module",
        "INCONCLUSIVE": "no verdict issued; retry with a different point or direction, "
                        "or reduce objective noise before concluding anything",
    }[out["verdict"]]
    return out


def make_directions(specs: list[str], gv: np.ndarray) -> dict:
    dirs = {}
    for s in specs:
        if s == "gradient":
            if float(np.linalg.norm(gv)) == 0.0:
                dirs["gradient"] = None  # reported, not swept
            else:
                dirs["gradient"] = -gv
        elif s == "diagonal":
            dirs["diagonal"] = np.ones_like(gv)
        else:
            dirs[f"custom{len(dirs)}"] = np.asarray(json.loads(s), dtype=np.float64)
    return dirs


def main() -> int:
    ap = argparse.ArgumentParser(prog="misfit-check", add_help=True)
    ap.add_argument("objective_url")
    ap.add_argument("gradient_url")
    ap.add_argument("--point", required=True, help="JSON array, the design point m")
    ap.add_argument("--direction", action="append", default=None,
                    help="gradient | diagonal | JSON array (repeatable; "
                         "default: gradient + diagonal)")
    ap.add_argument("--json", help="write the machine-readable record here")
    args = ap.parse_args()

    try:
        m = np.asarray(json.loads(args.point), dtype=np.float64)
        J, g = build_pair(args.objective_url, args.gradient_url)
        gv = g(m)                      # first wire contact: connection errors land here
        specs = args.direction or ["gradient", "diagonal"]
        dirs = make_directions(specs, gv)
        dropped = [k for k, v in dirs.items() if v is None]
        dirs = {k: v for k, v in dirs.items() if v is not None}
        if not dirs:
            print("misfit-check: supplied gradient is exactly zero and no other "
                  "direction was given -- the gradient-direction test is undefined "
                  "here (documented power loss). Give --direction diagonal.")
            return EXIT_INCONCLUSIVE
        rec = run_check(J, lambda _m: gv, m, dirs)
        if dropped:
            rec["dropped_directions"] = {
                k: "supplied gradient exactly zero; direction undefined"
                for k in dropped}
    except MalformedResponse as e:
        print(f"misfit-check: malformed service response: {e}")
        return EXIT_MALFORMED
    except (ConnectionError, OSError, TimeoutError) as e:
        print(f"misfit-check: cannot reach a service: {type(e).__name__}: {e}")
        return EXIT_CONNECT
    except json.JSONDecodeError as e:
        print(f"misfit-check: bad --point/--direction JSON: {e}")
        return EXIT_CONNECT
    except Exception as e:                                    # noqa: BLE001
        # requests wraps connection errors in its own types; classify by name.
        if "Connection" in type(e).__name__ or "Timeout" in type(e).__name__:
            print(f"misfit-check: cannot reach a service: {type(e).__name__}: {e}")
            return EXIT_CONNECT
        if "Validation" in type(e).__name__ or "HTTP" in type(e).__name__:
            print(f"misfit-check: malformed request/response: "
                  f"{type(e).__name__}: {str(e)[:300]}")
            return EXIT_MALFORMED
        print(f"misfit-check: internal error: {type(e).__name__}: {e}")
        return EXIT_INTERNAL

    print(f"misfit-check  {args.objective_url}  vs  {args.gradient_url}")
    for name, v in rec["directions"].items():
        f = v.get("fitted_order")
        print(f"  {name:<12s} {v['verdict']:<14s} fitted order "
              f"{f if f is None else round(f, 3)}  "
              f"usable rungs {v.get('n_usable', '-')}  "
              f"applies {v.get('objective_applies', '-')}")
    print(f"  VERDICT {rec['verdict']} | total objective applies "
          f"{rec['objective_applies_total']} + 1 gradient call")
    print(f"  {rec['limitation']}")
    print(f"  next: {rec['recommended_next']}")
    if args.json:
        Path(args.json).write_text(json.dumps(rec, indent=1, default=str) + "\n")
    return {"PASS": EXIT_PASS, "FAIL": EXIT_FAIL,
            "INCONCLUSIVE": EXIT_INCONCLUSIVE}[rec["verdict"]]


if __name__ == "__main__":
    sys.exit(main())
