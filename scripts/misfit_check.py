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
remainder decays at first order -- the analytic signature of a gradient that is not a
derivative of THIS objective along
that direction. INCONCLUSIVE: the sweep hit a noise floor or mixed orders; no verdict
is issued rather than a wrong one. NONE of these is a proof of global gradient
correctness: the test sees finitely many directions at one point.

    .venv/bin/python scripts/misfit_check.py OBJECTIVE_URL GRADIENT_URL \\
        --point '[-3.0, -3.4, ...]' [--direction gradient|diagonal|'[...]']... \\
        [--json out.json]

Exit codes (stable contract): 0 PASS on every direction; 2 FAIL on any direction;
3 INCONCLUSIVE (no FAIL, not all PASS); 4 cannot reach a service; 5 malformed service
response; 6 local usage error -- bad arguments, detected before any network contact;
1 internal error. 6 is additive (2026-08-06): local argument errors previously shared 4
with unreachable services, so a script could not tell a typo from an outage.
Cost: 6 objective applies per direction + 1 gradient call, printed. The step schedule,
floor, plateau and verdict rules are the decisive prototype's, imported from its
harness -- one source of truth (experiments/taylor_probe/run_taylor.py).

KNOWN FALSE NEGATIVE (reproduced 2026-08-06, not patched). The remainder below is FORWARD, so it
carries the gradient error at order h AND the objective's curvature along the probe at order h^2.
They cross at h* = 2|e_p| / (C (d.p)^2). If the whole ladder sits above h*, curvature dominates
every rung, the fit reads order 2, and this returns PASS on a gradient it should reject -- measured
at an absolute error of 1e-4 with curvature 1e2..1e8, PASS at order 2.0 every time, where a
two-evaluation CENTRAL difference cancels the curvature term identically and reports the error
exactly. Fixtures in scripts/test_misfit_check.py::curvature_masking_cases. Changing the stencil
would mean rerunning every committed qualification record, so the limit is stated here instead.

Superseded on 2026-08-06. This tool is no longer the check used on the main path. The active route is the platform's own
`tesseract-runtime check-gradients` against the composed Tesseract `coupled.C1`, with stock
`scipy.optimize.check_grad` as a two-evaluation second opinion. There are three reasons:

  * it costs more. 12 or 24 objective applies against the native route's 13 for six design
    components and three endpoints, and against SciPy's 2 for one direction;
  * its remainder is ONE-SIDED, and the reproduced consequence is a false PASS on a wrong gradient
    across eight decades of curvature;
  * it is 318 lines of numerical code this repository does not need to ship.

It is kept unchanged because the committed qualification records were produced by it, and
changing the stencil would mean rerunning both studies.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

EXIT_PASS, EXIT_INTERNAL, EXIT_FAIL, EXIT_INCONCLUSIVE = 0, 1, 2, 3
EXIT_CONNECT, EXIT_MALFORMED, EXIT_USAGE = 4, 5, 6

# The one place the verdict -> exit mapping lives. It used to be a dict literal inside main(), and
# the test that "checked" it built a second literal from the same three pairs and compared them to
# each other -- a tautology that could not fail. A test can only check this by importing it.
VERDICT_EXIT = {"PASS": EXIT_PASS, "FAIL": EXIT_FAIL, "INCONCLUSIVE": EXIT_INCONCLUSIVE}

# Connect, then read. A checker with no read timeout waits forever on a service that accepted the
# connection and then hung, which is the failure a served boundary actually produces -- and the
# documented exit code 4 could never be reached.
HTTP_TIMEOUT = (5.0, 300.0)

SCHEMA_VERSION = "1.1"


class UsageError(ValueError):
    """A local argument is unusable. Raised before any service is contacted."""


class MalformedResponse(Exception):
    """A service answered something outside its contract."""


def checker_version() -> str:
    """The commit the checker ran from, so a record can be traced to a source state."""
    import subprocess
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=10)
        sha = out.stdout.strip() if out.returncode == 0 else ""
        dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain",
                                "--untracked-files=no"], capture_output=True, text=True,
                               timeout=10).stdout.strip()
        return f"{sha}{'-dirty' if dirty else ''}" if sha else "unknown"
    except Exception:                                              # noqa: BLE001
        return "unknown"


def finite_vector(name: str, value, n: int | None = None) -> np.ndarray:
    """A design point or a direction: one-dimensional, numeric, finite, and the right length."""
    try:
        v = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as e:
        raise UsageError(f"{name} is not a numeric array: {e}") from None
    if v.ndim != 1:
        raise UsageError(f"{name} must be a one-dimensional array; got shape {v.shape}")
    if v.size == 0:
        raise UsageError(f"{name} is empty")
    if not np.all(np.isfinite(v)):
        raise UsageError(f"{name} contains non-finite entries")
    if n is not None and v.size != n:
        raise UsageError(f"{name} has length {v.size}; the point has length {n}")
    return v


def build_pair(url_obj: str, url_grad: str):
    from tesseract_core import Tesseract
    to = Tesseract.from_url(url_obj, timeout=HTTP_TIMEOUT)
    tg = Tesseract.from_url(url_grad, timeout=HTTP_TIMEOUT)

    def J(m):
        out = to.apply({"m": np.asarray(m, np.float64)})
        if "J" not in out:
            raise MalformedResponse(f"objective response lacks 'J': keys {list(out)}")
        j = np.asarray(out["J"], dtype=np.float64)
        if j.size != 1:
            raise MalformedResponse(f"objective returned J with shape {j.shape}; expected a scalar")
        v = float(j.reshape(()))
        if not math.isfinite(v):
            raise MalformedResponse(f"objective returned a non-finite J ({v!r}); the remainder "
                                    f"sweep has nothing to measure")
        return v

    def g(m):
        out = tg.vector_jacobian_product(
            {"m": np.asarray(m, np.float64)}, vjp_inputs=["m"], vjp_outputs=["J"],
            cotangent_vector={"J": np.float64(1.0)})
        if "m" not in out:
            raise MalformedResponse(f"gradient response lacks 'm': keys {list(out)}")
        gv = np.asarray(out["m"], dtype=np.float64)
        if gv.shape != np.shape(m):
            raise MalformedResponse(
                f"gradient has shape {gv.shape} but the point has shape {np.shape(m)}; "
                f"these are not the same design space")
        if not np.all(np.isfinite(gv)):
            raise MalformedResponse("gradient contains non-finite entries")
        return gv
    return J, g


def run_check(J, g, m, directions: dict) -> dict:
    """Core check over callables; the CLI wraps this with URL clients.
    directions: name -> vector (unnormalized; sweep normalizes)."""
    from experiments.taylor_probe.run_taylor import H0, N_HALVINGS, sweep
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
    out["meta"] = {
        "schema_version": SCHEMA_VERSION,
        "checker_commit": checker_version(),
        "point_dimension": int(m.size),
        "direction_names": sorted(out["directions"]),
        # Read from the harness, never retyped: one source of truth for the schedule.
        "step_schedule": {"h0": H0, "rule": "h_j = h0 / 2**j", "n_rungs": N_HALVINGS + 1},
    }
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


GRADIENT_DIRECTION = object()      # sentinel: resolvable only once the gradient is fetched


def parse_directions(specs: list[str], n: int) -> dict:
    """name -> direction vector, validated OFFLINE against the point's dimension.

    Only the `gradient` direction needs the service, so it is left as a sentinel; everything else
    is checked here, before a socket is opened. A zero or mis-shaped direction has no directional
    derivative and the sweep divides by its norm, so both are usage errors rather than results.
    """
    dirs: dict = {}
    for s in specs:
        if s == "gradient":
            dirs["gradient"] = GRADIENT_DIRECTION
        elif s == "diagonal":
            dirs["diagonal"] = finite_vector("the diagonal direction",
                                             np.ones(n, dtype=np.float64), n)
        else:
            try:
                parsed = json.loads(s)
            except json.JSONDecodeError as e:
                raise UsageError(f"--direction {s!r} is neither 'gradient', 'diagonal', nor "
                                 f"valid JSON: {e}") from None
            v = finite_vector(f"--direction {s!r}", parsed, n)
            if not np.any(v):
                raise UsageError(f"--direction {s!r} is exactly zero; a zero direction has no "
                                 f"directional derivative")
            dirs[f"custom{len(dirs)}"] = v
    return dirs


def resolve_gradient_direction(dirs: dict, gv: np.ndarray) -> dict:
    """Steepest descent, once the supplied gradient is known. None at a stationary point: the
    direction is undefined there, which is a documented power loss, not a crash."""
    if "gradient" in dirs and dirs["gradient"] is GRADIENT_DIRECTION:
        dirs["gradient"] = None if float(np.linalg.norm(gv)) == 0.0 else -gv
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
        # Arguments first, and entirely offline: a typo must never be reported as an outage.
        try:
            point = json.loads(args.point)
        except json.JSONDecodeError as e:
            raise UsageError(f"--point is not valid JSON: {e}") from None
        m = finite_vector("--point", point)
        specs = args.direction or ["gradient", "diagonal"]
        dirs = parse_directions(specs, m.size)          # still offline
        J, g = build_pair(args.objective_url, args.gradient_url)
        gv = g(m)                      # first wire contact: connection errors land here
        dirs = resolve_gradient_direction(dirs, gv)
        dropped = [k for k, v in dirs.items() if v is None]
        dirs = {k: v for k, v in dirs.items() if v is not None}
        if not dirs:
            print("misfit-check: supplied gradient is exactly zero and no other "
                  "direction was given -- the gradient-direction test is undefined "
                  "here (documented power loss). Give --direction diagonal.")
            return EXIT_INCONCLUSIVE
        rec = run_check(J, lambda _m: gv, m, dirs)
        rec["meta"]["objective_url"] = args.objective_url
        rec["meta"]["gradient_url"] = args.gradient_url
        if dropped:
            rec["dropped_directions"] = {
                k: "supplied gradient exactly zero; direction undefined"
                for k in dropped}
    except UsageError as e:
        print(f"misfit-check: {e}")
        return EXIT_USAGE
    except MalformedResponse as e:
        print(f"misfit-check: malformed service response: {e}")
        return EXIT_MALFORMED
    except (ConnectionError, OSError, TimeoutError) as e:
        print(f"misfit-check: cannot reach a service: {type(e).__name__}: {e}")
        return EXIT_CONNECT
    except json.JSONDecodeError as e:
        # Not a local argument -- those are parsed above and raise UsageError. Reaching here means
        # a SERVICE sent something that is not JSON.
        print(f"misfit-check: malformed service response (not JSON): {e}")
        return EXIT_MALFORMED
    except Exception as e:                                    # noqa: BLE001
        # requests wraps connection errors in its own types; classify by name.
        if "Connection" in type(e).__name__ or "Timeout" in type(e).__name__:
            print(f"misfit-check: cannot reach a service: {type(e).__name__}: {e}")
            return EXIT_CONNECT
        # An error STATUS from a service is the service's problem, not ours. tesseract-core
        # surfaces it as a bare RuntimeError("Error <code> from Tesseract: ..."), which matches
        # none of the name tests below, so a 500 used to be reported as "internal error" and
        # exit 1 -- the checker taking the blame for the component it is checking, and the
        # documented meaning of exit 5 never being reached.
        if isinstance(e, RuntimeError) and re.match(r"Error \d{3} from Tesseract", str(e)):
            print(f"misfit-check: a service returned an error status: {str(e)[:300]}")
            return EXIT_MALFORMED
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
        # Standards-compliant: allow_nan=False rejects NaN/Infinity rather than emitting the
        # non-standard literals most parsers refuse, and there is no `default=` fallback silently
        # stringifying a value nobody meant to serialise. A record that cannot be written is a
        # defect to surface, not to paper over.
        try:
            text = json.dumps(rec, indent=1, allow_nan=False, sort_keys=False)
        except (ValueError, TypeError) as e:
            print(f"misfit-check: the record is not serialisable as standard JSON: {e}")
            return EXIT_INTERNAL
        Path(args.json).write_text(text + "\n")
    return VERDICT_EXIT[rec["verdict"]]


if __name__ == "__main__":
    sys.exit(main())
