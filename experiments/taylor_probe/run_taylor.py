#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
"""Taylor-remainder prototype.

DEFINITION:

    R(h) = | J(m + h p) - J(m) - h g^T p |          (FORWARD remainder)

  - direction p is L2-NORMALIZED; a zero direction is an error, never skipped silently;
  - steps h_j = h0 / 2^j, j = 0..4  (5 rungs), h0 = 1e-5 in design (m) space, frozen;
  - cost per subject-direction: 1 apply for J(m) + 5 rung applies = 6 objective applies
    (frozen cap 12) + 1 gradient call;
  - floating-point floor: rung j is floor-limited when
        R(h_j) <= 8 * eps64 * max(|J(m)|, |J(m + h_j p)|)
    (safety factor 8, documented; floor-limited rungs are unusable);
  - per-pair order estimates: order_j = log2( R(h_j) / R(h_{j+1}) )  (h halves, so the
    log2-ratio IS the local slope); fitted order = least-squares slope of log2 R against
    log2 h over usable rungs;
  - non-finite J anywhere -> the subject-direction is INVALID (reported, not classified);
  - no repeated evaluations: every apply is counted once, and the counter is reported.

VERDICT RULES (fixed on 2026-08-05, before the runs that use them; the first plateau constant
could never pass and was replaced):
  PASS          all per-pair orders on usable rungs >= 1.7, with >= 3 usable rungs
  FAIL          least-squares fitted order <= 1.3 with >= 3 usable rungs
  INCONCLUSIVE  anything else
  plateau       successive-pair local order < 0.5 (ratio < sqrt(2) under halving);
                usability truncates at the first unusable rung (contiguous window)

Test cases:
  correct-1d      T1 objective + T1's own VJP        at the committed start-3 m0
  mismatch-1d     T1 objective + T2's VJP            at the same m0
  mismatch-2d     F2 objective + C2's VJP            at m0 = [ln 0.05]
  near-stationary F2 objective + F2's own VJP        at m = [ln 0.02]  (THE stationary
                  point of the twin -- a flat case chosen before the run,
                  to show where the check loses power)
  noise-fixture   transparent synthetic (label: FIXTURE, a check of the script, not a result):
                  J(x) = 0.5||x||^2 + 1e-12 sin(1e7 x.b), supplied gradient = x
                  (the smooth part) -- the 1e-12 term is the controlled noise floor.

    run_taylor.py            -> results/taylor_remainder.json (+ text summary)
"""
from __future__ import annotations

import json
import math
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
RESULTS = HERE / "results"
VENV = ROOT / ".venv" / "bin"

H0 = 1e-5
N_HALVINGS = 4
PASS_MIN = 1.7
FAIL_MAX = 1.3
PLATEAU_RATIO = math.sqrt(2.0)   # pre-asymptotic: local order < 0.5
FLOOR_FACTOR = 8.0
COST_CAP = 12
EPS64 = float(np.finfo(np.float64).eps)
P1, P2 = 8931, 8932


def sweep(J, g_vec, m, p, label):
    """One subject-direction: residuals, usable mask, orders, verdict, counts."""
    p = np.asarray(p, dtype=np.float64)
    nrm = float(np.linalg.norm(p))
    if nrm == 0.0:
        raise ValueError(f"{label}: zero direction")
    p = p / nrm
    applies = 0

    def eval_J(x):
        nonlocal applies
        applies += 1
        return float(J(x))

    J0 = eval_J(m)
    gTp = float(np.asarray(g_vec, dtype=np.float64) @ p)
    hs, Rs, floors = [], [], []
    for j in range(N_HALVINGS + 1):
        h = H0 / (2 ** j)
        Jh = eval_J(m + h * p)
        if not (math.isfinite(Jh) and math.isfinite(J0)):
            return {"label": label, "verdict": "INVALID",
                    "reason": "non-finite objective", "objective_applies": applies}
        hs.append(h)
        Rs.append(abs(Jh - J0 - h * gTp))
        floors.append(FLOOR_FACTOR * EPS64 * max(abs(J0), abs(Jh)))
    if applies > COST_CAP:
        raise RuntimeError(f"{label}: {applies} applies exceeds the frozen cap {COST_CAP}")

    usable = [bool(Rs[j] > floors[j]) for j in range(len(Rs))]
    if False in usable:                     # contiguity: truncate at first unusable rung
        first_bad = usable.index(False)
        for j in range(first_bad, len(usable)):
            usable[j] = False
    # plateau: first successive pair of then-usable rungs whose residual change is
    # slower than the frozen ratio; rungs from the plateau onward are unusable.
    plateau_at = None
    for j in range(len(Rs) - 1):
        if usable[j] and usable[j + 1] and Rs[j + 1] > 0 \
                and (Rs[j] / Rs[j + 1]) < PLATEAU_RATIO:
            plateau_at = j + 1
            break
    if plateau_at is not None:
        for j in range(plateau_at, len(usable)):
            usable[j] = False
    n_use = sum(usable)

    pair_orders = [
        {"between": [j, j + 1],
         "order": (math.log2(Rs[j] / Rs[j + 1]) if Rs[j + 1] > 0 else None),
         "usable": usable[j] and usable[j + 1]}
        for j in range(len(Rs) - 1)]
    fit = None
    if n_use >= 2:
        xs = [math.log2(hs[j]) for j in range(len(hs)) if usable[j]]
        ys = [math.log2(Rs[j]) for j in range(len(hs)) if usable[j]]
        xb, yb = sum(xs) / len(xs), sum(ys) / len(ys)
        denom = sum((x - xb) ** 2 for x in xs)
        fit = sum((x - xb) * (y - yb) for x, y in zip(xs, ys)) / denom if denom else None

    use_pairs = [po["order"] for po in pair_orders if po["usable"] and po["order"] is not None]
    if plateau_at is not None and n_use < 3:
        verdict = "INCONCLUSIVE"
    elif use_pairs and n_use >= 3 and all(o >= PASS_MIN for o in use_pairs):
        verdict = "PASS"
    elif fit is not None and fit <= FAIL_MAX and n_use >= 3:
        verdict = "FAIL"
    else:
        verdict = "INCONCLUSIVE"
    return {"label": label, "h": hs, "R": Rs, "floor": floors, "usable": usable,
            "plateau_at": plateau_at, "n_usable": n_use,
            "pair_orders": pair_orders, "fitted_order": fit, "verdict": verdict,
            "objective_applies": applies,
            "gradient_calls": "1 per subject, shared across its directions",
            "J0": J0, "gTp": gTp}


# ------------------------------------------------------------------ serving (jax_chain idiom)
def free(port):
    s = socket.socket(); s.settimeout(0.4)
    r = s.connect_ex(("127.0.0.1", port)) != 0
    s.close(); return r


def start(api: Path, port: int, env_extra: dict) -> subprocess.Popen:
    env = dict(os.environ, TESSERACT_API_PATH=str(api), PYTHONDONTWRITEBYTECODE="1")
    env.update(env_extra)
    return subprocess.Popen(
        [str(VENV / "tesseract-runtime"), "serve", "--host", "127.0.0.1",
         "--port", str(port)],
        env=env, cwd=tempfile.mkdtemp(prefix=f"taylor{port}_"),
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)


def wait_healthy(url, timeout=240.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.4)
    raise SystemExit(f"{url} never became healthy")


def url_pair(url_obj, url_grad):
    from tesseract_core import Tesseract
    to, tg = Tesseract.from_url(url_obj), Tesseract.from_url(url_grad)

    def J(m):
        return float(np.asarray(to.apply({"m": np.asarray(m, np.float64)})["J"]))

    def g(m):
        return np.asarray(tg.vector_jacobian_product(
            {"m": np.asarray(m, np.float64)}, vjp_inputs=["m"], vjp_outputs=["J"],
            cotangent_vector={"J": np.float64(1.0)})["m"])
    return J, g


def run_subject(name, J, g, m, out):
    m = np.asarray(m, dtype=np.float64)
    gv = g(m)
    dirs = {"probe": -gv, "diagonal": np.ones_like(m)}
    if float(np.linalg.norm(gv)) == 0.0:
        # the near-stationary case: the supplied gradient is exactly zero, so the probe
        # direction is undefined -- report that honestly and sweep the diagonal only.
        out[name] = {"note": "supplied gradient is exactly zero; probe direction "
                             "undefined (predeclared power loss, shown not hidden)"}
        dirs = {"diagonal": np.ones_like(m)}
    if len(dirs) == 2 and m.size == 1:
        pa = -gv / np.linalg.norm(gv)
        pb = np.ones_like(m)
        if float(pa[0]) == float(pb[0] / np.linalg.norm(pb)):
            out[f"{name}::directions_coincide"] = (
                "scalar design: probe and diagonal are the same direction -- one "
                "measurement, not two confirmations")
    for dname, d in dirs.items():
        out[f"{name}::{dname}"] = sweep(J, gv, m, d, f"{name}::{dname}")


def main() -> int:
    RESULTS.mkdir(exist_ok=True)
    for p in (P1, P2):
        if not free(p):
            raise SystemExit(f"port {p} busy")
    out: dict = {}
    m0_1d = np.asarray(next(
        r["m0"] for r in json.loads((ROOT / "experiments/phase3b/results/"
                                     "phase3b_Kinf_c16.json").read_text())["runs"]
        if r["start"] == 3), dtype=np.float64)

    # ---- 1-D subjects, served
    procs = [start(ROOT / "submission/t1_objective/tesseract_api.py", P1, {}),
             start(ROOT / "submission/t2_coarse_gradient/tesseract_api.py", P2,
                   {"SPIKE_N": "19"})]
    try:
        wait_healthy(f"http://127.0.0.1:{P1}")
        wait_healthy(f"http://127.0.0.1:{P2}")
        J1, g_self = url_pair(f"http://127.0.0.1:{P1}", f"http://127.0.0.1:{P1}")
        _, g_coarse = url_pair(f"http://127.0.0.1:{P1}", f"http://127.0.0.1:{P2}")
        run_subject("correct-1d", J1, g_self, m0_1d, out)
        run_subject("mismatch-1d", J1, g_coarse, m0_1d, out)
    finally:
        for p in procs:
            os.killpg(os.getpgid(p.pid), signal.SIGTERM)
        time.sleep(0.8)

    # ---- 2-D subjects, served
    procs = [start(ROOT / "experiments/twod_slice/f2_fine/tesseract_api.py", P1, {}),
             start(ROOT / "experiments/twod_slice/c2_coarse/tesseract_api.py", P2,
                   {"SPIKE_N": "31"})]
    try:
        wait_healthy(f"http://127.0.0.1:{P1}")
        wait_healthy(f"http://127.0.0.1:{P2}")
        Jf, gf = url_pair(f"http://127.0.0.1:{P1}", f"http://127.0.0.1:{P1}")
        _, gc = url_pair(f"http://127.0.0.1:{P1}", f"http://127.0.0.1:{P2}")
        run_subject("mismatch-2d", Jf, gc, [math.log(0.05)], out)
        run_subject("near-stationary-2d", Jf, gf, [math.log(0.02)], out)
    finally:
        for p in procs:
            os.killpg(os.getpgid(p.pid), signal.SIGTERM)
        time.sleep(0.8)

    # ---- the transparent noise fixture (local callables; a check of this script, not a result)
    b = np.linspace(1, 2, 8)

    def J_fix(x):
        return 0.5 * float(x @ x) + 1e-12 * math.sin(1e7 * float(x @ b))

    def g_fix(x):
        return np.asarray(x, dtype=np.float64)
    run_subject("noise-fixture", J_fix, g_fix, np.full(8, 0.3), out)

    # ---- determinism: repeat the first served subject and compare exactly
    procs = [start(ROOT / "submission/t1_objective/tesseract_api.py", P1, {})]
    try:
        wait_healthy(f"http://127.0.0.1:{P1}")
        J1, g_self = url_pair(f"http://127.0.0.1:{P1}", f"http://127.0.0.1:{P1}")
        rep: dict = {}
        run_subject("correct-1d", J1, g_self, m0_1d, rep)
        out["determinism_rerun_identical"] = all(
            isinstance(rep[k], dict) and isinstance(out.get(k), dict)
            and rep[k].get("R") == out[k].get("R")
            and rep[k].get("verdict") == out[k].get("verdict")
            for k in rep if "::" in k and isinstance(rep[k], dict) and "R" in rep[k])
    finally:
        for p in procs:
            os.killpg(os.getpgid(p.pid), signal.SIGTERM)
        time.sleep(0.8)

    out["frozen"] = {"h0": H0, "halvings": N_HALVINGS, "pass_min": PASS_MIN,
                     "fail_max": FAIL_MAX, "plateau_ratio": PLATEAU_RATIO,
                     "floor_factor": FLOOR_FACTOR, "cost_cap": COST_CAP}
    out["environment"] = {
        "commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                 capture_output=True, text=True).stdout.strip(),
        "numpy": np.__version__, "python": sys.version.split()[0]}
    def _np(o):
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.integer):
            return int(o)
        raise TypeError(str(type(o)))
    (RESULTS / "taylor_remainder.json").write_text(
        json.dumps(out, indent=1, default=_np) + "\n")
    print("subject::direction            verdict        fitted   usable  applies")
    for k, v in out.items():
        if "::" in k and isinstance(v, dict) and "verdict" in v:
            f = v.get("fitted_order")
            print(f"  {k:<28s}{v['verdict']:<15s}"
                  f"{f if f is None else round(f, 3)!s:<9s}"
                  f"{v.get('n_usable', '-'):<8}{v.get('objective_applies', '-')}")
    print(f"determinism rerun identical: {out['determinism_rerun_identical']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
