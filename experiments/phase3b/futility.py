# SPDX-License-Identifier: Apache-2.0
"""The futility classifier -- a pure function of the probe record.

This is not a bound on the radius. Carter's condition is on RELATIVE gradient error, and under Cauchy decrease both the predicted
decrease (~||g||*Delta) and the error's contribution (<= ||e||*Delta) are LINEAR in Delta, so their
ratio is Delta-invariant. Shrinking the radius cannot restore a relative-accuracy condition, and
Carter says so in prose (ICASE 89-45, comment 4).

What the same probe DOES license is a futility statement. Carter ICASE 89-45 §5 gives

        lim_{Delta -> 0}  rho_k  =  <grad J, s> / <g, s>  =  dd_independent / dd_supplied

so the probe already measures the value the ratio test converges to as the radius shrinks. Define

        r_hat := dd_independent / dd_supplied

If r_hat < eta_1 then lim rho < eta_1: NO radius admits an acceptable step along this direction.
Contracting is provably futile; the GRADIENT must change instead.

The classifier is deliberately a separate, side-effect-free module (do not fold
the classifier into opaque optimizer conditionals). It decides nothing about recovery -- it only
classifies -- and the state machine in `recovery.py` decides what to do.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from .config import RC_DD_NONNEG, RC_FUTILE, TR, TRConfig


@dataclass(frozen=True)
class FutilityVerdict:
    """Result of classifying one probe record.

    `futile`      -- the certificate fired: no radius admits an acceptable step along this direction.
    `readmissible`-- r_hat >= eta_2: the supplied gradient predicts the true directional derivative
                     to within (1 - eta_2). Consumed ONLY by the readmission test in recovery.py.
    `usable`      -- the probe was well posed. When False, r_hat is None and the caller must treat
                     the iteration as un-probed rather than as passing or failing.
    """

    futile: bool
    readmissible: bool
    usable: bool
    r_hat: Optional[float]
    dd_supplied: float
    dd_independent: float
    reason_code: Optional[str]


def classify(
    dd_supplied: float, dd_independent: float, cfg: TRConfig = TR,
    probe_verdict: Optional[str] = None,
) -> FutilityVerdict:
    """Classify one probe. Pure: no I/O, no state, no radius, no gradient.

    Edge cases, all frozen :

    * `dd_supplied >= 0` -- MUST NOT happen. The optimizer requires pred > 0, and with (B + lambda I)
      positive semidefinite from the exact subproblem solve, s = -(B + lambda I)^{-1} g gives
      <g, s> < 0. If it happens anyway the invariant that guarantees it has broken, so we emit the
      loud reason code `dd_supplied_nonnegative` and mark the probe UNUSABLE. We do NOT divide, and
      we do NOT silently treat it as futile -- a broken invariant is not evidence about the gradient.
    * non-finite `dd_supplied` or `dd_independent` -- unusable, same treatment. A NaN must never
      compare its way into a certificate: in IEEE arithmetic `nan < eta_1` is False, so a naive
      implementation would silently classify a NaN probe as NOT futile. Handled explicitly.
    * `dd_independent == 0` exactly -- r_hat = 0 < eta_1, which IS futile and is correct: a true
      directional derivative of zero means no decrease is achievable along this direction at any
      radius. This is a real certificate, not an edge case to suppress.

    * `probe_verdict == "indeterminate"` -- the verifier's noise floor fired: |dd_fd| is at or below
      1e-9*|J|, so its SIGN AND MAGNITUDE ARE MEANINGLESS. r_hat would then be a ratio of noise to a
      real number, i.e. ~0, which is < eta_1 and would raise a SPURIOUS certificate and buy a
      gradient for nothing. Relative discrepancy is meaningless as
      ||grad J|| -> 0, and this is the same problem one level up. The probe is marked UNUSABLE.

      The design assumes that "a probe returning `indeterminate` never reaches this classifier as a
      usable record". That is an assertion about the SYSTEM, and it is enforced HERE -- passing the
      verdict through is the enforcement. Phase 3A observed 0 indeterminate verdicts across all
      18,394 probes, so this is expected to be inert; it is implemented so that this does not rest on luck.

    The noise-floor branch itself stays where it has always been -- inside the verifier Tesseract
    (`experiments/verifier_tesseract/tesseract_api.py`), unchanged.
    """
    if probe_verdict == "indeterminate":
        return FutilityVerdict(
            futile=False, readmissible=False, usable=False, r_hat=None,
            dd_supplied=dd_supplied, dd_independent=dd_independent,
            reason_code="probe_indeterminate",
        )

    if not math.isfinite(dd_supplied) or not math.isfinite(dd_independent):
        return FutilityVerdict(
            futile=False, readmissible=False, usable=False, r_hat=None,
            dd_supplied=dd_supplied, dd_independent=dd_independent,
            reason_code=RC_DD_NONNEG if not math.isfinite(dd_supplied) else None,
        )

    if dd_supplied >= 0.0:
        return FutilityVerdict(
            futile=False, readmissible=False, usable=False, r_hat=None,
            dd_supplied=dd_supplied, dd_independent=dd_independent,
            reason_code=RC_DD_NONNEG,
        )

    r_hat = dd_independent / dd_supplied
    if not math.isfinite(r_hat):                      # defensive; unreachable given the guards above
        return FutilityVerdict(
            futile=False, readmissible=False, usable=False, r_hat=None,
            dd_supplied=dd_supplied, dd_independent=dd_independent, reason_code=RC_DD_NONNEG,
        )

    futile = r_hat < cfg.eta_1
    return FutilityVerdict(
        futile=futile,
        readmissible=(r_hat >= cfg.eta_2),
        usable=True,
        r_hat=float(r_hat),
        dd_supplied=float(dd_supplied),
        dd_independent=float(dd_independent),
        reason_code=RC_FUTILE if futile else None,
    )
