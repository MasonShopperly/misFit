# SPDX-License-Identifier: Apache-2.0
"""Bounded-recovery and unlatching state machine.

The gated design latched: once escalated, a finite-difference gradient on every accepted step
forever -- median 45.5 purchases per run, 74.6 % of gated cost. This module makes replacement a
bounded recovery action instead, with an explicit, logged state machine.

    SUPPLIED  --(futility certificate)-->           REPLACEMENT
    REPLACEMENT --(readmission: r_hat >= eta_2 on N_READ consecutive probes
                   AND last N_READ ratio tests all rho >= eta_1,
                   AND dwell >= MIN_DWELL)-->        SUPPLIED

The purchase cap is enforced HERE and only here. `request_purchase` is the single door: it either
returns an authorisation or refuses, and the caller cannot obtain a replacement gradient by any
other route. Exceeding K is therefore impossible rather than merely unlikely -- that is a design
requirement, not a comment.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

from .config import (
    MODE_REPLACEMENT, MODE_SUPPLIED, RC_CAP, RC_ENTER, RC_OSCILLATION, RC_READMIT,
    RECOVERY, RecoveryConfig, TR, TRConfig,
)


class PurchaseCapExhausted(Exception):
    """Raised when a purchase is requested with none remaining.

    Deliberately an exception rather than a return code: the design requires a LOUD,
    deterministic terminal state, never a silent continue. A caller that forgets to check cannot
    proceed.
    """


@dataclass
class Transition:
    k: int
    frm: str
    to: str
    reason_code: str
    purchases_used_after: int


@dataclass
class RecoveryState:
    """Owns mode, purchase budget, dwell, hysteresis counters and the transition log."""

    cfg: RecoveryConfig = RECOVERY
    tr: TRConfig = TR

    mode: str = MODE_SUPPLIED
    epoch: int = 0
    purchases_used: int = 0
    n_transitions: int = 0
    latched: bool = False                 # set when the transition cap is hit
    dwell: int = 0                        # iterations spent in the current mode

    consec_readmissible: int = 0          # consecutive probes with r_hat >= eta_2
    consec_rho_ok: int = 0                # consecutive ratio tests with rho >= eta_1

    transitions: list = field(default_factory=list)
    events: list = field(default_factory=list)

    # ------------------------------------------------------------------ purchase budget
    @property
    def purchases_remaining(self) -> float:
        return self.cfg.k_cap - self.purchases_used

    def can_purchase(self) -> bool:
        return self.purchases_used < self.cfg.k_cap

    def request_purchase(self, k: int) -> int:
        """THE ONLY route to a replacement gradient. Returns the 1-based purchase index.

        Raises PurchaseCapExhausted if none remain. The caller must convert that into the terminal
        status `purchase_cap_exhausted`; it must never be swallowed.
        """
        if not self.can_purchase():
            self.events.append(f"{RC_CAP}@k={k}")
            raise PurchaseCapExhausted(
                f"purchase requested at k={k} with {self.purchases_used}/{self.cfg.k_cap} used"
            )
        self.purchases_used += 1
        return self.purchases_used

    # ------------------------------------------------------------------ transitions
    def _transition(self, k: int, to: str, reason_code: str) -> None:
        frm = self.mode
        self.mode = to
        self.epoch += 1
        self.dwell = 0
        self.consec_readmissible = 0
        self.consec_rho_ok = 0
        self.n_transitions += 1
        self.transitions.append(
            Transition(k=k, frm=frm, to=to, reason_code=reason_code,
                       purchases_used_after=self.purchases_used)
        )
        self.events.append(f"{reason_code}@k={k}")
        # Transition cap: on EXCEEDING T_max, latch to REPLACEMENT and record it.
        if self.n_transitions > self.cfg.t_max and not self.latched:
            self.latched = True
            self.events.append(f"{RC_OSCILLATION}@k={k}")
            if self.mode != MODE_REPLACEMENT:
                frm2 = self.mode
                self.mode = MODE_REPLACEMENT
                self.epoch += 1
                self.dwell = 0
                self.transitions.append(
                    Transition(k=k, frm=frm2, to=MODE_REPLACEMENT,
                               reason_code=RC_OSCILLATION,
                               purchases_used_after=self.purchases_used)
                )

    def enter_replacement(self, k: int) -> None:
        """Called by the optimizer AFTER a successful `request_purchase`."""
        self._transition(k, MODE_REPLACEMENT, RC_ENTER)

    def readmit(self, k: int) -> None:
        self._transition(k, MODE_SUPPLIED, RC_READMIT)

    # ------------------------------------------------------------------ per-iteration bookkeeping
    def tick(self) -> None:
        """One iteration elapsed in the current mode."""
        self.dwell += 1

    def observe_probe(self, readmissible: bool) -> None:
        self.consec_readmissible = self.consec_readmissible + 1 if readmissible else 0

    def observe_rho(self, rho: Optional[float]) -> None:
        if rho is None:
            return
        self.consec_rho_ok = self.consec_rho_ok + 1 if rho >= self.tr.eta_1 else 0

    def readmission_due(self) -> bool:
        """The frozen readmission condition: r_hat >= eta_2 on N_READ consecutive probes, the last
        N_READ ratio tests all gave rho >= eta_1, and minimum dwell is satisfied. Latched runs
        never readmit."""
        return (
            self.mode == MODE_REPLACEMENT
            and not self.latched
            and self.dwell >= self.cfg.min_dwell
            and self.consec_readmissible >= self.cfg.n_read
            and self.consec_rho_ok >= self.cfg.n_read
        )

    def may_leave_supplied(self) -> bool:
        """Minimum dwell also gates the SUPPLIED -> REPLACEMENT direction.

        Without this the machine could re-enter recovery on the iteration after readmitting, which
        is exactly the oscillation the dwell rule exists to prevent. The very first entry is exempt
        (no prior transition to dwell after).
        """
        return self.n_transitions == 0 or self.dwell >= self.cfg.min_dwell

    def snapshot(self) -> dict:
        return {
            "mode": self.mode, "epoch": self.epoch, "purchases_used": self.purchases_used,
            "purchases_remaining": (None if math.isinf(self.cfg.k_cap)
                                    else int(self.purchases_remaining)),
            "n_transitions": self.n_transitions, "latched": self.latched, "dwell": self.dwell,
            "consec_readmissible": self.consec_readmissible, "consec_rho_ok": self.consec_rho_ok,
        }
