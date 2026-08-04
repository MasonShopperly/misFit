# SPDX-License-Identifier: Apache-2.0
"""Cost ledger.

Every cost category is counted from an explicit increment at the call site. No category is inferred
from log length: an earlier round-trip counter that was derived rather than counted undercounted by
1,314, which is why the increments are where the calls are.

The closure identity must hold exactly on every run:

    n_apply_objective = 2 + n_accept + n_reject_ratio + c * n_purchases
    n_grad_supplied   = 1 + n_accept_supplied
    n_apply_verifier  = 2 * n_verifier_checks
    cost_objective_equivalent = n_apply_objective + n_apply_verifier + n_grad_supplied

`check_closure` returns the discrepancies rather than asserting, so the analyzer can report a
failure as a coverage failure instead of crashing mid-matrix.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class CostLedger:
    """Independently incremented counters. `c` is the per-purchase apply cost (16 or 9)."""

    c_purchase: int

    # --- directly counted at each call site
    n_apply_objective: int = 0        # every objective evaluation made by the driver
    n_apply_verifier: int = 0         # objective evaluations made BY the verifier process
    n_grad_supplied: int = 0          # derivative-endpoint calls across the boundary
    n_verifier_checks: int = 0        # probes
    n_purchases: int = 0              # replacement-gradient computations
    n_http_calls: int = 0             # every HTTP round trip, incl. verifier-side applies

    # --- structural counters used by the closure identity
    n_accept: int = 0
    n_reject_ratio: int = 0
    n_accept_supplied: int = 0
    n_accept_replacement: int = 0
    n_state_transitions: int = 0

    wall_s: float = 0.0
    _breakdown: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ explicit increments
    def objective_apply(self, n: int = 1, tag: str = "other") -> None:
        self.n_apply_objective += n
        self.n_http_calls += n
        self._breakdown[tag] = self._breakdown.get(tag, 0) + n

    def supplied_gradient(self) -> None:
        self.n_grad_supplied += 1
        self.n_http_calls += 1

    def verifier_probe(self, n_apply_inside: int = 2) -> None:
        """One probe. The verifier's own applies are HTTP calls from a separate process, and are
        counted here because a derived counter is exactly what missed them before."""
        self.n_verifier_checks += 1
        self.n_apply_verifier += n_apply_inside
        self.n_http_calls += 1 + n_apply_inside

    def purchase(self) -> None:
        """One replacement gradient = c objective applies, counted through the objective path."""
        self.n_purchases += 1
        self.objective_apply(self.c_purchase, tag="purchase_fd")

    # ------------------------------------------------------------------ closure
    @property
    def cost_objective_equivalent(self) -> int:
        return self.n_apply_objective + self.n_apply_verifier + self.n_grad_supplied

    def expected_apply_objective(self) -> int:
        return 2 + self.n_accept + self.n_reject_ratio + self.c_purchase * self.n_purchases

    def expected_grad_supplied(self) -> int:
        return 1 + self.n_accept_supplied

    def expected_apply_verifier(self) -> int:
        return 2 * self.n_verifier_checks

    def check_closure(self) -> list[str]:
        """Return a list of discrepancy strings; empty means the identity closes exactly."""
        out: list[str] = []
        if self.n_apply_objective != self.expected_apply_objective():
            out.append(
                f"n_apply_objective={self.n_apply_objective} != "
                f"2 + {self.n_accept} + {self.n_reject_ratio} + {self.c_purchase}*"
                f"{self.n_purchases} = {self.expected_apply_objective()}"
            )
        if self.n_grad_supplied != self.expected_grad_supplied():
            out.append(
                f"n_grad_supplied={self.n_grad_supplied} != 1 + {self.n_accept_supplied} "
                f"= {self.expected_grad_supplied()}"
            )
        if self.n_apply_verifier != self.expected_apply_verifier():
            out.append(
                f"n_apply_verifier={self.n_apply_verifier} != 2*{self.n_verifier_checks} "
                f"= {self.expected_apply_verifier()}"
            )
        if self.n_accept != self.n_accept_supplied + self.n_accept_replacement:
            out.append(
                f"n_accept={self.n_accept} != supplied {self.n_accept_supplied} + replacement "
                f"{self.n_accept_replacement}"
            )
        return out

    def as_dict(self) -> dict:
        return {
            "c_purchase": self.c_purchase,
            "n_apply_objective": self.n_apply_objective,
            "n_apply_verifier": self.n_apply_verifier,
            "n_grad_supplied": self.n_grad_supplied,
            "n_verifier_checks": self.n_verifier_checks,
            "n_purchases": self.n_purchases,
            "n_http_calls": self.n_http_calls,
            "n_accept": self.n_accept,
            "n_reject_ratio": self.n_reject_ratio,
            "n_accept_supplied": self.n_accept_supplied,
            "n_accept_replacement": self.n_accept_replacement,
            "n_state_transitions": self.n_state_transitions,
            "cost_objective_equivalent": self.cost_objective_equivalent,
            "wall_s": round(self.wall_s, 4),
            "apply_breakdown": dict(self._breakdown),
            "closure_ok": not self.check_closure(),
            "closure_discrepancies": self.check_closure(),
        }
