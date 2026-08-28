# Where a locally correct derivative stops being useful, and what actually causes it

Run 2026-08-06. Record:
[`../experiments/aeroelastic_spike/validity_regime.json`](../experiments/aeroelastic_spike/validity_regime.json).
Driver: [`../experiments/aeroelastic_spike/validity_regime.py`](../experiments/aeroelastic_spike/validity_regime.py).
Descriptive — no criterion, nothing passes or fails. The two step lengths were fixed in the driver
before any row was read.

## 1. The claim this narrows is our own, again

An earlier note kept this as
a surviving result:

> **Derivative validity is a steep function of operating point.** cosine 0.99994 at `q/q_D` = 0.105,
> **0.029** at 0.747, −0.996 at 0.946.

**Every number there is correct and the attribution is wrong.** All three were measured at the
committed optimized design, which was optimized at 80 m/s — so the middle number sits at a point
where the coupled gradient is nearly zero, and the sweep cannot tell dynamic pressure apart from
proximity to the optimum. Two controls separate them, and the answer is not the one the sentence
implies.

## 2. Control one — hold the design generic, sweep the flight condition

Same stiffness as the committed design, so the same `q_D` and the same axis; zero twist, so no
optimizer ever chose it.

| | committed optimized design | **neutral design** |
|---|---|---|
| cosine at `q/q_D` = 0.047 | 0.99999 | 0.99912 |
| cosine at `q/q_D` = 0.747 | **0.0285** | **0.93810** |
| cosine at `q/q_D` = 0.988 | **−0.99679** | **0.92241** |
| sign change anywhere | between 0.747 and 0.843 | **none** |
| step along −g_rigid ever increases the coupled objective | yes, from 0.747 up | **never** |

**Dynamic pressure alone does not destroy the rigid gradient's usefulness on this wing.** Across the
entire flyable range, up to 99 % of the divergence pressure, the rigid direction at a generic design
remains a descent direction and loses only 8 % of the available first-order decrease.

That is a negative result against the project's own headline and it is the first thing on this page.

## 3. Control two — hold the flight condition, move the design

The straight line from the neutral design to the committed optimized one, at two fixed speeds.
Coupling is constant along each block.

| `t` | ‖x − x_opt‖ | cosine at `q/q_D` = 0.187 | cosine at `q/q_D` = 0.747 |
|---|---|---|---|
| 0.0 | 0.1138 | 0.98957 | 0.93810 |
| 0.2 | 0.0911 | 0.96889 | 0.85563 |
| 0.4 | 0.0683 | 0.83799 | 0.46145 |
| **0.5** | 0.0569 | 0.66759 | **−0.07321** |
| 0.6 | 0.0455 | 0.74643 | −0.56455 |
| 0.8 | 0.0228 | 0.99635 | −0.88929 |
| 1.0 | 0.0000 | 0.99978 | 0.02854 |

At the design condition the rigid gradient **stops being a descent direction halfway along the
segment**, with the flight condition held fixed. At a fifth of the divergence pressure the same walk
dips to 0.668 and recovers; it never changes sign.

## 4. It takes both, and that is the result

| | generic design | near the coupled optimum |
|---|---|---|
| **weak coupling** (`q/q_D` = 0.187) | cos 0.990 | cos 0.668 — degraded, still descent |
| **design condition** (`q/q_D` = 0.747) | cos 0.938 | cos **−0.073** — uphill |

Neither ingredient is sufficient. Strong coupling at a generic design keeps the rigid provider
useful; standing at the coupled optimum under weak coupling keeps it useful. **Together they
invert it.**

The mechanism is visible in one column of the record. At fixed lift the rigid objective contains no
dynamic pressure at all, so **‖g_rigid‖ = 3.7250 at every speed, spread exactly 0.0** — the rigid
provider returns the *same vector* for every flight condition the aircraft will ever see. Its error
is therefore a fixed quantity, while the coupled gradient shrinks as the design approaches the
coupled optimum. A fixed error dominates a shrinking signal. The place where that happens is the
last neighbourhood an optimizer visits and the only one where the design decision is actually
taken.

## 5. What this shows, and what it does not, and what it does not

**Shown.**

- On this wing and this objective, the rigid provider's advice is right early and can be exactly
  wrong late, and the transition is governed by *both* dynamic pressure and proximity to the coupled
  optimum.
- The rigid provider is insensitive to flight condition by construction, measured, spread 0.0.
- Following it from the committed design at 80 m/s **increases** the coupled objective:
  +1.116e−03 against −5.345e−04 for the coupled direction, on a step of 0.005.
- Direction and magnitude are different failures. At the design condition ‖g_r‖/‖g_c‖ is 34.7 at the
  committed design and **0.37 at the neutral one** — the 34.7 is an artifact of standing at an
  optimum and the neutral number is the one to quote.

**Not shown.**

- *"Gradient validity collapses as coupling strengthens."* Control one refutes it as stated.
- Any threshold in `q/q_D`. There is no operating-condition number at which this provider becomes
  unusable independent of where the design sits.
- Anything about other couplings, other objectives, other providers, or more than one wing. This is
  one two-parameter family, six design variables, one lifting line, one torsion beam.
- Anything from the cosine alone. It is a direction statement; §4 needed the norms and a finite step
  to say what it means.

## 6. Consequence for the verification policy

The measured policy result — that re-checking every optimizer iteration lost to a blind switch by
108 % — now has a mechanism rather than only a cost. Continuous checking is not merely expensive; it
spends its budget in the region where the approximate provider is still fine and has no way of
knowing that the interesting region is the endgame. And a check at the *operating condition* alone
would not have fired either, because at a generic design the provider passes at 99 % of divergence.

What the evidence supports is a check on the **assembled pairing at the design point being flown**,
repeated when the provider, the objective, the coupling or the operating condition materially
changes — which is what the composed-Tesseract route costs 13 objective evaluations to do, once.

---

## 7. Appended 2026-08-07 — the two factors are one ratio, and it is Carter's

A search of the earlier literature undid the reframed claim and made one correction
that simplifies §4 rather than weakening it. **The two ingredients are the numerator and the
denominator of a single quantity this project was already computing and not reporting:**

```
    e = g_cheap - g_coupled     rel = ||e|| / ||g_coupled||
    rel < 1   =>   g_cheap . g_coupled >= ||g_coupled||^2 - ||e|| ||g_coupled|| > 0
```

— two lines, and the cheap gradient is still a descent direction. That is the relative-gradient-error
condition of **Carter, *SIAM J. Numer. Anal.* 28(1):251–265 (1991)**, already in this
project's source ledger for a different purpose. Coupling grows `‖e‖`; proximity to the coupled
optimum shrinks `‖g_coupled‖`. One ratio, two ways to move it.

It predicts both controls exactly, from the committed record:

| | max relative error over the sweep | sign change |
|---|---|---|
| **generic design** | **0.7525** — never reaches 1 | **none**, and no step ever increased the objective |
| committed optimized design | 34.68 at the design condition | yes, between `q/q_D` 0.747 and 0.843 |

At the committed design the ratio first exceeds 1 at `q/q_D` = **0.4932**, well before descent is
actually lost at 0.747 — as it must, since `rel < 1` is *sufficient* and not necessary.

`sweep_speed.py:75` and `validity_regime.py` have both computed `rel_norm_diff` since they were
written. Every write-up reported the cosine instead. The cosine is the more dramatic number and the
ratio is the one with a theorem attached.

**What this result is.** The regime result is a *measurement* of where a
known sufficient condition fails on one wing, not a discovery about coupled systems. It is reported
that way from here on, with the mechanism credited: aileron reversal for the physics
(**NACA 799, 1944; NACA 1024, 1951**), the global sensitivity equations for
component-versus-system derivatives (**Sobieszczanski-Sobieski, *AIAA J.* 28(1):153–160, 1990**), and Carter for the condition itself.

## 8. Appended 2026-08-07 — the comparator study, scored properly

Accuracy against a **10.73 %** base rate flatters every predictor.
Rescored by Matthews correlation from the counts the study already stored, the negative result gets
stronger, not weaker:

| comparator | accuracy | **MCC** | precision | recall |
|---|---|---|---|---|
| dynamic-pressure ratio | 0.7785 | **0.1035** | 0.1765 | 0.2903 |
| maximum elastic twist | 0.6990 | 0.0854 | 0.1500 | 0.3871 |
| load redistribution | 0.7128 | 0.0389 | 0.1286 | 0.2903 |
| **twist cancellation ratio** | 0.3010 | **−0.2477** | 0.0524 | 0.3226 |

Four thresholds predeclared from stated physical sources, none reaching MCC 0.11 on 289 designs,
and **the one predeclared from this project's own mechanism account is anti-correlated** — worse
than chance.

§7 says why, and it is not a failure of imagination. Every one of the four is a function of
operating-point state alone, and the governing quantity has `‖g_coupled‖` in its denominator — a
design-space quantity no operating-point heuristic can see. The predictor that would work needs the
coupled gradient you were trying to avoid computing. That is the argument for a derivative-level
check at the composition boundary, and it is the one thing in this study that held up unchanged.
