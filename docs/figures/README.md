# Public visuals — text-only equivalents

Every figure below is rendered from committed evidence by
[`scripts/make_media.py`](../../scripts/make_media.py) and bound to its claims in
the generator itself. This page is the text-only equivalent: a
reader who cannot see the images, or who is on a connection that will not load them, loses nothing
that carries a claim.

Regenerate everything, and prove it is byte-identical:

```bash
.venv/bin/python scripts/make_media.py            # render
.venv/bin/python scripts/make_media.py --check    # re-render, require identical bytes
.venv/bin/python scripts/make_media.py --check    # re-render every figure and compare
```

## The wing, in words

Two wings are compared. Both are trimmed to exactly the same lift, `C_L` = 0.5000 at 80 m/s, and
both end with an identical structural mass proxy of 0.4966. The only difference is which gradient
drove the optimizer that produced them.

**What the air does to the wing.** The wing is built with twist that falls from about +2.8° at the
root to −5.7° at the tip. In flight the air twists it back: the shape it actually flies at stays
near +2.8° at the root and only reaches about −1.1° at the tip. The gap between the two is the
elastic twist, and it is comparable in size to the twist the designer built in — which is why a
model that ignores it is describing a different aircraft.

**Where the load lands.** At identical total lift, the wing designed with only the aerodynamic
simulator carries its load further outboard; the wing designed with both carries more inboard and
sheds load at the tip.

**What it costs.** Induced drag is 0.00598 for the aerodynamic-only design against 0.00499 for the
coupled one — **19.9 % more**, at the same lift and the same structure. On the full coupled
objective the aerodynamic-only design scores 1.0851 against 0.9336, **16.2 % worse**. Its own rigid
model scores that same wing 0.9345, which is effectively a tie: the failure is invisible from
inside the component that caused it.

**Why nothing local catches it.** Every verdict in the bottom panel comes from
`tesseract-runtime check-gradients`. The aerodynamic model checked against itself passes, 0 of 9,000
checks failing. The structure model checked against itself passes, 0 of 5,994. The aerodynamic
model's gradient checked against the *coupled* aircraft fails, 462 of 540. Both components are
correct; only the pairing is wrong, and no component-local check can see that.

## The architecture, in words

Design variables — spanwise twist and stiffness — feed `aero.A1`, a lifting-line aerodynamic
Tesseract differentiated by JAX autodiff. `aero.A1` and `struct.S1`, a torsion-beam Tesseract whose
adjoint was derived by hand in NumPy, exchange loads in one direction and twist in the other, and
iterate until they agree. The converged pair feeds a coupled objective — drag plus structural mass
at fixed trimmed lift — which feeds an optimizer, which proposes the next wing.

The qualification sits **off to the side of that loop**, not inside it. The assembled objective is
exposed as a third Tesseract, `coupled.C1`, and `tesseract-runtime check-gradients` is pointed at it
once, before the optimizer's first step, to decide which gradient provider may be used.

The narrow-screen version of the same diagram reads top to bottom, which is the direction a phone
scrolls, so the ordering carries the argument: the check is drawn first and labelled *runs once*,
its accepted branch is what lets the optimizer start, and the physics loop below it is labelled
*every iteration*. It names the checking step, `coupled.C1 + check-gradients`, as the desktop
diagram does, but carries no endpoint names and no call counts — at 360 px
each of those costs a line the load-bearing logic needs, and every one of them is stated here and
in the desktop diagram instead.

## Surfaces

| file | size | where it is used |
|---|---|---|
| `aeroelastic_hero.png` | 1352×962 | README, technical writeup, result report |
| `aeroelastic_hero_mobile.png` | 360×620 | README on a phone |
| `architecture.svg` | vector | README, technical writeup |
| `architecture.png` | 1590×960 | fallback where SVG is unwelcome |
| `architecture_mobile.png` | 360×900 | README on a phone |
| `aeroelastic_morph.gif` | 720×360 | README, the one moving surface |

Per-surface alt text is carried inline by each document that embeds a figure, so every surface
carries a description wherever it appears.
