# figures

The five published figures, what each one plots, and the record and generator behind it.

← [`docs/`](../README.md) · what the figures mean:
[`technical_writeup.md`](../../technical_writeup.md)

Each figure carries a full text description in the alt text at the place it is embedded, so a
reader who cannot see the images loses nothing by reading the document alone. This page adds what
alt text cannot reasonably carry: the exact plotted values, and the provenance of each surface.

## Provenance

| figure | record it is drawn from | generator | embedded in |
|---|---|---|---|
| [`aeroelastic_hero.png`](aeroelastic_hero.png) | [`served_optimize.json`](../../aeroelastic/served_optimize.json), [`platform_checker_ae.json`](../../aeroelastic/platform_checker_ae.json), [`native_composed_check.json`](../../aeroelastic/native_composed_check.json) | [`make_media.py`](../../scripts/make_media.py) | [README](../../README.md), [writeup §4.3](../../technical_writeup.md#43-design-consequence) |
| [`validity_regime.png`](validity_regime.png) | [`validity_regime.json`](../../aeroelastic/validity_regime.json) | [`make_media.py`](../../scripts/make_media.py) | [README](../../README.md), [writeup §4.1](../../technical_writeup.md#41-validity-boundary) |
| [`architecture.png`](architecture.png) | drawn, not measured | [`make_media.py`](../../scripts/make_media.py) | [README](../../README.md), [writeup §5](../../technical_writeup.md#5-why-tesseract) |
| [`aeroelastic_morph.gif`](aeroelastic_morph.gif) | [`served_optimize.json`](../../aeroelastic/served_optimize.json); every frame is a real coupled solve | [`make_media.py`](../../scripts/make_media.py) | [README](../../README.md) |
| [`aeroelastic_wings.png`](aeroelastic_wings.png) | [`served_optimize.json`](../../aeroelastic/served_optimize.json), [`wing_figure.json`](../../aeroelastic/wing_figure.json) | [`make_wing_figure.py`](../../aeroelastic/make_wing_figure.py) | [application result](../../results/aeroelastic_wing.md) |

## Values plotted

**`aeroelastic_hero.png`** — both wings trimmed to `C_L` = 0.5000 at 80 m/s with an identical mass
proxy of 0.4966. Built-in twist runs about +2.8° at the root to −5.7° at the tip; in flight the same
wing sits near +2.8° at the root and about −1.1° at the tip. Induced drag 0.00598 aerodynamic-only
against 0.00499 coupled; on the full objective 1.0851 against 0.9336, while the rigid model scores
its own wing 0.9345. Bottom panel, verdicts from `tesseract-runtime check-gradients`: aerodynamic
model against itself 0 of 9,000 failing, structural model against itself 0 of 5,994, the
aerodynamic gradient against the coupled aircraft 462 of 540 failing.

**`validity_regime.png`** — cosine between the aerodynamic-only and coupled gradients, two panels.
Left, against `q/q_D`: the committed optimized design runs 0.99999 at 0.047, 0.0285 at 0.747 and
−0.99679 at 0.988, changing sign between 0.747 and 0.843; a generic design of the same stiffness
runs 0.99912, 0.93810 and 0.92241 at the same three points and never changes sign. Right, walking
the design toward the coupled optimum at fixed condition: at `q/q_D` = 0.747 the cosine crosses zero
half way along and reaches −0.889; at 0.187 it dips to 0.668 and recovers.

**`architecture.png`** — design variables feed `aero.A1`, which exchanges loads and twist both ways
with `struct.S1`; the converged pair feeds the coupled objective and then the optimizer, which
proposes the next design. Off to the side in red dashes, and explicitly outside that loop, the
assembled objective is exposed as `coupled.C1` and checked once by `check-gradients` before the
optimizer starts.

**`aeroelastic_morph.gif`** — one wing becoming the other at constant trimmed lift and constant
structure: red, aerodynamic-only, induced drag 0.00598, to blue, coupled, 0.00499, with the load
moving inboard and the built-in twist deepening.

**`aeroelastic_wings.png`** — three stacked panels, red for the aerodynamic-only design and blue for
the coupled one. Lift per span at identical total lift; twist root to tip, dashed as built and solid
in flight, both at `q/q_D` 0.75; and the measured-to-claimed slope ratio along the straight path
between the two designs, which sits below the `η₁` = 0.01 threshold at all 41 sampled points and
reaches −24.4 at the left endpoint, where the aerodynamic-only design is at its own optimum and the
ratio is ill-conditioned.

## Regenerating

```bash
.venv/bin/python scripts/make_media.py             # the first four
.venv/bin/python aeroelastic/make_wing_figure.py   # aeroelastic_wings.png
```

`architecture.png` and `validity_regime.png` come back byte-identical. `aeroelastic_hero.png`,
`aeroelastic_wings.png` and `aeroelastic_morph.gif` do not, without any plotted quantity moving;
the measured pixel counts and the reason are in [`docs/reproduce.md`](../reproduce.md).
