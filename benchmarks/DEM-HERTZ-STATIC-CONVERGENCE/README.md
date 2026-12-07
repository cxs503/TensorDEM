# DEM-HERTZ-STATIC-CONVERGENCE

**Hertz static contact: force-displacement curve + quasi-static convergence** (benchmark
专项 · 验证 R1, mission m30630).

## What it verifies

A single elastic sphere (R = 0.01 m, E = 70 GPa, ν = 0.23) is quasi-statically loaded
against a rigid wall.  The contact follows the classical Hertz law

    F = (4/3) E* sqrt(R*) δ^(3/2),   E* = E/(1-ν²) = 7.391e10 Pa,  R* = R = 0.01 m

and the measured force-displacement curve must converge to it as the loading rate
(substep count per displacement increment) increases.

## Setup (reuses the shipped `tensordem.dem3d.IceDEM3D` engine)

- 2×2×2 lattice, `contact_model="hertz"`; particle 0 = the free sphere, all bonds
  disabled, the 7 other lattice particles parked at rest (no bonds/contacts/forces).
- **Bottom platen** = the rigid wall (Hertz contact, R* = R, E* = E/(1-ν²)).
- **Spherical tool** = the loading device, pressed into the sphere (R* = R convention).
- Loading: tool displaced by s = 2·δ_max in `N_INC = 100` small increments, each applied
  over `substeps ∈ {1, 10, 100}` DEM steps (tool position exactly prescribed per step).
  In quasi-static equilibrium the sphere is compressed symmetrically (tool overlap =
  wall overlap = δ), so the wall reaction is the sphere-vs-wall Hertz force F(δ).

## Results (converged run, substeps = 100)

| point | δ (m) | F_ref (N) | F_got (N) | rel_err |
|---|---|---|---|---|
| 1 | 2.041e-5 | 908.546 | 903.180 | 0.59% |
| 2 | 4.082e-5 | 2569.756 | 2529.762 | 1.56% |
| 3 | 6.122e-5 | 4720.942 | 4729.277 | 0.18% |
| 4 | 8.163e-5 | 7268.366 | 7293.340 | 0.34% |
| 5 | 1.020e-4 | 10157.851 | 10079.108 | 0.78% |

Max error 1.56% ≤ 2% rel_tol → **PASS**.  Convergence: max error decreases
monotonically 99.4% → 37.9% → 1.56% as substeps 1 → 10 → 100.

## Files

- `case.json` — machine-registered case spec (params / ref / tolerance).
- `run.py` — one-click reproducible run (`--out` writes results.json).
- `results.json` — full results (zero hand-copy; all numbers from the run).
- `verdict.json` — machine-registered verdict record (PASS).
- `gen_figures.py` — report figures (F-δ curve + convergence).

## Reproduce

    PYTHONPATH=src python benchmarks/DEM-HERTZ-STATIC-CONVERGENCE/run.py
