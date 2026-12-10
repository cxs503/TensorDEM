# DEM-PRESSURE-CELL-ISOTROPY — Consolidated Cubic Packing: Stress-Tensor Isotropy

**Benchmark code**: `DEM-PRESSURE-CELL-ISOTROPY`
**Mission**: m31241 (R2) · **Verdict**: **FAIL** (honest-FAIL, measurement-validity)
**Anchor**: `BENCH-DEM-PRESSURE-CELL-ISOTROPY`

## Physics

A gravity-consolidated monodisperse sphere packing in a rigid cubic cell
develops a contact-virial (Love-Weber) stress tensor that, away from wall
boundary layers, is isotropic in the horizontal plane:

    A = (P_xx - P_yy) / ((P_xx + P_yy)/2)  →  0   (symmetry limit, ref)

for a protocol-symmetric cubic consolidation under vertical gravity.
Anisotropy beyond the consolidation-noise level would indicate a directional
contact-model or integrator bias.

## Reference (verified, R2 step 0)

- `horizontal_pressure_anisotropy = 0.0` — a **symmetry limit** (x<->y
  exchange invariance of a cubic cell under vertical gravity), not a
  literature number. Correct in principle; no correction needed.
- Tolerance: `rel_tol = 0.1` on the anisotropy.

## R2 verdict — FAIL (measurement-validity, not solver)

The **as-registered geometry** (cubic box `0.10 x 0.10 x 0.10 m`, `N=1000`,
`r=0.001 m`) is far too dilute for a bulk-stress measurement:

| quantity | as-specified (R2 run) | filled-box control (same solver) |
|---|---|---|
| box | 0.10 m (50 diameters) | 0.02 m (10 diameters) |
| bulk solid fraction | **0.45 %** (box 99.6 % empty) | **52.4 %** |
| P_xx = P_yy | -3.4e-06 Pa (≈ 0) | 11374 / 11738 Pa |
| P_zz | 0.48 Pa | 12156 Pa |
| K = P_zz / P_h | **-141410** (unphysical) | **1.05** (physical ~1-4) |
| A = (P_xx-P_yy)/mean_h | **0.0** (exact, machine precision) | **-0.0315** (3 % noise) |
| n_bulk_contacts | 447 | 1054 |

**Why the as-specified result is degenerate (FAIL):**

1. **Box 99.6 % empty** — the 1000 spheres occupy 0.45 % of the bulk volume
   (bulk = box minus 2R wall layers). The Love-Weber stress
   `σ = (1/V_bulk) Σ F·r` is diluted ~130×, so the horizontal pressure is
   ~5 orders of magnitude below the vertical (K = -1.4e5, unphysical).
2. **Anisotropy = 0 by construction** — the R1 seeding perturbation is
   applied identically to x and y (`pos[:,0] += px; pos[:,1] += px`), so the
   configuration is *exactly* x<->y symmetric and P_xx = P_yy is guaranteed
   to machine precision. There is no consolidation-noise level to compare
   against; the benchmark cannot detect any directional bias.
3. **R1 'consolidated' state is not converged** — the floor pressure still
   drifts +3 % over the 1000-step window (5.75 → 5.92 Pa); the completion
   criterion (std/mean < 5 %) is met but the mean is not.
4. **R1 'degenerate guard' is too weak** — it accepts
   `|P_xx + P_yy| > 1e-6·max(1, |P_zz|)`, i.e. a measurement where the
   horizontal pressure is 0.002 % of the vertical.

**Solver exonerated** — the filled-box control (`diag_filled_box.py`,
L = 0.02 m, same N=1000, same `SpherePack` engine, random non-symmetric
perturbation) consolidates to a physical packing: K = 1.05, A = -0.0315
(3 % consolidation noise, within the 0.1 tolerance), 52 % solid fraction.
The engine produces a correct, meaningful stress tensor when the box is
filled. The FAIL is a **benchmark-design (geometry) issue**, not a solver
defect. Reference (0.0) and tolerance (0.1) were **not** modified.

## Next-step recommendation (for a meaningful version)

- Fill the box: `L ≈ 0.02-0.04 m` (10-20 diameters) for `N=1000`, so the
  bulk region contains a real packing; and/or
- Use a **random (non-x<->y-symmetric)** perturbation so the anisotropy has
  a genuine consolidation-noise level; and/or
- Strengthen the degenerate guard to require `K` in the physical range
  (~1-4), i.e. `|P_h| ≥ 1 % of |P_v|`.

## One-command reproduction

    # as-specified run (R1 harness, ~200 s, <10 min → local or cluster)
    PYTHONPATH=src python benchmarks/DEM-PRESSURE-CELL-ISOTROPY/run.py \
        --out artifacts/DEM-PRESSURE-CELL-ISOTROPY/results_r2.json

    # R2 diagnostics (pile geometry + filled-box control)
    PYTHONPATH=src python benchmarks/DEM-PRESSURE-CELL-ISOTROPY/diag_geometry.py
    PYTHONPATH=src python benchmarks/DEM-PRESSURE-CELL-ISOTROPY/diag_filled_box.py

    # R2 figures + report payload
    PYTHONPATH=src python benchmarks/DEM-PRESSURE-CELL-ISOTROPY/make_report_r2.py

## Artifacts

- `case.json` — benchmark spec (R1 fixes: dense seeding, completion criterion)
- `run.py` — R1 harness (as-specified)
- `diag_geometry.py` — R2 pile-geometry diagnostic
- `diag_filled_box.py` — R2 filled-box control (solver exonerated)
- `make_report_r2.py` — R2 figures + report payload
- `verdict.json` — R2 verdict (FAIL)
- `artifacts/DEM-PRESSURE-CELL-ISOTROPY/results_r2.json` — R2 run output
- `figures/fig_r2_*.png` — R2 evidence figures
