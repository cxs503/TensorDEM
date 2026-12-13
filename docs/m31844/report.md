# m31844 — DEM-BORN-HUANG-NONAFFINE-2D: 2-D square-lattice Born-Huang non-affine correction vs closed form

**Verdict: PASS.** The periodic k = 0 Born-Huang engine of
`src/tensordem/born_huang.py` was extended to the 2-D square lattice (one atom
per primitive cell, 8-neighbour central-force network). The one-atom-basis
Bravais lattice is force-balanced in the affine state (`f = 0` exactly by
inversion symmetry), so the non-affine correction is **identically zero** and
the relaxed (Born-Huang) constants equal the affine (Cauchy-Born) ones, which
match the closed form `C11 = C22 = k_a + k_d`, `C12 = C66 = k_d` to machine
precision.

## Deliverables

| path | what |
|---|---|
| `src/tensordem/born_huang.py` | 2-D extension: `dim` parameter on `bonded_lattice_analysis`/`_hessian`, `STRAIN_MODES_2D`, `square_lattice_bonds`, `square_lattice_closed_form` (backward compatible, dim defaults to 3) |
| `benchmarks/dem-born-huang-nonaffine/case.json` | case spec (code DEM-BORN-HUANG-NONAFFINE-2D) |
| `benchmarks/dem-born-huang-nonaffine/run.py` | benchmark runner (4 reference routes + solver + convergence) |
| `benchmarks/dem-born-huang-nonaffine/2d_lattice_validation.json` | **target artifact**: results, zero hand-copy |
| `benchmarks/dem-born-huang-nonaffine/make_figures.py` | figure generator (3 PNGs) |
| `benchmarks/dem-born-huang-nonaffine/post_report.py` | report poster (report id 31648) |
| `tests/test_2d_born_huang_square_lattice.py` | regression test (7 tests) |

## Quantitative criteria

1. **c11/c12/c66 vs closed form <= 2%**: PASS — rel. diff 0.0 / 0.0 / 4.4e-16
   (machine precision, far inside the 2% gate).
2. **Reference values four-way independent recalculation**: PASS — four routes
   (closed form / Cauchy-Born sum / energy minimisation / unit-cell linear
   algebra) agree to max 3.3e-11.
3. **Convergence order >= 1.8**: PASS — finite-difference convergence of C11
   (central 2nd differences of the exact affine strain energy) gives log-log
   slope 1.94; supercell-size invariance spread 0.0.

## Verification

- `python -m pytest tests/test_2d_born_huang_square_lattice.py tests/test_dem3d_born_huang.py tests/test_bench_dem_born_huang_nonaffine.py -q`
  → **23 passed** (7 new + 16 pre-existing, all green).
- `PYTHONPATH=src python benchmarks/dem-born-huang-nonaffine/run.py`
  → exit 0, verdict PASS, results written to
  `benchmarks/dem-born-huang-nonaffine/2d_lattice_validation.json`.
- Report POSTed to `/tensor/reports` (id 31648), six elements + per-item
  error judgment, all three constants explicitly < 3%.

## Notes / limitations

- The 2-D square lattice with a **one-atom basis** has a vanishing non-affine
  correction by construction. A genuine non-affine correction requires a
  multi-atom basis with inequivalent bonding — the 1-D diatomic chain (ratio
  8/9) is the existing negative control; a 2-D two-atom-basis lattice is the
  natural next step.
- The finite-difference route C is O(h^2) accurate only for h near the float64
  floor (h ~ 1e-5); at h = 1e-6 the cancellation error in `|r'|-|r|` starts to
  dominate. The registered h = 1e-5 is the sweet spot.
