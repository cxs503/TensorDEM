# DEM-BORN-HUANG-NONAFFINE — Born-Huang Non-Affine Correction: 1-D Diatomic Chain vs Closed Form

**Verdict: PASS** (m31401, round 3; re-verified from m31375 round 1 / m31383 round 2 / m31392 round 3). The periodic k = 0 Born-Huang engine of
`src/tensordem/born_huang.py` reproduces the closed form of the 1-D diatomic
chain to machine precision (rel diff 0.0 on all three registered quantities),
far inside the conservative 1 % gate on `ratio_relaxed_to_affine`.

## Physics

A 1-D diatomic chain (two atoms per primitive cell, bond length `L`,
inequivalent bond stiffnesses `k1 != k2`) is the smallest lattice with a
genuine non-affine response. Under unit axial strain:

| quantity | closed form | value (k1=2, k2=1, L=1) |
|---|---|---|
| `c11_affine` (Cauchy-Born) | `(k1+k2)/(2L)` (arithmetic mean) | 1.5 |
| `c11_relaxed` (Born-Huang) | `2 k1 k2/((k1+k2) L)` (harmonic mean) | 4/3 |
| `ratio_relaxed_to_affine` | `4 k1 k2/(k1+k2)^2` | 8/9 |

The ratio is strictly below one unless `k1 = k2` (Born & Huang, *Dynamical
Theory of Crystal Lattices*, 1954). The internal strain per unit strain is
`L (k1-k2)/(2(k1+k2))` = 1/6 for the registered parameters.

## Protocol (m29833 paradigm)

1. **Reference first, four independent routes** (all independent of the
   sparse Hessian engine): (A) the registered locator
   `diatomic_chain_closed_form`; (B) direct numeric evaluation of the spec
   formula; (C) `scipy.optimize.minimize_scalar` over the internal coordinate
   of the per-cell energy `0.5 k1 (L eps - 2u)^2 + 0.5 k2 (L eps + 2u)^2`,
   relaxed constant read from the curvature of the minimum-energy curve;
   (D) hand-assembled 2x2 unit-cell Hessian with the minimum-norm solution
   `u* = pinv(K) f` and `Phi_relaxed = Phi_affine - 0.5 f.u*`. All four agree
   to 1.5e-16 before the solver is admitted.
2. **Solver under test**: `bonded_lattice_analysis` on `diatomic_chain_bonds`
   (6 atoms, 6 bonds, 3 cells, volume 6).
3. **Gate**: registered `rel_tol = 0.01` on the ratio; the two constants are
   additionally checked against their closed forms.

## Reproduce

```
PYTHONPATH=src python benchmarks/DEM-BORN-HUANG-NONAFFINE/run.py \
    --out artifacts/DEM-BORN-HUANG-NONAFFINE/results.json
```

Exit code 0 = PASS. `results.json` is the zero-hand-copy source of every
number in the report; `verdict.json` is rewritten by the driver on each run.

## Convergence / sensitivity (from results.json)

* **Cell-count invariance**: ratio = 0.8888888888888888 for cells = 3, 4, 5, 6
  (max spread 2e-16) — the answer is a bulk property, not a finite-cell
  artifact.
* **Stiffness-ratio invariance**: for (k1,k2) = (2,1), (1,2), (5,0.2), (1,4)
  the measured ratio matches `4 k1 k2/(k1+k2)^2` to <= 2e-16, including the
  extreme pair (5, 0.2) where the ratio drops to 0.1479.
* **3-D embedding**: adding inert transverse same-species springs
  (`transverse_stiffness = 0.7`) leaves the axial ratio unchanged
  (0.8888888888888888) — the internal-strain answer is a property of the
  axial bond pair alone.

## Root cause of the previous round (m31372)

The previous round ended `no_progress` (8 tool calls, no finish): the
benchmark case directory was never created or run. The solver itself was
already correct — 12/12 tests in `tests/test_dem3d_born_huang.py` pass on the
merged branch, and this round's four-route cross-check confirms the engine to
1.5e-16. The fix of this round is the case implementation (this directory)
plus the regression test `tests/test_bench_dem_born_huang_nonaffine.py`
(fails pre-fix: driver test errors on the missing case; passes post-fix:
4/4). No reference value was modified and no tolerance was loosened.
