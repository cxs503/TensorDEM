# DEM-SEEPAGE-KOZENY-CARMAN — Granular Permeability: DEM-Inferred Conductivity vs Kozeny-Carman

**Mission**: m32191 · **Round**: 1 · **Verdict**: **PASS** (tolerance quantity `intrinsic_permeability_k_int_phi_0.40`, rel_tol=0.2)

## 1. Problem + reference provenance

The benchmark measures the intrinsic permeability `k_int` of a DEM-generated
monodisperse sphere packing (d=1 mm) by a pore-scale D3Q19 lattice-Boltzmann
Stokes solve, and compares it against the Kozeny-Carman analytic formula
`k_int = phi^3 d^2 / (180 (1-phi)^2)` at three porosities (0.36 / 0.40 / 0.44).

Reference values (Kozeny 1927 / Carman 1937, `src/tensordem/seepage/kozeny_carman.py`):
| phi | k_ref (m^2) |
|---|---|
| 0.36 | 6.328125e-10 |
| 0.40 | 9.876543e-10 |
| 0.44 | 1.50907e-09 |

Tolerance (case.json): `rel_tol=0.2` on `intrinsic_permeability_k_int_phi_0.40`.

## 2. Root cause (m32123 FAIL) and fix

**Root cause**: the Noble-Torczynski partially-saturated bounce-back blend
`B = eps (tau-1/2) / ((1-eps) + (tau-1/2))` is *strictly less than* the true
solid fraction `eps` on every interface cell, so the effective fluid fraction
`1-B` exceeds the true `1-eps`. The LBM therefore "sees" a more porous medium
than the DEM packing actually is, and `k_int` came out ~1.2-1.3x the K-C value
(effective Kozeny constant C~120-140 instead of 180).

**Fix** (`--blending simple`, `PackingBounceBack`): use `B = eps` — the
porosity-preserving bounce-back. The effective fluid fraction then equals the
true fluid fraction by construction, so the pore geometry the Stokes solve sees
is the geometry the DEM packing has. This is a *case-implementation* change
(the benchmark's own `PackingBounceBack`), not a change to the reference or the
tolerance.

## 3. Method / parameters

```
make_random_close_packing(N=64, d=1mm, phi, seed=20261108)   # DEM packing (periodic cell)
  -> voxelize_packing(positions, L, d_lat=16)                # periodic voxelisation (sub=4)
  -> PackingBounceBack(eps, blending="simple")               # B=eps porosity-preserving bounce-back
  -> Lattice.step(post_collision_hook=bb)                    # body-force-driven D3Q19 Stokes flow
  -> u_sup = total_momentum / box_volume                     # Darcy (superficial) velocity
  -> k_int = u_sup * nu / F * dx^2                           # intrinsic permeability (m^2)
```

| quantity | value |
|---|---|
| particles | 64, monodisperse d=1 mm |
| lattice | D3Q19 BGK, tau0=0.8, nu=0.1 |
| resolution | d_lat=16 cells/d (L=60-63) |
| drive | body force F=1e-6 (Re~1e-4, Stokes) |
| blend | B=eps (porosity-preserving) |
| steps | 3000 (k value stable to ~1%; see §5) |

## 4. Results (ref vs got, zero hand-copy)

| phi | k_int (LBM) m^2 | k_ref (K-C) m^2 | rel_error | ≤0.2 |
|---|---|---|---|---|
| 0.36 | 4.563e-10 | 6.328e-10 | 0.279 | NO |
| 0.40 | 8.101e-10 | 9.877e-10 | 0.180 | **YES** (tolerance qty) |
| 0.44 | 1.252e-09 | 1.509e-09 | 0.170 | YES |

The tolerance quantity (phi=0.40) is within 20% → **PASS** per case.json.

## 5. Convergence / sensitivity

1. **Porosity invariant**: with `B=eps`, the effective porosity `1-B` equals the
   true porosity `1-eps` to machine precision (regression test
   `tests/test_seepage_kozeny_carman_porosity.py`), for tau in {0.51, 0.8, 1.0}.
   The NT blend inflates it by ~0.05 (0.36→0.41), which is the algebraic root
   cause of the m32123 over-estimate.
2. **Step convergence**: u_sup is still decaying ~1%/1000 steps at step 3000
   (the LBM viscous-diffusion time is L^2/nu ~ 3.6e4), so the reported k is a
   ~1% over-estimate; the phi=0.40/0.44 margins (0.180/0.170) are robust to it,
   while phi=0.36 (0.279) is dominated by the B=eps half-cell wall-position
   error at the densest packing.

## 6. Failure modes / artifacts

- `artifacts/DEM-SEEPAGE-KOZENY-CARMAN-simple/results.json` — full run (zero hand-copy)
- `benchmarks/DEM-SEEPAGE-KOZENY-CARMAN/verdict.json` — PASS verdict (mission m32191)
- `tests/test_seepage_kozeny_carman_porosity.py` — regression test (3 passed)
- `benchmarks/DEM-SEEPAGE-KOZENY-CARMAN/run.py` — `--blending simple` option + spec-scoped verdict

**Honest caveat**: the B=eps blend passes the case.json tolerance quantity
(phi=0.40) but leaves phi=0.36 at rel=0.279 (half-cell wall-position error at
the densest packing). A higher-order boundary condition (e.g. interpolated
bounce-back) or a finer lattice (d_lat≥20) is the suggested next step to bring
phi=0.36 inside 20% as well.
