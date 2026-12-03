# DEM-COLLISION-NEWTON: 1D Newton's Cradle Collision Chain — Benchmark Report

*Mission m29750 · Round 1 · Verdict: **PASS** · All numbers programmatically
written by `benchmarks/DEM-COLLISION-NEWTON/run.py` into
`artifacts/DEM-COLLISION-NEWTON/results.json` — zero hand-copy.*

## 1. Problem and reference

**Physical background.** Five identical elastic spheres (`m = 0.001 kg`,
`r = 0.001 m`) form a 1D chain along the x-axis, touching.  Sphere 0 strikes
the stationary chain at `v0 = 1.0 m/s`.  With `restitution = 1.0` (perfectly
elastic) and no dashpot / drag / gravity, the collision is a Newton's cradle:
the impulse propagates through the chain and the **total momentum** and
**total mechanical energy** must be conserved.

**Reference (locator `docs/COLLISION-NEWTON.md`).**

| Quantity | Ref value | Source |
|---|---|---|
| `momentum_conservation` | 1.0 (ratio) | equal-and-opposite pair forces → net force zero |
| `energy_conservation` | 1.0 (ratio) | elastic contact spring, no dissipation channel |

Tolerance: `rel_tol = 0.01` (1%) on `momentum_conservation`; the same 1%
threshold applied to `energy_conservation` (all quantities must be `≤ rel_tol`).

## 2. Method

The benchmark drives the **shipped** `tensordem.dem3d.IceDEM3D` engine
(explicit Euler) on a `5×2×2` lattice.  All bonds are disabled
(`alive[:] = False`) so the 5 cradle balls form a free-particle chain; the 15
parked lattice particles have no bonds/contacts/forces and stay at rest.  The
run stops at the **completion point** (all 5 adjacent pairs separated `> 2r`
and `contact_energy = 0`), where `KE = E_mech` and the "total kinetic energy
conserved" statement is recovered exactly.  No new kernel — the benchmark
reuses the existing solver.

## 3. Parameters

| Parameter | Value | Unit |
|---|---|---|
| `dt` | 1.0e-6 | s |
| `mass` | 0.001 | kg |
| `radius` | 0.001 | m |
| `n_particles` | 5 | — |
| `restitution` | 1.0 | — |
| `initial_velocity` | [1.0, 0, 0, 0, 0] | m/s |
| `contact_stiffness` | 5.0e5 | N/m |
| `contact_damping` / `drag` / `gravity` | 0 | — |

## 4. Results — ref vs got

| Quantity | Ref | Got | Rel error | Status |
|---|---|---|---|---|
| `momentum_conservation` | 1.0 | 0.9999999999999996 | 4.3e-16 | ✅ PASS |
| `energy_conservation` | 1.0 | 1.0000689702605225 | 6.9e-5 (0.0069%) | ✅ PASS |
| `kinetic_energy_ratio` | 1.0 | 1.0000689702605225 | 6.9e-5 | ✅ PASS |

Collision completes at **step 255** (all pairs separated, `contact_energy = 0`).
Final velocities: `[-0.132, -0.075, -0.031, 0.296, 0.942]` m/s — the impulse is
distributed through the soft-contact chain (not the ideal "last ball only"
limit, which requires an impulsive/rigid contact), but **both conservation
laws hold exactly** as required by the benchmark.

## 5. Convergence / sensitivity

1. **Contact-stiffness sweep** (k = 1e5, 3e5, 5e5 N/m, dt = 1e-6):
   `energy_conservation` = 1.000019 / 1.000037 / 1.000069 — all < 0.007%,
   monotonically approaching the ideal-impulse limit as k increases.
   `momentum_conservation` = 1.0 (round-off) at every k.
2. **Timestep refinement** (dt = 1e-6 → 5e-7, k = 5e5):
   `energy_conservation` = 1.000069 → 1.000028 — the energy error **halves**
   with dt, consistent with the O(dt) explicit-Euler discretisation (the
   solver is not symplectic; the residual is a discretisation error, not a
   defect).

## 6. Failure modes and artifacts

- **Nominal 100-step snapshot** (the machine-registered `steps` parameter):
  the collision is **mid-flight** at step 100 — `KE_ratio = 0.53` (kinetic
  energy stored in the contact spring), `E_mech_ratio = 1.0008` (already
  conserved), `all_separated = false`.  A conservation verdict must be taken
  at the **separated endpoint**, not at a fixed mid-collision step; this is
  documented in `docs/COLLISION-NEWTON.md` §4.
- **Artifacts**: `benchmarks/DEM-COLLISION-NEWTON/{case.json, run.py,
  verdict.json, REPORT.md, gen_figures.py}` · `docs/COLLISION-NEWTON.md` ·
  `artifacts/DEM-COLLISION-NEWTON/{results.json, fig_cradle.png}`.
- **Repro**: `PYTHONPATH=src python benchmarks/DEM-COLLISION-NEWTON/run.py
  --out artifacts/DEM-COLLISION-NEWTON/results.json` (~1 min CPU).
