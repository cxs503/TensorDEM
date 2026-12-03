# DEM-COLLISION-NEWTON: 1D Newton's Cradle Collision Chain — Reference

*Benchmark code: `DEM-COLLISION-NEWTON` · Mission: m29750 · Round 1 · Solver:
`tensordem.dem3d.IceDEM3D` (shipped engine, explicit Euler) · All numbers
programmatically written by `benchmarks/DEM-COLLISION-NEWTON/run.py` into
`artifacts/DEM-COLLISION-NEWTON/results.json` — zero hand-copy.*

## 1. Physical problem

Five identical elastic spheres (mass `m = 0.001 kg`, radius `r = 0.001 m`)
are arranged in a 1D chain along the x-axis, touching (centre spacing `2r`).
Sphere 0 strikes the stationary chain at `v0 = 1.0 m/s` in `+x`.  With
`restitution = 1.0` (perfectly elastic) and no dashpot / no drag / no gravity /
no external loads, the collision is a **Newton's cradle**: the impulse
propagates through the chain and the total momentum and total mechanical
energy must be conserved.

## 2. Conservation laws (the benchmark references)

| Quantity | Symbol | Reference value | Why it must hold |
|---|---|---|---|
| Total momentum | `P = Σ mᵢ vᵢ` | **1.0** (ratio `P_final/P_initial`) | Every pair contact force is applied equal-and-opposite (Newton's third law), so the net force on the 5-ball system is zero at every step. The residual is round-off only. |
| Total mechanical energy | `E = KE + U_contact` | **1.0** (ratio `E_final/E_initial`) | The contact spring `F = max(0, k·δ)` stores and releases energy reversibly; with no dashpot, no drag and no gravity there is no dissipation channel. The explicit-Euler integrator is not symplectic, so the residual is O(dt) discretisation error — must be < 1% at the benchmark resolution. |

At the **completion** of the collision (all contacts separated, `U_contact = 0`),
`E_final = KE_final`, so the classical statement "total kinetic energy is
conserved" is recovered exactly: `KE_final/KE_initial = E_final/E_initial`.

## 3. Benchmark parameters

| Parameter | Value | Unit | Notes |
|---|---|---|---|
| `dt` | 1.0e-6 | s | benchmark timestep |
| `mass` | 0.001 | kg | per sphere |
| `radius` | 0.001 | m | per sphere |
| `n_particles` | 5 | — | cradle length |
| `restitution` | 1.0 | — | perfectly elastic (pair dashpot `γ_n = 0`) |
| `initial_velocity` | [1.0, 0, 0, 0, 0] | m/s | ball 0 → +x |
| `contact_stiffness` | 5.0e5 | N/m | primary case (sensitivity: 1e5–5e5) |
| `contact_damping` | 0.0 | N·s/m | no dashpot |
| `drag` | 0.0 | — | no velocity-proportional dissipation |
| `gravity` | 0.0 | m/s² | no body force |
| `contact_model` | linear | — | clipped linear spring penalty |

## 4. Solver setup

The benchmark drives the **shipped** `tensordem.dem3d.IceDEM3D` engine on a
`5×2×2` lattice.  All bonds are disabled (`alive[:] = False`) so the 5 cradle
balls form a free-particle chain; the remaining 15 lattice particles are parked
at rest (no bonds, no contacts, no forces) and do not enter the dynamics.  No
new integration kernel is written — the benchmark reuses the existing solver.

The run stops at the **completion point**: all 5 adjacent cradle pairs have
separation `> 2r` and the contact-elastic energy is zero.  This is the
physically meaningful endpoint of a Newton's cradle (the contact spring has
fully released, so `KE = E_mech`).

## 5. Reference values and tolerance

- `momentum_conservation = 1.0` (ratio)
- `energy_conservation = 1.0` (ratio)
- Tolerance: `rel_tol = 0.01` (1%) on `momentum_conservation`; the same 1%
  threshold is applied to `energy_conservation` (all quantities must be
  `≤ rel_tol` for a PASS).

## 6. How to reproduce

```bash
PYTHONPATH=src python benchmarks/DEM-COLLISION-NEWTON/run.py \
    --out artifacts/DEM-COLLISION-NEWTON/results.json
```

The run writes `results.json` (primary + k-sweep + dt-sweep + nominal-100-step
snapshot) and takes ~1 min CPU on a single core.
