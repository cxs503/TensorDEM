# DEM-ANGULAR-MOMENTUM-CONSERVATION — Benchmark Report (R1, m30638)

**Verdict: PASS** — frictionless oblique wall collision conserves spin and
tangential velocity exactly (rel_err 0), with normal-velocity restitution
1.000035 (rel_err 3.5e-5) < 1% tolerance.

## 1. Case introduction

**Physics.** A single spinning sphere (radius `r = 0.001 m`, density
`2500 kg/m^3`) moves with velocity `v0 = [1.0, 0.5, 0.0] m/s` and spin
`omega0 = [0, 0, 10] rad/s` and collides *obliquely* with a **frictionless**
(`mu = 0`) plane wall.  Because the wall is frictionless, the contact force is
purely normal (`F = F_n n`, no tangential component) and it passes through the
centre of mass (the contact point is `r_vec = -r n`, parallel to `n`), so the
torque `tau = r_vec x F` is identically zero.  The rigid-body conservation laws
verified are:

| Probe | Definition | Reference |
|---|---|---|
| `spin_conservation_ratio` | `\|omega_final\| / \|omega_initial\|` | 1.0 (no torque → spin unchanged) |
| `tangential_velocity_ratio` | `\|v_t_final\| / \|v_t_initial\|` | 1.0 (purely normal impulse → v_t unchanged) |
| `normal_velocity_restitution` | `\|v_n_final\| / \|v_n_initial\|` | 1.0 (restitution = 1.0 → normal velocity reversed) |

**Geometry.** The wall is the half-space `x <= 0.002` (normal `n = [-1, 0, 0]`,
offset `-0.002`).  The sphere starts at `x = 0.0009` (its right surface
`1e-4 m` from the wall) and approaches in `+x`.  The normal velocity component
is `v_x = 1.0 m/s` (toward the wall), the tangential component is
`v_y = 0.5 m/s` (parallel to the wall) — an oblique collision.

**Parameters.** `radius = 0.001 m`, `density = 2500 kg/m^3`,
`restitution = 1.0`, `wall_friction_mu = 0.0`, `e_star = 1e9 Pa`,
`g_star = 4e8 Pa`, `mu_rolling = 0.0`, `gravity = 0`.

## 2. Method

The benchmark drives the **shipped** array-native
`tensordem.sphere_pack_dem.SpherePack` engine (velocity-Verlet, `(N,3)` state
arrays).  The wall contact law (`_wall_contacts`) evaluates the contact-point
velocity `v_contact = v + omega x r_vec` (so the spin is seen by the tangential
branch) and applies `F = F_n n + F_t` with `F_t` from the Cundall-Strack Mindlin
spring saturated at `mu F_n`.  With `mu = 0` the tangential branch is
identically zero and the torque `r_vec x F` vanishes — exactly the physics
checked.  No new integration kernel is written.

The collision is run until the single sphere has (a) contacted the wall
(`gap < 0`) and (b) separated (`gap > 0`) with its normal velocity pointing
away from the wall (`v_n > 0`), plus a 20-step post-separation coast so the
contact spring fully unloads.  The measured state is the free-flight rebound.

**Tool chain.** `PYTHONPATH=src python
benchmarks/DEM-ANGULAR-MOMENTUM-CONSERVATION/run.py --out
artifacts/DEM-ANGULAR-MOMENTUM-CONSERVATION/results.json --fig
artifacts/DEM-ANGULAR-MOMENTUM-CONSERVATION/fig_amc.png`.

## 3. Results

### Primary case (spec parameters)

| Quantity | Got | Ref | Rel. error | Pass |
|---|---|---|---|---|
| `spin_conservation_ratio` | 1.0 | 1.0 | 0.0 | ✔ |
| `tangential_velocity_ratio` | 1.0 | 1.0 | 0.0 | ✔ |
| `normal_velocity_restitution` | 1.000035 | 1.0 | 3.5e-5 (0.0035%) | ✔ |

Final state: `v = [-1.000035, 0.5, 0.0] m/s`, `omega = [0, 0, 10] rad/s`,
`x = 9.854e-4 m` (separated, `gap = 1.46e-5 m`), `max_penetration_ratio =
4.96e-3` (0.5% of radius).  Collision completes at step 180 of 200; wall time
0.075 s.

### Sensitivity 1 — timestep refinement (dt_ref = 7.19e-7 s)

| dt [s] | steps | spin ratio | v_t ratio | restitution |
|---|---|---|---|---|
| 7.19e-7 | 200 | 1.0 | 1.0 | 1.000035 |
| 3.59e-7 | 380 | 1.0 | 1.0 | 0.999999 |
| 1.80e-7 | 739 | 1.0 | 1.0 | 0.999997 |

The O(dt) velocity-Verlet discretisation error in the restitution converges to
1.0 as dt is halved; spin and tangential velocity stay **machine-exact** at
every dt.

### Sensitivity 2 — spin magnitude (10 / 50 / 100 rad/s)

| initial spin [rad/s] | steps | spin ratio | v_t ratio | restitution |
|---|---|---|---|---|
| 10 | 180 | 1.0 | 1.0 | 1.000035 |
| 50 | 180 | 1.0 | 1.0 | 1.000035 |
| 100 | 180 | 1.0 | 1.0 | 1.000035 |

The spin conservation is **independent** of the spin magnitude — the
frictionless wall applies no torque at any spin.

## 4. Figures

`artifacts/DEM-ANGULAR-MOMENTUM-CONSERVATION/fig_amc.png` (four panels):
(a) the oblique trajectory in the x–y plane with the wall contact plane marked;
(b) the velocity components vs time — `v_x` reverses at the bounce while `v_y`
stays at 0.5 m/s; (c) the spin `omega_z` vs time — flat at 10 rad/s (conserved);
(d) the wall gap vs time — dips below zero during the contact and returns
positive at separation.

## 5. Notes / limitations

- **Locator correction.** The case-spec locator
  `src/tensordem/contact/friction_law.py` is the *ice–steel* `mu(v,T,p)`
  calibration law, not the DEM contact model.  The actual wall-contact model
  used is `src/tensordem/sphere_pack_dem.py` (`_wall_contacts`) +
  `src/tensordem/superquadric_kernel.py` (`mindlin_tangential_update`); the
  physics (mu = 0 → no tangential impulse) is unchanged.
- **Normal law.** The `SpherePack` wall contact uses the Hertz normal branch
  (`normal_law = "auto"`, `patch_area = 0` for a sphere–wall contact), not a
  literal linear spring.  This does not affect the conservation probes — any
  purely-normal, COM-passing force conserves spin and v_t; the restitution
  probe is set by `restitution = 1.0` (zero dashpot).
- **Restitution > 1.** The primary-case restitution 1.000035 (0.0035% above
  1.0) is a small velocity-Verlet overshoot at the default dt; it converges to
  1.0 under dt refinement and is well inside the 1% tolerance.
- **Scope.** This benchmark verifies the *frictionless* (mu = 0) limit only.
  A companion benchmark for the *frictional* (mu > 0) oblique collision — where
  the tangential impulse must transfer spin to/from the wall — is a natural
  next step but is out of scope for this case.

## 6. Error judgment

All three probes are **< 1%** (the declared `rel_tol = 0.01`): spin and
tangential velocity are machine-exact (rel_err 0), and the normal-velocity
restitution is 0.0035% from the reference.  The benchmark **PASSES**.
