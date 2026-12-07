# DEM-ANGULAR-MOMENTUM-CONSERVATION — knowledge-base entry

**Benchmark** (m30638, R1): frictionless oblique wall collision — spin and
tangential-velocity conservation.

**Verdict: PASS** — `spin_conservation_ratio = 1.0` (rel_err 0, machine-exact),
`tangential_velocity_ratio = 1.0` (rel_err 0), `normal_velocity_restitution =
1.000035` (rel_err 3.5e-5 < 1% tolerance).

## What it verifies

A single spinning sphere (`r = 0.001 m`, `rho = 2500 kg/m^3`, `v0 = [1, 0.5, 0]
m/s`, `omega0 = [0, 0, 10] rad/s`) collides obliquely with a **frictionless**
(`mu = 0`) plane wall.  The contact force is purely normal and passes through
the centre of mass, so the torque `tau = r_vec x F` is identically zero and the
rigid-body conservation laws hold:

1. **spin** — no torque → `|omega_final| / |omega_initial| = 1.0`;
2. **tangential velocity** — purely normal impulse → `|v_t_final| / |v_t_initial|
   = 1.0`;
3. **normal-velocity restitution** — `restitution = 1.0` (zero dashpot) →
   normal velocity exactly reversed.

## Solver / method

Drives the **shipped** `tensordem.sphere_pack_dem.SpherePack` (array-native
velocity-Verlet).  The wall contact (`_wall_contacts`) evaluates the
contact-point velocity `v_contact = v + omega x r_vec` (so the spin is seen by
the tangential branch) and applies `F = F_n n + F_t` with `F_t` from the
Cundall-Strack Mindlin spring saturated at `mu F_n`.  With `mu = 0` the
tangential branch is identically zero and the torque vanishes — exactly the
physics checked.  No new kernel.

## Reproduce

```bash
PYTHONPATH=src python benchmarks/DEM-ANGULAR-MOMENTUM-CONSERVATION/run.py \
    --out artifacts/DEM-ANGULAR-MOMENTUM-CONSERVATION/results.json \
    --fig artifacts/DEM-ANGULAR-MOMENTUM-CONSERVATION/fig_amc.png
PYTHONPATH=src python -m pytest tests/test_dem_angular_momentum_conservation.py -q
```

## Sensitivity (report requirement)

- **Timestep refinement** `dt = 7.19e-7 / 3.59e-7 / 1.80e-7 s`:
  restitution `1.000035 / 0.999999 / 0.999997` — the O(dt) velocity-Verlet
  error converges to 1.0; spin and v_t stay machine-exact at every dt.
- **Spin magnitude** `10 / 50 / 100 rad/s`: `spin_conservation_ratio = 1.0`
  exactly — the frictionless wall applies no torque at any spin.

## Notes / traps

- The case-spec locator `src/tensordem/contact/friction_law.py` is the
  *ice–steel* `mu(v,T,p)` calibration law, **not** the DEM contact model; the
  actual wall-contact model is `src/tensordem/sphere_pack_dem.py`
  (`_wall_contacts`) + `src/tensordem/superquadric_kernel.py`
  (`mindlin_tangential_update`).
- `SpherePack.n_contacts` counts **particle–particle** contacts only, not wall
  contacts — a single-sphere + wall scene always reports `n_contacts = 0`;
  the separation criterion must use the wall `gap`, not `n_contacts`.
- The `SpherePack` wall contact uses the Hertz normal branch
  (`normal_law = "auto"`, `patch_area = 0` for a sphere–wall sphere), not a
  literal linear spring; this does not affect the conservation probes.
- Scope: this benchmark verifies the `mu = 0` (frictionless) limit only; a
  `mu > 0` frictional oblique-collision companion (tangential impulse
  transferring spin to/from the wall) is a natural next step.
