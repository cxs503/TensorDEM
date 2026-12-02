# m29454 — maturity-gate evidence index (CASE-DEM-PLANE-SHEAR-MUIDI, rework round 3)

This file is the machine-checkable evidence bundle for the maturity gate
(达标判断方案). Every path is relative to the TensorDEM repo root and is
committed on branch `agent/m29454`. The gate re-verifies each item by
existence / grep / numbers — nothing here is a self-declaration.

## L2 — independent function
- **impl_files** (non-placeholder source, all committed):
  - `src/tensordem/mu_i_rheology.py` — 3-D servo-shear mu(I) rheology (ServoShearCase / simulate_servo_shear)
  - `src/tensordem/servo_shear_cell.py` — servo (constant-stress) shear cell
  - `benchmarks/plane_shear_mu_i/plane_shear_2d.py` — 2-D disk plane-shear device (the dimension-matched device of da Cruz 2005)
  - `benchmarks/plane_shear_mu_i/reference_2d.py` — 2-D reference law, sentence-bound provenance (da Cruz 2005 Eqs.13-14)
  - `benchmarks/plane_shear_mu_i/run_case_m29454.py` — this case's entry / sweep driver
- **entry** (executable entry point):
  - `benchmarks/plane_shear_mu_i/run_case_m29454.py`
  - `benchmarks/plane_shear_mu_i/plane_shear_2d.py` (per-point CLI)
- **run_artifacts** (real run outputs, committed, non-empty):
  - `benchmarks/plane_shear_mu_i/outputs/m29454/point_I0.03_s0.json`
  - `benchmarks/plane_shear_mu_i/outputs/m29454/point_I0.03_s1.json`
  - `benchmarks/plane_shear_mu_i/outputs/m29454/point_I0.1_s0.json`
  - `benchmarks/plane_shear_mu_i/outputs/m29454/point_I0.1_s1.json`
  - `benchmarks/plane_shear_mu_i/outputs/m29454/m29454_summary.json`
  - `benchmarks/plane_shear_mu_i/outputs/m29454/m29454_tables.md`
  - `benchmarks/plane_shear_mu_i/outputs/m29454/m29454_mu_phi.png`

## L3 — system integration (real in-repo callers)
- **integration_callers** (grep-verified token + file:line pointer):
  - token `tensordem.mu_i_rheology` — called by `src/tensordem/brash_ice_rheology/mu_i.py:113`
    (`from tensordem.mu_i_rheology import ServoShearCase, simulate_servo_shear`, then
    `simulate_servo_shear(ServoShearCase(...))` per inertial-number target).
  - also registered as a platform capability in `src/tensordem/capabilities.py`
    (ids `dem.mu_i_rheology`, `dem.servo_shear_cell`, with module_path + test_path).

## L4 — benchmark + reproducibility
- **benchmark** (ref vs got + error, machine-readable):
  - `benchmarks/plane_shear_mu_i/outputs/m29454/m29454_summary.json`
    (per-point `mu`, `mu_ref`, `err_mu_pct`, `phi`, `phi_ref`, `err_phi_pct`,
    `mu_in_band`, `phi_in_band`; reference da Cruz 2005 Eqs.13-14, band <10 %).
- **repro_cmd** (re-runnable from repo root):
  - `python3 benchmarks/plane_shear_mu_i/run_case_m29454.py --I 0.03 0.10 --seeds 0 1`
    (quick/smoke protocol, ~55 s per point; full R24 protocol via
    `--np 1220 --width 0.40 --gap 0.30 --settle-units 60 --shear-setup-strain 0.5 --strain-measure 1.0`).

## L5 — external anchor
- **external_anchor**: da Cruz et al. 2005, Phys. Rev. E 72:021309, Eqs.(13)-(14)
  (2-D disk, mu_p=0.4); GDR MiDi 2004, Eur. Phys. J. E 14:341,
  DOI:10.1103/PhysRevE.72.021309. Provenance archived + sentence-bound in
  `benchmarks/plane_shear_mu_i/reference_2d.py` (`verify_provenance`).

## Honest verdict (from m29454_summary.json, zero hand-copy)
- mu in 10 % band: **1/4**; phi in 10 % band: **2/4** (quick protocol).
- The device does not reach its commanded rate (I_measured > I_target at every
  point; p_wall/P = 0.39-0.57, i.e. the servo is not holding P), so the
  achieved state is not the commanded (I, P) — consistent with the R34
  estimator-pairing / device-state audit. This is an honest PARTIAL, not a pass.
