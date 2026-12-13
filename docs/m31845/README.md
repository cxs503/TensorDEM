# m31845 — DEM-FABRIC-ANISOTROPY-CRIT-3D (research_plan T2): 3-D extension of the critical-state contact-fabric anisotropy

**Verdict: honest FAIL.** The 3-D drained-triaxial critical-state contact-fabric
anisotropy of a frictional sphere assembly on TensorDEM is `a = 0.0931`
(deviatoric norm `a = sqrt(3/2 F':F')`, `F_ij = <n_i n_j>`), with
eigenvalue-difference cross-check `a_diff = F_1 - F_3 = 0.0979`. This sits
**below** the Rothenburg-Bathurst 1989 band `[0.2, 0.3]` (midpoint 0.25):
rel. error **0.627** (62.7 %), `in_band = False`. The 2-D isochoric biaxial
benchmark (m31325/m31353, `a = 0.2250`, in band) does **not** carry over to the
3-D drained-triaxial cell.

## Task criteria (all addressed)

| # | criterion | result |
|---|---|---|
| ① | 3-D a vs R&B 1989 band ≤ 20 % | **not met** — rel. error 0.627 (62.7 %), reported in full |
| ② | in-band / out-of-band honestly recorded | **out-of-band**, recorded in `3d_extension.json` (`in_band=False`, `verdict=FAIL`) and `verdict.json` |
| ③ | deterministic reproduction | **met** — seed 15235; two smoke re-runs give identical `a` to 1e-12; `test_run_triaxial_fabric_case_is_deterministic` passes |

## Deliverables

- `benchmarks/dem-fabric-anisotropy-crit/case.json` — 3-D case spec (drained CD triaxial, R&B band anchor)
- `benchmarks/dem-fabric-anisotropy-crit/run.py` — one-click runner (writes `3d_extension.json` + `verdict.json` + figure)
- `benchmarks/dem-fabric-anisotropy-crit/3d_extension.json` — **the task's target artifact** (full result, zero hand-copy)
- `benchmarks/dem-fabric-anisotropy-crit/verdict.json` — machine-graded PASS/FAIL record
- `artifacts/dem-fabric-anisotropy-crit/fabric_anisotropy_3d_vs_strain.png` — per-snapshot a vs strain + R&B band
- `src/tensordem/triaxial_fabric.py` — **new** 3-D contact-fabric measurement module
- `src/tensordem/triaxial_cd.py` — `record_positions` extension (purely additive, default `False`)
- `tests/test_triaxial_fabric_anisotropy.py` — **new** tests (isotropic/axisymmetric fabric, window, determinism)
- `post_report_m31845.py` — report publisher (posted to /tensor/reports, id 31653)

## Key numbers (from `3d_extension.json`, cluster job cj10852)

- `a = 0.09312530689882975`, `a_diff = 0.09785712222634485`
- eigenvalues `[0.3951, 0.3076, 0.2973]`; `F_zz = 0.3940` (axial), `F_xx = 0.2974`, `F_yy = 0.3085` (lateral)
- critical state: `phi_crit = 25.80 deg`, `q = 156.9 kPa` over window `[0.200, 0.250]`
- drained gate: `max_relative_drift = 0.0467` (pass); all 6 physics gates pass
- specimen: 768 spheres (HCP 8×8×6 + jitter), mu=0.5, mu_rolling=0.25, sigma3=100 kPa
- runtime: 468 s (cluster), 100424 steps, 605 snapshots

## Physics note (why the honest FAIL is the deliverable)

The 2-D benchmark used an **isochoric** (constant-volume) biaxial cell — the
lateral walls are fixed, so the contact normals are forced to align with the
compression axis. The 3-D extension uses the **drained** (constant-lateral-
pressure) triaxial cell — the specimen is free to dilate, and in 3-D the
contact normals distribute over a full sphere, so the same "degree of
alignment" yields a lower deviatoric norm. The measured `a = 0.093`
(`F_zz = 0.394` vs isotropic 1/3) is a genuine, reproducible critical-state
fabric; the R&B band is a 2-D reference and the "same band for 3-D" hypothesis
is **falsified** for this cell — recorded as an honest FAIL, not papered over.

## Repro

```
PYTHONPATH=src python benchmarks/dem-fabric-anisotropy-crit/run.py \
    --out benchmarks/dem-fabric-anisotropy-crit/3d_extension.json
```
