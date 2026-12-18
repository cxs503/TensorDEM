# DEM-CLUMP-REPOSE-ANGLE — Progress Log

## R3 (m32728) — Shape-independent release fix

**Status**: IN PROGRESS (full n=200 run on cluster, cj12364).

### Root cause (confirmed in R2, fixed in R3)
R1/R2 released each shape from a *different* cubic block whose half-size was
bisected to fit the target count at a spacing proportional to the particle size:
the clump (bounding radius 0.0238 m) got a block ~2x wider than the sphere
(0.0111 m), so the clump fell as a coherent wide slab (flat disc, ~8-10 deg)
and the sphere as a coherent narrow column (~0.1 deg). Neither is a proper
conical pile, and the two shapes were released from different geometries
(a confound).

### R3 fix
- **Fixed source geometry**: both shapes released from the same centred region
  at H_RELEASE=0.10 m with a fixed lattice spacing (safe_spacing of the clump,
  the larger particle) = 0.0523 m.
- **Quiescence-gated batch release**: 8 particles per batch (2x2x2 grid, random
  orientations); after each batch the sim integrates until quiescence
  (mean_speed <= 0.05 m/s for >= 2000 steps, cap 60000 steps) before the next
  batch.
- **Measurement**: reused `measure_repose_angle` (envelope fit + convex-hull
  cross-check).

### Results
- Validation (n=24, 3 batches/shape): succeeded (cj12362, 6 min).
- Full (n=200, 25 batches/shape, 2 shapes): cj12364 (in progress).

### Artifacts
- `case.json` — case spec + R3 release protocol.
- `run.py` — R3 release protocol (shape-independent, quiescence-gated).
- `results.json` — full run results (zero hand-typed).
- `verdict.json` — PASS/FAIL verdict.
- `make_figures.py` — report figures (real pile silhouettes + comparison).
- `docs/m32728/ROOT_CAUSE_DEM_CLUMP_REPOSE_ANGLE.md` — root-cause analysis.
- `tests/test_case_dem_clump_repose_angle_r3.py` — R3 regression test.
