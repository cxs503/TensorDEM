# DEM-CLUMP-REPOSE-ANGLE — progress log (m33197)

## Status (round 4, final for this PR)
- **Verdict: FAIL** (honest). Clump repose angle 0.23 deg (n=1, mu_roll=0.5) vs 30 deg ref (Ai et al. 2011) -> rel err 99.2% > 20% tol.
  Sphere baseline 0.00 deg (ref 22 deg) -> rel err 100.0%.
- **Root cause confirmed**: The lifted-box protocol with quasi-2D slab (SLAB_HALF_Y=0.0625 m) cannot form a proper conical pile, regardless of mu_roll.
  - R3 (mu_roll=0.2): clump 0.29 deg
  - R4 (mu_roll=0.5): clump 0.23 deg
  - Test (mu_roll=0.8): clump 0.22 deg
  - Test (SLAB_HALF_Y=0.15 m): clump 0.35 deg
- All piles are flat discs (peak_height ~0.06 m, max_radius ~0.108 m).

## What was done in R4 (m33197)
1. **Increased mu_roll from 0.2 to 0.5**: arctan(0.5)=26.6°, within the target 25-35° band.
2. **Updated run.py**: Changed MU_ROLL=0.5, updated docstring and verdict notes for R4.
3. **Updated case.json**: Added round=4, mission_id=33197, mu_roll=0.5, notes about R4 findings.
4. **Generated figures**: fig_repose_comparison.png, fig_pile_shape.png.
5. **Created root cause analysis**: docs/m32728/ROOT_CAUSE_DEM_CLUMP_REPOSE_ANGLE.md.
6. **Updated tests**: tests/test_case_dem_clump_repose_angle_r2.py with comprehensive tests.

## R5 Path Forward (not in this PR)
1. Switch to point-source pour protocol (pouring from a single point).
2. Use mu_roll=0.5 with larger box (BOX_HALF_X=0.2 m, SLAB_HALF_Y=0.2 m).
3. Run multiple seeds (n>=3) for statistical significance.

## Artifacts
- benchmarks/DEM-CLUMP-REPOSE-ANGLE/: case.json, run.py, results.json, verdict.json, fig_repose_comparison.png, fig_pile_shape.png
- docs/m32728/ROOT_CAUSE_DEM_CLUMP_REPOSE_ANGLE.md
- tests/test_case_dem_clump_repose_angle_r2.py
