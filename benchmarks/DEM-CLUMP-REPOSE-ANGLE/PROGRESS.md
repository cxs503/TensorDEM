# DEM-CLUMP-REPOSE-ANGLE — progress log (m32468)

## Status (round 1, final)
- **Verdict: FAIL** (honest). Clump repose angle 7.9 deg (n=200, kn=1e6,
  mu_roll=0.2) vs 30 deg ref (Ai et al. 2011) -> rel err 73.6% > 20% tol.
  Sphere baseline 0.09 deg (column pile, no flank) vs 22 deg (Luding 2008)
  -> rel err 99.6%.
- Root cause: with mu_roll=0.2 the single-particle rolling ceiling is
  arctan(0.2)=11.3 deg; the clump pile (peak 0.033 m, max_radius 0.225 m) is
  a flat spread disc whose flank is dominated by the toe.  Consistent with
  CASE-DEM-CLUMP-REPOSE (m31746): the 30 deg band is unreachable under the
  case-spec parameters.
- Run: cj12226 (cluster, 4 cores, n=200, max_steps=60000, 1 seed).
  Full 500-particle run (cj12203) took 35.8 min but its output was not
  fetched (results.json/verdict.json absent from the tarball) -> the
  200-particle run is the basis for the verdict.

## What was fixed vs the previous (broken) round
- Previous run.py used a corner release box (lower corner at z=0) + no pour
  phase + no random quats + viscous rolling -> clump pile exploded
  (peak 4.39 m, max_speed 9.28 m/s, angle 82 deg) and sphere pile was a
  flat column (angle NaN).
- New run.py: centred release box (box centre z=H_POUR=0.25 m, lower edge
  z>0), random quaternions, coulomb rolling (rolling_lever="com"),
  0.2 s free-fall pour + quiescence-gated settle.  Stable (no explosion).

## Ecosystem friction (recorded)
- `rain_fall_repose` protocol: dummy-particle hack + source-spread < particle
  size -> overlapping injection -> explosion at kn=1e6 (peak 3.8 m).
- `lattice_packing` with a tuple-of-arrays spacing: `span / sp` is
  element-wise -> `counts` becomes a (3,3) array -> `np.arange(counts[k])`
  raises ValueError (must pass scalar spacing).
- Full 500-particle clump run is ~35 min (2 seeds) on the cluster; the
  fetch for cj12203 did not include the run's results.json/verdict.json.

## Artifacts
- benchmarks/DEM-CLUMP-REPOSE-ANGLE/: case.json, run.py, results.json,
  verdict.json, pile_silhouette.png, repose_comparison.png.
- docs/m32468/REPORT_DEM_CLUMP_REPOSE_ANGLE.md (six-element report).
