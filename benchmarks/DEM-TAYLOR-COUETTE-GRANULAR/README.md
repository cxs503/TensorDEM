# DEM-TAYLOR-COUETTE-GRANULAR

Granular Taylor-Couette flow: 2-D disks in an annulus (Ri = 0.05 m,
Ro = 0.055 m, b = 1.1), inner cylinder rotating at Omega = 1.0 rad/s,
outer stationary. Narrow-gap limit test: does the tangential velocity
profile approach the Newtonian Couette solution?

## Verdict (m31003, round 2): FAIL

- velocity_mid_gap: got 0.023461 m/s vs ref 0.025 m/s -> rel_error 6.15% > 5%
- velocity_profile_linearity: R^2 = 0.710 < 0.99 (plug-like flat profile)

Failure mode: at gap = 2.5 particle diameters the discrete granular
assembly rotates quasi-rigidly (plug flow) instead of sustaining the
continuum Couette shear profile. The m30920 engine defect (rotating-wall
tangential-spring history keyed by contact-list position) is FIXED and
confirmed (regression test passes; steady-state v_mid drift 0.05%), but
the 2.5d gap resolution remains the fundamental limit. See verdict.json
for details and next steps.

## Reproduce

    PYTHONPATH=src python benchmarks/DEM-TAYLOR-COUETTE-GRANULAR/run.py \
        --Ri 0.05 --Ro 0.055 --Omega 1.0 --np 300 --steps 100000

~21 min single-core CPU (cluster job cj9366, node n330, 1291 s wall,
100000 steps, t=1.0 s, 160 snapshots, steady window = last 80).

## Spec deviations (see case.json)

- n_particles 5000 -> 300 (spec value: packing fraction 9.52, infeasible;
  geometric maximum ~329).
- kn 3e4 (engine default) -> 5e3 (engine default unstable at spec dt = 1e-5 s).
- gravity = 0 (horizontal cell; spec silent).

## Files

- case.json  - case specification (spec + deviations)
- run.py     - one-command runner (reuses tensordem.granular2d.engine.DiskSystem)
- results.json - full numeric results (zero hand-copy source)
- verdict.json - PASS/FAIL verdict with failure analysis
- fig_profile.png / fig_snapshot.png - report figures
