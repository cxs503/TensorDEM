# DEM-CLUMP-REPOSE-BAND-V2

**Mission:** `33504` · **round:** R2 · **anchor:** `BENCH-DEM-CLUMP-REPOSE-BAND-V2`

This benchmark asks whether a converged pile of 2-sphere touching dumbbell clumps
(`R=1 mm`, aspect ratio `2:1`, `rho=2500 kg/m3`) has a repose angle inside the
registered `25-35 deg` literature band and above a same-radius spherical baseline.
The primary pile contains at least 2000 clumps, addressing the under-converged
`n=300`, `kn=1e4` predecessor that reported `17.8 deg`.

## R2 outcome (m33504, 2026-12-19)

Independent re-run of the converged spec (cluster job cj14028, node n315):
clump repose angle 20.91 deg (n>=2000 mean 21.60 deg) vs the 30 deg anchor,
rel_error 30.3% (> 20% tol) and below the 25-35 deg band -> **honest FAIL**,
confirming R1. Sphere control again non-quiesced (43.19 deg, deterministic,
same as R1) so the shape baseline is inconclusive. Both literature anchors
re-verified WITHHELD (no resolvable Crossref record); registered values retained.

## Reproduce

```bash
python3 benchmarks/DEM-CLUMP-REPOSE-BAND-V2/run.py --all --jobs 4 \
  --out artifacts/DEM-CLUMP-REPOSE-BAND-V2
```

`--all` runs four predeclared cases:

1. `clump`, `n=1000`, seed 0 — particle-count convergence point;
2. `clump`, `n=2000`, seed 0 — primary decision case;
3. `clump`, `n=2000`, seed 1 — seed sensitivity;
4. `sphere`, `n=2000`, seed 0 — shape-effect baseline.

The runner writes `results.json`, per-case final-state `.npz` files, and
`verdict.json`. The canonical verdict is also written to
`benchmarks/DEM-CLUMP-REPOSE-BAND-V2/verdict.json`.

## Implementation boundary

The case reuses `tensordem.particle.clump_dem.ClumpDEM`; no solver code is changed.
The existing rigid-clump granular engine provides a linear spring-dashpot normal
branch, Cundall-Strack tangential friction, and static Coulomb rolling resistance.
It does **not** expose the requested Hertz-Mindlin normal law. The benchmark uses
the registered `kn=1e5 N/m` on the available linear branch and records this as
ecosystem friction rather than claiming a Hertz-Mindlin validation.

## Reference audit

Both registered literature locators are `WITHHELD` after a 2026-12-19 Crossref
check:

- the Ai et al. title/volume/page combination could not be resolved;
- `Granular Matter 10:311` could not be resolved; the nearest Luding 2008 records do not match a glass-bead repose dataset at page 311.

The registered `30 deg` and `22 deg` anchors were retained unchanged. Numerical
PASS/FAIL is therefore against the registered design anchors, not an independently
verified literature dataset.

## Decision rule

The primary clump measurement must be quiesced/stable, contain `>=2000` clumps,
have `|got-30|/30 <= 0.20`, lie inside `25-35 deg`, and exceed the same-radius
sphere baseline. The sphere's own error against `22 deg` is reported as context;
the registered tolerance quantity is the clump angle.
