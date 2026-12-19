# Controlled probes (m33321)

These scripts are the reproducibility controls used to separate solver defects
from a possible reference/regime mismatch. They are intentionally outside the
registered benchmark entry point so the benchmark remains one command.

## Boundary controls (`probe_boundary.py`)

Uses the base `DiskSystem` with a closed box and compares:

- `velocity_only`: R2 behaviour (stationary wall, oscillatory contact velocity);
- `moving_all`: every wall translated by `A*sin(omega*t)`;
- `moving_bottom`: only the floor translated.

Example:

```bash
PYTHONPATH=src python3 docs/m33321/controls/probe_boundary.py \
  --mode moving_all --n 750 --box 0.5 --t-end 2.0 --settle 0.5 \
  --amplitude 0.005 --output /tmp/moving_all.json
```

Recorded jobs: `cj13392` (moving all), `cj13393` (velocity only), `cj13394`
(moving all, `Gamma=1.223`).

## Fast-bed sensitivity controls (`probe_bidisperse.py`)

Uses the validated `BidisperseBed` driven-floor path after the R3 solver fixes.
Controls include particle count, packing, rolling resistance, restitution and
Froude number.

```bash
PYTHONPATH=src python3 docs/m33321/controls/probe_bidisperse.py \
  --n 750 --packing hex --box 0.5 --t-end 3.0 --settle 0.1 \
  --amplitude 0.005 --restitution 0.5 --rolling 0.05 \
  --output /tmp/fixed_hex750_gamma0204.json
```

Recorded jobs: `cj13429` (750 particles, rolling 0.05), `cj13431` (750,
rolling 0), `cj13432` (750, `Gamma=1.223`), `cj13430` (1500 particles).
Machine-readable outputs are in `../evidence/probes/`.
