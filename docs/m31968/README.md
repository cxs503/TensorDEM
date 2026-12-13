# m31968 — DEM-3D-LATTICE-WAVE-DISPERSION R2 (solver/case fix)

## Verdict
**PASS** (mission_id=31968, round=2). Gates G1 + G4 both within 2% rel_tol.

## Root cause (R1 FAIL)
The G4 gate measured the crest at the **second** station (`station_cells[1]`,
x = 0.8 m) while the linear-superposition prediction was evaluated at the
**first** station (x = 0.4 m).  With the default 800-step window
(t_end ≈ 0.0323 s) the wave has not yet reached x = 0.8 m (true arrival
≈ 0.0615060 s at ~13 m/s), so the peak pick landed on the window edge and
disagreed with the prediction by 6.6%.

A second, independent defect: the G3 diagnostic stencil `k0 - dk = 0` was
clamped by `bar_dispersion` (which maps `kx < dk` to `dk`), so `wm = ω(dk)`
instead of `ω(0) = 0`, halving the reported k→0 group velocity (8.16 vs
~16.3 m/s for the 16×16 bar).

## Fix (minimal, in `benchmarks/DEM-3D-LATTICE-WAVE-DISPERSION/run.py`)
1. `pulse_check`: measure the crest at the **first** station (index 0) and
   evaluate the prediction at the same packet-to-station offset
   `(station_cells[0] - packet_cell) * spacing` (= 0.4 m).
2. `bar_long_wave_speed`: place the central-difference stencil at
   `k0 = 2*dk` so `k0 - dk > 0` (no clamping).

## Verification
- Regression test `tests/test_dem3d_lattice_wave_dispersion.py` (2 tests):
  first-station crest vs prediction < 2% (PASS); second-station peak sits on
  the window edge (documents the R1 failure mode).
- `tests/test_lattice_waves.py`: 16/16 PASS (no regression).
- Solver dispersion cross-check: finite-bar fundamental mode
  ω = 10.374292 rad/s == analytic bar dispersion at k = π/L (9 digits),
  confirming the solver is not the source of the residual 0.545% G4 gap.

## Numbers (R2)
| gate | ref | got | rel err |
|---|---|---|---|
| G1 c_L (m/s) | 21.2428152467 | 21.2428152202 | 1.3e-9 |
| G2 c_T (m/s) | 15.5879647787 | 15.5879647592 | 1.3e-9 |
| G3 c_bar (m/s) | 16.7680633183 | 16.3198874953 | 2.67% (diagnostic) |
| G4 crest (s) | 0.0301853175 | 0.0303507126 | 0.545% |
