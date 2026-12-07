# DEM-ICE-FLOE-DRAFT-INVARIANCE Benchmark Independent Verification (R2)

## 1. Case Introduction
**Physics Background**: A rigid ice floe at ice/water density ratio 0.9 must float with a submerged volume fraction equal to $\rho_i/\rho_w = 0.9$, independently of the floe shape and of its orientation. Its free-decay heave period must match the analytic linear waterplane-stiffness period $T = 2\pi\sqrt{m/(\rho_w g A_{wp})}$.
**Geometry**: Three floe shapes are tested: hex_lattice (100 particles), slab_lattice (84 particles, 2:1 aspect ratio), and irregular_convex_hull (100 particles, 3-fold warped hex lattice). Each shape is tested at 4 orientations (0°, 15°, 30°, 45°).
**Parameter Table**:
- $\rho_i = 900.0$ kg/m³, $\rho_w = 1000.0$ kg/m³
- Particle radius $R = 0.1$ m, Thickness $h = 1.0$ m
- Settling dt = 0.0002 s, max steps = 150000
- Heave decay dt = 0.001 s, 5 cycles, initial offset = 0.02 m

## 2. Method and Implementation
**Method**: The benchmark uses `tensordem.floe_buoyancy.RigidHeaveFloe` for per-particle submerged fraction calculation. The static leg settles the damped 1-DOF integrator to $|F_{net}|/(mg) < 10^{-6}$. The free-decay leg is run undamped to measure the natural period directly.
**Process**: 
1. Generate 3 floe shapes.
2. For each shape, rotate to 4 orientations and run static settling.
3. For each shape, run free-decay heave from a 0.02 m offset.
4. Compute gates G1-G5.
**Toolchain**: TensorDEM solver, Python 3, PyTorch (CPU), NumPy.

## 3. Parameter Table
| Parameter | Value | Source |
|-----------|-------|--------|
| Density Ratio | 0.9 | case.json |
| Settling dt | 0.0002 s | case.json |
| Heave dt | 0.001 s | case.json |
| Orientations | [0, 15, 30, 45] deg | case.json |
| G2 Tolerance | 5% | case.json |
| G4 Tolerance | 10% | case.json |

## 4. Results Comparison
| Quantity | Ref | Got | Rel Error | Pass? |
|----------|-----|-----|-----------|-------|
| draft_fraction | 0.9 | 0.900000147 | 1.64e-7 | ✅ < 5% |
| freeboard_fraction | 0.1 | 0.099999853 | 1.47e-6 | ✅ < 5% |
| heave_period_ratio | 1.0 | 1.002984 | 2.98e-3 | ✅ < 10% |
| G1 (F_net_norm) | ≤1e-6 | ~2.4e-7 | - | ✅ |
| G3 (spread_rel) | ≤1% | 5.38e-7 | - | ✅ |
| G5 (energy_norm) | ≤1% | ~1.2e-9 | - | ✅ |

## 5. Convergence and Sensitivity
**Convergence**: The static leg converges to $|F_{net}|/(mg) < 10^{-6}$ in ~30k-45k steps (6-9 s sim time). The heave period is measured over 4 cycles with sub-millisecond precision.
**Sensitivity**: The draft fraction varies by only $5.38 \times 10^{-7}$ (relative) across all 12 shape/orientation combinations, confirming shape/orientation invariance to machine precision. The heave period ratio is consistently ~1.003 across shapes, well within the 10% tolerance.

## 6. Failure Modes and Artifacts
**Failure Modes**: No failures detected. The only potential issue is the long wall time (~11 min) for the strict parameter set, which requires cluster execution.
**Artifacts**:
- `artifacts/DEM-ICE-FLOE-DRAFT-INVARIANCE/results.json`
- `benchmarks/DEM-ICE-FLOE-DRAFT-INVARIANCE/verdict.json`
- `benchmarks/DEM-ICE-FLOE-DRAFT-INVARIANCE/audit.json`
- `docs/m30655/audit_report.md`
