# Benchmark Verification Report: DEM-3D-LATTICE-ELASTICITY

## 1. Case Introduction

**Physics Background:**
This benchmark verifies the affine (Cauchy-Born) elastic stiffness of a 3-D simple-cubic bonded-sphere DEM lattice. The lattice consists of particles arranged on a cubic grid with spacing `a = 2 * radius`, connected by central-force bonds to their 26 nearest neighbours (3 axis + 6 face-diagonal + 4 body-diagonal bonds per half-space, 13 unique bond directions).

**Reference Theory:**
For a central-force bond network under affine strain, the strain energy per unit volume is:
```
U/V = 0.5 * (k/a^3) * sum_S |r|^2 (n·E·n)^2
```
where `k` is the bond stiffness, `a` is the lattice spacing, `r` is the bond vector, and `n` is the unit direction. This yields the exact cubic elastic constants (Born & Huang, *Dynamical Theory of Crystal Lattices*, 1954):
- `C11 = 13k/(3a)`
- `C12 = C44 = 7k/(3a)`

The Cauchy relation `C12 = C44` is an exact invariant for central-force networks without pre-stress.

**Geometry & Parameters:**
| Parameter | Value | Unit |
|-----------|-------|------|
| Particle radius | 0.01 | m |
| Lattice spacing (a) | 0.02 | m |
| Bond stiffness (k) | 1000.0 | N/m |
| Specimen size | 7×7×7 | particles |
| Strain probe | 1e-6 | - |
| Coordination number | 26 | - |

**Reference Values:**
| Quantity | Value | Unit |
|----------|-------|------|
| C11 | 216666.67 | Pa |
| C12 | 116666.67 | Pa |
| C44 | 116666.67 | Pa |
| Poisson's ratio (ν) | 0.35 | - |
| Zener anisotropy ratio | 2.333 | - |

## 2. Method & Implementation

**Solver:** TensorDEM `IceDEM3D` with 13-neighbour bond network.

**Verification Approach:**
The `affine_patch` function in `src/tensordem/dem3d_lattice_elastic.py` measures the macroscopic stiffness tensor by:
1. Applying small affine displacements for three strain modes (xx, biaxial, shear).
2. Computing the strain energy density using the solver's own bond bookkeeping, restricted to particles with a complete 26-bond neighbourhood ("core" estimator).
3. Inverting the energy-strain relation to extract the stiffness constants.

**Key Implementation Details:**
- The "core" mask selects particles whose full neighbour shell lies inside the specimen, ensuring the bonds-per-volume ratio matches the infinite-lattice value.
- Each bond is weighted by 0.5 per endpoint to avoid double counting.
- The strain probe (1e-6) is small enough that linearization is exact.

**Verification Steps:**
1. Re-ran the benchmark using the original `run.py` script.
2. Compared measured values against the closed-form reference.
3. Checked for tampering (git diff against PR #952).
4. Performed sensitivity analysis (strain and size).

## 3. Parameter Table

| Parameter | Value | Source |
|-----------|-------|--------|
| nx, ny, nz | 7, 7, 7 | case.json |
| radius_m | 0.01 | case.json |
| spacing_m | 0.02 | case.json (2*radius) |
| bond_stiffness_N_per_m | 1000.0 | case.json |
| strain_probe | 1e-6 | case.json |
| rel_tol | 0.02 | case.json |

## 4. Results: Reference vs Measured

| Quantity | Reference (Pa) | Measured (Pa) | Rel. Error | Pass (<2%) |
|----------|----------------|---------------|------------|------------|
| C11 | 216666.67 | 216666.67 | 4.44e-16 | ✓ |
| C12 | 116666.67 | 116666.67 | 1.11e-16 | ✓ |
| C44 | 116666.67 | 116666.67 | 3.33e-16 | ✓ |
| ν | 0.35 | 0.35 | 2.22e-16 | ✓ |
| Zener | 2.333 | 2.333 | 4.44e-16 | ✓ |

**Error Analysis:**
All relative errors are at machine precision (~1e-16), which is expected for:
- Small strain (1e-6) ensuring linearization is exact.
- Simple lattice geometry where the energy sum is computed exactly.
- Core estimator selecting particles with identical environment to the infinite lattice.

**Key Finding:** The Cauchy relation `C12 = C44` holds to machine precision, confirming the central-force nature of the bond network.

## 5. Convergence & Sensitivity

**Strain Sensitivity:**
Tested strains from 1e-8 to 1e-4. All results show relative errors < 1e-15, confirming linear elasticity behavior across the tested range.

| Strain | C11 (Pa) | Rel. Error |
|--------|----------|------------|
| 1e-8 | 216666.67 | 4.44e-16 |
| 1e-7 | 216666.67 | 2.22e-16 |
| 1e-6 | 216666.67 | 4.44e-16 |
| 1e-5 | 216666.67 | 2.22e-16 |
| 1e-4 | 216666.67 | 1.11e-16 |

**Size Sensitivity:**
Tested specimen sizes from 5×5×5 to 11×11×11. All results show relative errors < 1e-15, confirming the core estimator is size-independent (as long as a core exists).

| Size | C11 (Pa) | Rel. Error |
|------|----------|------------|
| 5×5×5 | 216666.67 | 4.44e-16 |
| 7×7×7 | 216666.67 | 4.44e-16 |
| 9×9×9 | 216666.67 | 2.22e-16 |
| 11×11×11 | 216666.67 | 4.44e-16 |

## 6. Failure Modes & Artifacts

**Failure Modes:**
- **Small specimen:** If the specimen is too small (< 3×3×3), the core estimator may have zero particles, causing a ValueError.
- **Large strain:** For strains > 1e-3, nonlinear effects may appear, but the current implementation uses small-strain linearization.
- **Bond network mismatch:** If the bond set used by the solver differs from the 13-neighbour set assumed in the analytic derivation, errors would appear.

**Artifacts:**
- `benchmarks/DEM-3D-LATTICE-ELASTICITY/results.json`: Raw benchmark results.
- `benchmarks/DEM-3D-LATTICE-ELASTICITY/verdict.json`: PASS/FAIL summary.
- `benchmarks/DEM-3D-LATTICE-ELASTICITY/cubic_lattice_validation.json`: Validation artifact.
- `benchmarks/DEM-3D-LATTICE-ELASTICITY/audit.json`: Independent audit report.
- `benchmarks/DEM-3D-LATTICE-ELASTICITY/stiffness_comparison.png`: Comparison plot.

**Tamper Check:**
No tampering detected. Files are new (added in PR #952). Tolerances are 2% for Cij and 1e-9 for nu/Zener. Measured values match reference to machine precision.

**Conclusion:**
The benchmark PASS. The TensorDEM affine_patch implementation correctly reproduces the Cauchy-Born elastic constants of the 13-neighbour box lattice to machine precision.
