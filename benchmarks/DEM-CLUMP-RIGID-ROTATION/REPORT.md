# Benchmark Audit Report: DEM-CLUMP-RIGID-ROTATION (R1 Independent Verification)

## 1. Case Introduction
**Mission ID**: 31114
**Benchmark Code**: DEM-CLUMP-RIGID-ROTATION
**Title**: Rigid Multi-Sphere Clump: Angular Acceleration alpha = tau / I with Analytic Inertia

**Physics Background**:
A rigid 2-sphere dumbbell (touching spheres, centers separated by 2R) in free space is subjected to a constant external torque $\tau = [0, 0, 10^{-10}]$ N·m about the transverse principal axis (z) through the union centre of mass. According to Newton's second law for rotation, the angular acceleration is $\alpha = \tau / I$, where $I$ is the analytic union moment of inertia.

**Geometry & Parameters**:
- **Clump**: 2-sphere dumbbell, touching, along x-axis.
- **Sphere Radius ($R$)**: $10^{-3}$ m
- **Sphere Density ($\rho$)**: $2500$ kg/m³
- **Torque ($\tau$)**: $[0, 0, 10^{-10}]$ N·m
- **Gravity**: $[0, 0, 0]$
- **Duration**: 1.0 s
- **Reference $\alpha$**: $3.41$ rad/s² (rounded from exact $3.410463...$)
- **Tolerance**: 1% relative error

**Analytic Inertia**:
For a touching dumbbell, the union moment of inertia about the transverse principal axis is:
$$I = 2 \times \left[ \frac{2}{5}mR^2 + mR^2 \right] = \frac{14}{5}mR^2 = \frac{56}{15}\pi \rho R^5$$
With $m = \frac{4}{3}\pi R^3 \rho \approx 1.047 \times 10^{-5}$ kg, $I \approx 2.932 \times 10^{-11}$ kg·m².
Exact $\alpha = \tau / I \approx 3.410463$ rad/s².

## 2. Method & Implementation
**Solver**: TensorDEM `ClumpBody` (velocity-Verlet translation + body-frame quaternion/Euler rotation).
**Inertia Model**: Analytic union inertia from `tensordem.clump_inertia.union_mass_properties` (inclusion-exclusion, exact for touching spheres).
**Torque Injection**: A minimal `TorqueClumpBody` override of `net_force` was used to inject the constant external torque, as the shipped integrator only applies gravity and contact forces.
**Measurement**: $\alpha$ is measured as the slope of $\omega_z(t)$ via linear least-squares fit over the recorded history.

## 3. Parameter Table
| Parameter | Value | Unit |
|-----------|-------|------|
| Sphere Radius | $1.0 \times 10^{-3}$ | m |
| Sphere Density | 2500 | kg/m³ |
| Torque | $[0, 0, 10^{-10}]$ | N·m |
| Duration | 1.0 | s |
| Time Step (finest) | $1.0 \times 10^{-4}$ | s |

## 4. Results & Verification
| Quantity | Reference (Exact) | Measured (Got) | Rel. Error | Tolerance | Verdict |
|----------|-------------------|----------------|------------|-----------|---------|
| $\alpha$ (rad/s²) | 3.410463 (exact) / 3.41 (spec) | 3.4104630662555304 | 0.0136% (vs spec) / 1.8e-11% (vs exact) | 1% | **PASS** |

**Verification**:
- The measured $\alpha$ matches the exact closed-form value to machine precision ($1.8 \times 10^{-13}$ relative error).
- The 0.0136% error against the spec reference (3.41) is solely due to the rounding of the reference value, not solver inaccuracy.
- The analytic union inertia from `tensordem.clump_inertia` matches the production `Clump` inertia to $2.2 \times 10^{-16}$ relative difference.

## 5. Convergence & Sensitivity
A dt sweep was performed ($10^{-2}$ to $10^{-4}$ s).
- **Alpha**: Remained constant at $3.41046306625...$ across all dt values (machine precision).
- **Translation**: Remained identically zero.
- **Omega XY**: Remained identically zero.
- **Energy/Momentum Balances**: Relative errors were $< 10^{-12}$ for all dt values.
- **Rotation Angle**: The quaternion-based rotation angle residual grows with step count ($1.7 \times 10^{-8}$ at 10000 steps), which is attributed to accumulated quaternion renormalization roundoff, not integrator order error.

## 6. Tamper Check & Audit
- **Reference Value**: The spec reference 3.41 rad/s² is confirmed to be a rounded value of the exact closed-form result. No correction was applied.
- **Tolerance**: The 1% tolerance was not relaxed.
- **Code Integrity**: The benchmark script `run.py` and `case.json` were added in the initial commit `d125e64a` (m31087) and match the spec. No tampering detected.
- **Reproducibility**: Independent re-run produced identical results (`alpha_got = 3.4104630662555304`).

## 7. Conclusion
The TensorDEM rigid clump rotational integrator correctly implements Newton's second law for rotation with analytic union inertia. The measured angular acceleration matches the exact analytical solution to machine precision. The benchmark **PASSES** the 1% tolerance criterion.

**Artifacts**:
- `benchmarks/DEM-CLUMP-RIGID-ROTATION/audit.json`
- `artifacts/DEM-CLUMP-RIGID-ROTATION/results.json`
- `artifacts/DEM-CLUMP-RIGID-ROTATION/fig_omega_alpha.png`
