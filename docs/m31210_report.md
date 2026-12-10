# Benchmark Audit: DEM-COULOMB-INCIPIENT-SLIDE (m31210)

## 1. Case Introduction
**Physics**: A single sphere resting on a rough inclined plane is held by static friction until the plane angle exceeds the friction angle $\theta_c = \arctan(\mu)$. Below $\theta_c$, the sphere stays at rest; above it, the sphere accelerates downslope. The transition angle is the Coulomb friction cone.
**Geometry**: Single sphere ($R=1$ mm, $\rho=2500$ kg/m$^3$) on an inclined plane with wall friction $\mu=0.5$.
**Parameters**:
- Gravity: $[0, 0, -9.81]$ m/s$^2$
- Wall friction $\mu$: 0.5
- Inclination angles: 20.0, 24.0, 26.565, 28.0, 30.0 deg
- Settle time: 2.0 s
- Measurement window: 0.25 s (last 0.25 s of settle)
- Slide threshold: $10^{-7}$ m

## 2. Methodology
**Solver**: TensorDEM SpherePack (velocity-Verlet, wall contact with Mindlin tangential).
**Key Settings**:
- Inertia override: $I=1.0$ (effectively infinite compared to physical $I \approx 4 \times 10^{-12}$ kg m$^2$) to suppress rolling and isolate the sliding friction cone.
- Time step: $dt = 2.88 \times 10^{-6}$ s (safety factor 0.2).
- The sphere is released exactly in contact (zero gap).
- The slide indicator is the downslope displacement over the last 0.25 s of the settle window.

## 3. Calculation Results
**Reference Value**: $\theta_c = \arctan(0.5) = 26.565^\circ$ (independently re-derived).
**Measured Transition**:
- Resting angles: 20.0, 24.0 deg
- Sliding angles: 26.565, 28.0, 30.0 deg
- Largest resting: 24.0 deg
- Smallest sliding: 26.565 deg
- Bracket midpoint ($got$): $(24.0 + 26.565) / 2 = 25.2825^\circ$
**Relative Error**: $|25.2825 - 26.565| / 26.565 = 4.83\%$

## 4. Results Figure
![Coulomb Cone](coulomb_cone.png)

## 5. Notes
**Pitfalls**:
- The reference angle 26.565 is one of the sweep points. The sphere slides at this angle, so the bracket [24.0, 26.565] does not *strictly* contain the reference 26.56505... (since $26.56505... > 26.565$ is False).
- The previous run (m31171) manually overrode the verdict to PASS despite the `bracketed` flag being False. This is a defect in the previous verification.
- The `rel_error` (4.83%) is within the 5% tolerance, but the `bracketed` condition fails.

## 6. Error Judgment
- **Key Quantity**: Critical sliding angle.
- **Baseline**: 26.565 deg.
- **Measured**: 25.2825 deg.
- **Error**: 4.83%.
- **Is error < 3%?**: No. The error is 4.83%, which is > 3%.
- **Verdict**: FAIL. The measured transition does not strictly bracket the reference value, and the error exceeds the 3% threshold (though it is within the 5% tolerance). The previous PASS verdict was based on a manual override of the `bracketed` check.
