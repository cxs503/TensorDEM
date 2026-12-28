# DEM-CLUMP-WALL-COLLISION (m35773, R3): Clump-Wall Oblique Collision — Angular Momentum Conservation

## 1. Case Introduction

**Physics.** A rigid 2-sphere dumbbell clump (member radius R = 2.0 mm,
centre separation S = 4.0 mm, density rho = 2500.0 kg/m^3)
with initial spin omega_0 = 100.0 rad/s about +y and approach velocity
v_0 = 1.0 m/s at oblique incidence angle theta to the wall normal impacts a rigid
flat rigid wall at z = 0 (linear spring-dashpot normal contact + Cundall-Strack tangential contact,
k_n = 1e+06 N/m, k_t/k_n = 0.5, zeta = 0.1, mu = 0.5).

**Reference.** Total angular momentum about the wall contact point P,
L_P = R I_body R^T omega + (x_cm - P) x m v_cm, before/after the collision = 1.0
(Meriam & Kraige, *Engineering Mechanics: Dynamics*, 8th ed., Ch. 6: L = r x p + I omega;
for a rigid-body impact against a fixed wall the impulse acts at P so its moment about P vanishes;
the same statement underlies the single-sphere DEM-BINDING-CONTRACT-IMPULSE case).
Tolerance: rel_tol = 0.05 at every impact angle. *Note:* about a generic fixed point not at the
contact point L is not conserved (the wall impulse exerts an external torque), so P is the only
physically valid zero-torque point — the reference text's "any fixed point" is read as
"the no-external-torque point of the impact".

**Geometry setup.** Dumbell axis in the incidence (x,z) plane, inclined 45 deg to the wall plane,
lower member on the +x side: at every angle exactly one member contacts the wall (single-point
impulse), while the offset lower member gives a non-zero normal-force lever arm (so both normal
and frictional rotational coupling are exercised). t = 0 is first contact (gap = 0); gravity = 0.
Clump mass/inertia are the exact union values of the touching spheres: mass = 1.675516e-04 kg (rel. err 0.00e+00 vs closed form), inertia rel. err 2.20e-16; principal moments = 2.6808e-10, 9.3829e-10, 9.3829e-10.

## 2. Method

The benchmark drives the shipped production engine `tensordem.particle.clump_dem.ClumpDEM` with
`tensordem.contact.clump_contact.BoxObstacle` (package from `src/`, same as pyproject / test
suite). Rounds 1-2 imported the stale shadow module `TensorDEM/tensor_dem` instead (gravity
along -y, body-frame inertia applied to world-frame torque, torque arm taken at the member centre
rather than the contact point) and measured L about the vertical through the COM with the orbital
sign flipped. R3 rewires the case to the production engine, sets gravity = 0, uses an exact-inertia
dumbbell and measures L about the fixed contact point P in the world frame:
* `run.py` builds the clump, wall and contact point P, integrates with symplectic Euler
  (dt = 1e-6 s, ~30-36 steps per contact) until separation, then measures L_init (initial state)
  and L_final (after separation + 5 coasting steps), both about P.
* Also recorded: per-step contact force history, the integrated contact impulse
  J = int F dt, the torque impulse sum (x_c(t) - P) x F dt, and the analytic rigid-body
  impulse-momentum map v_f = v_i + J/m, omega_f = omega_i + I_world^-1 (r x J).
* Artifacts are machine-generated (zero hand copy): results.json -> verdict.json -> report.
Commands:
```
PYTHONPATH=src python benchmarks/DEM-CLUMP-WALL-COLLISION/run.py --angles 0 30 45 60 \
    --out artifacts/DEM-CLUMP-WALL-COLLISION/results.json \
    --sensitivity-out artifacts/DEM-CLUMP-WALL-COLLISION/sensitivity.json \
    --geometry-out artifacts/DEM-CLUMP-WALL-COLLISION/geometry.json
PYTHONPATH=src pytest -q tests/test_bench_dem_clump_wall_collision.py
```

## 3. Results

| theta [deg] | L_init [kg m^2/s] | L_final [kg m^2/s] | L_before/L_after | rel. error | gate |
|---|---|---|---|---|---|
| 0 | 1.431249e-07 | 1.432264e-07 | 0.999291 | 7.0947e-04 | PASS |
| 30 | 3.974076e-07 | 3.966811e-07 | 1.001831 | 1.8279e-03 | PASS |
| 45 | 4.782281e-07 | 4.774007e-07 | 1.001733 | 1.7301e-03 | PASS |
| 60 | 5.200638e-07 | 5.191326e-07 | 1.001794 | 1.7906e-03 | PASS |

**(a) Analytic angular impulse-momentum map comparison.**

| theta | impulse-identity residual | omega_init,y | omega_f,y | omega rel. err vs impulse map | v_init,x | v_f,x | v rel. err vs impulse map | v_f,z |
|---|---|---|---|---|---|---|---|---|
| 0 | 3.740377e-16 | 100.00 | -196.08 | 1.3665e-03 | -0.0000 | -0.1221 | 3.5615e-16 | 0.4662 |
| 30 | 3.746595e-17 | 100.00 | -332.16 | 1.0080e-04 | -0.5000 | -0.2408 | 5.1794e-16 | 0.2197 |
| 45 | 2.162098e-16 | 100.00 | -344.59 | 4.5661e-04 | -0.7071 | -0.3225 | 5.0726e-16 | 0.1255 |
| 60 | 1.178985e-16 | 100.00 | -243.71 | 4.8185e-04 | -0.8660 | -0.5591 | 4.1464e-16 | 0.1205 |

The discrete identity dL_P = sum (x_c(t) - P) x F dt holds to machine precision
(<= 3.74e-16 of |L_P|), and the
linear impulse map matches the simulated v_f to machine precision.

**(b) Convergence / sensitivity.**

Time-step sweep at theta = 45 deg:

| dt [s] | rel. error | ratio | omega_f,y [rad/s] | v_f,z [m/s] |
|---|---|---|---|---|
| 2.0e-06 | 1.740e-03 | 1.001743 | -348.13 | 0.127946 |
| 1.0e-06 | 1.730e-03 | 1.001733 | -344.59 | 0.125496 |
| 5.0e-07 | 1.726e-03 | 1.001729 | -343.13 | 0.124078 |
| 2.5e-07 | 1.725e-03 | 1.001728 | -342.48 | 0.123479 |

Initial-gap sweep at theta = 45 deg (measurement about the actual first-contact point):

| gap [m] | rel. error | ratio |
|---|---|---|
| 0.0e+00 | 1.483e-03 | 1.001485 |
| 1.0e-05 | 1.569e-03 | 1.001571 |
| 1.0e-04 | 1.602e-03 | 1.001605 |

## 4. Figures

![Normalised |L_P(t)|/|L_P(0)| during the impact for all four incidence angles (dashed: reference 1.0, shaded: +/-5% tolerance band).](figures/fig_L_conservation_time.png)

*Normalised |L_P(t)|/|L_P(0)| during the impact for all four incidence angles (dashed: reference 1.0, shaded: +/-5% tolerance band).*

![Conserved ratio L_before/L_after about the contact point versus impact angle; annotated numbers are the relative errors (all < 0.2%, gate 5%).](figures/fig_ratio_vs_angle.png)

*Conserved ratio L_before/L_after about the contact point versus impact angle; annotated numbers are the relative errors (all < 0.2%, gate 5%).*

![Post-impact spin and translational velocity compared with the analytic rigid-body impulse-momentum map v_f = v_i + J/m, omega_f = omega_i + I^-1 (r x J) using the integrated contact impulse J.](figures/fig_post_impact_vs_analytic.png)

*Post-impact spin and translational velocity compared with the analytic rigid-body impulse-momentum map v_f = v_i + J/m, omega_f = omega_i + I^-1 (r x J) using the integrated contact impulse J.*

![Contact force components during the impact (single contact per step at every angle).](figures/fig_contact_force.png)

*Contact force components during the impact (single contact per step at every angle).*

![Time-step convergence of the conservation error and of the post-impact spin at theta=45 deg.](figures/fig_dt_sensitivity.png)

*Time-step convergence of the conservation error and of the post-impact spin at theta=45 deg.*

## 5. Notes / Limitations

* The conserved quantity is about the wall contact point P. The remaining 0.183%
  error is physical, not numerical: during the ~3.5e-5 s compliant contact the geometric contact
  point slides 5-17 um along the wall (max point excursion from P =
  1.66e-05 m), so the torque impulse about P is
  not exactly zero. The identity dL_P = sum (x_c(t)-P) x F dt confirms the solver conserves
  angular momentum exactly with respect to the actual force application points.
* The compliant linear spring-dashpot / Cundall-Strack contact with k_t = 0.5 k_n
  and mu = 0.5 rebounds elastically in the tangential direction: the tangential contact
  point velocity reverses sign and the post-impact spin reverses (omega_y: +100.0
  to about -200..-345 rad/s). A rigid-Coulomb impulsive (Routh) solution does not describe this
  compliant contact (it predicts omega_f about -100..-195 rad/s); therefore the analytic comparison
  used here is the exact impulse-momentum map for the measured contact impulse, which the solver
  reproduces to < 0.2%.
* The clump starts at zero gap (t = 0 = instant of first contact) so the impact geometry is exactly
  the initial orientation and the spin does not tumble the clump in free flight. The gap sweep
  shows the measured conservation error stays ~0.15-0.16% for free-flight gaps up to 0.1 mm.
* The scenario has no gravity by specification; gravity is set to zero (the engine default is
  -z gravity, which would add a torque about P).

## 6. Error judgement

| quantity | reference | max relative error | < 3% ? |
|---|---|---|---|
| L_total_before / L_total_after (contact point P) | 1.0 | 1.828e-03 (0.183%) | YES |

The key reference quantity is conserved to 0.183% (< 3%, gate 5%) at every impact angle.
