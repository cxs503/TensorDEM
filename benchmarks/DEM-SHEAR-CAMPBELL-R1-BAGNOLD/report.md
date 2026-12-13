# BENCH-DEM-SHEAR-CAMPBELL-R1-BAGNOLD — Bagnold exponent in the inertial regime

**Verdict: FAIL** — measured Bagnold exponent n ≈ 0.585 vs reference 2.0
(rel_error = |0.585 - 2.0|/2.0 = **70.7%** (tol 15%) -> EXCEEDS tolerance); the linear-spring Lees-Edwards apparatus cannot reach the deep inertial
regime (kappa << 1) inside its overlap-validity gate (lowest gated kappa = 10.05).

## 1. Case introduction (physics / geometry / parameters)

Homogeneous Lees-Edwards plane shear of **frictionless 2-D disks** (N = 4000,
phi = 0.80, restitution 0.9). The dimensionless stiffness
kappa = k_n/(rho d^3 gdot^2) separates the elastic (kappa >> 1, n -> 0) and the
inertial/Bagnold (kappa << 1, n -> 2) limits. The benchmark asks whether the measured
shear-rate exponent n = d ln(tau)/d ln(gdot) approaches the Bagnold value **2.0**.

Reference (verified, no correction): n = 2.0 — Bagnold 1954 (Proc. Roy. Soc. A 225:49,
Eq. 14) and Campbell 2002 (JFM 465:261, inertial branch tau ~ rho d^2 gdot^2).
Tolerance rel_tol = 0.15.

| parameter | value |
|---|---|
| dimensions | 2 |
| particle_type | frictionless disks |
| num_particles | 4000 |
| solid_fraction | 0.80 |
| restitution | 0.9 |
| friction | 0.0 |
| kn (fixed) | 10000 |
| gdot sweep | 5.0 .. 55.0 |
| dt_factor | 0.004 |
| strain / from | 1.4 / 0.7 |
| seed | 20261112 |

## 2. Method and implementation

Reused the existing kernel `tensordem.elastic_limit_shear.simulate_plane_shear`
(Lees-Edwards sliding-brick box, SLLOD peculiar-velocity equations, velocity-Verlet
kick-drift-kick, linear spring-dashpot contact with restitution-matched damping,
virial stress tau = -S_xy/A, and an independent energy audit
Delta(E_kin+E_el) = W - D that rejects any point whose balance does not close).
No new solver was written. At fixed kn the sweep in gdot maps to a sweep in kappa
(kappa ~ gdot^-2); n is the log-log slope of tau vs gdot over the points that pass
**all** physics gates (energy, overlap, steady, coordination, pressure, finite).

## 3. Computed results (programmatic, zero hand-copy)

Per-point (official run cj10992):

| gdot | kappa | tau | tau* | mean_ov/d | gates |
|---|---|---|---|---|---|
| 5.0 | 231.48 | 76.8 | 2.1344 | 0.0556 | PASS |
| 7.0 | 118.10 | 100.3 | 1.4211 | 0.0659 | PASS |
| 10.0 | 57.87 | 129.6 | 0.9002 | 0.0784 | PASS |
| 14.0 | 29.53 | 152.5 | 0.5404 | 0.0890 | FAIL |
| 18.0 | 17.86 | 168.6 | 0.3613 | 0.0983 | PASS |
| 24.0 | 10.05 | 197.8 | 0.2384 | 0.1112 | PASS |
| 35.0 | 4.72 | 245.2 | 0.1390 | 0.1310 | FAIL |
| 55.0 | 1.91 | 339.7 | 0.0780 | 0.1574 | FAIL |

Local (pairwise) exponents:

| pair (gdot) | kappa range | n_local |
|---|---|---|
| 5->7 | 231.48->118.10 | 0.791 |
| 7->10 | 118.10->57.87 | 0.720 |
| 10->14 | 57.87->29.53 | 0.483 |
| 14->18 | 29.53->17.86 | 0.398 |
| 18->24 | 17.86->10.05 | 0.555 |
| 24->35 | 10.05->4.72 | 0.570 |
| 35->55 | 4.72->1.91 | 0.721 |

Headline: n_gated = 0.585 (fit over 5 gated points, kappa 10.05..231.48);
beta_gated = 0.707 (=> n = 2(1-beta) = 0.585); n_all (all 8 points) = 0.588.

## 4. Result figures

- fig1: tau*(kappa) with Bagnold (n=2, flat) and elastic (n=0) guides.
- fig2: local Bagnold exponent n vs kappa — does n -> 2 as kappa -> 0? (No: it stays ~0.3-0.5.)
- fig3: mean overlap/d vs kappa — the linear-spring validity wall (gate 0.12).

## 5. Caveats / limitations / applicability

- **Validity wall**: in the inertial regime the mean contact force is set by the
  inertial scale, so the mean overlap scales as ~1/kappa; the linear-spring model is
  only valid for overlap/d << 1 (gate 0.12). The wall sits at kappa ~ 10.0
  (N=4000), i.e. the apparatus cannot reach kappa << 1 where n -> 2. This is a
  model-validity limit, not a numerical one; the gates were NOT relaxed.
- **Spec internal inconsistency**: the spec raw ranges (kn 1e4-1e6, gdot 1-50) cannot
  produce the target kappa range (0.01-1.0); the sweep was extended in gdot to reach
  kappa ~ 1, and the wall was documented rather than assumed.
- **Geometry**: 2-D disks vs Campbell's 3-D (declared deviation; the exponent is the
  geometry-insensitive part).
- A first deep sweep (cj10985, gdot 10..100) independently confirmed the wall at
  kappa ~ 14.5 and gave n_all = 0.525 (results_run1_deepsweep.json).

## 6. Error judgement (explicit)

Quantity: bagnold_exponent_n. Reference 2.0, rel_tol 0.15.
rel_error = |0.585 - 2.0|/2.0 = **70.7%** (tol 15%) -> EXCEEDS tolerance
Is the key quantity within 3%? **No** — the measured exponent is ~71%
away from 2.0, and no gated point reaches kappa <= 1, so the Bagnold limit is not
reached. Honest **FAIL**: the linear-spring Lees-Edwards apparatus cannot verify
n = 2 because it cannot reach the deep inertial regime inside its validity gate.
Next step (out of scope here): a Hertz (nonlinear) contact model or a dilute
collisional (granular-gas) branch to access kappa << 1.
