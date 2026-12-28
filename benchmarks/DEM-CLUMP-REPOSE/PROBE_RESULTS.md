# DEM-CLUMP-REPOSE (m35698 R1) — mu_roll probe results (block-drop, n=512)

Probe job cj16438 (node m22, 2.6 min). Protocol: block-drop (release-box
collapse), kn=150, dt=5e-4, mu=0.5, rolling_model=coulomb, rolling_lever=com,
quiescence gate 0.01 m/s. All runs quiesced.

| shape    | mu_roll | n     | angle_profile [deg] | angle_hull [deg] | quiesced | wall [s] |
|----------|---------|-------|---------------------|------------------|----------|----------|
| dumbbell | 0.4     | 512   | 14.16               | n/a              | true     | 23.3     |
| dumbbell | 0.6     | 512   | 14.63               | n/a              | true     | 23.3     |
| dumbbell | 0.8     | 512   | 14.63               | n/a              | true     | 23.2     |
| sphere   | 0.4     | 512   | 17.77               | n/a              | true     | 12.1     |
| sphere   | 0.6     | 512   | 18.31               | n/a              | true     | 12.3     |
| sphere   | 0.8     | 512   | 18.06               | n/a              | true     | 12.2     |

## Key findings
1. **The clump (dumbbell) repose angle is LOWER than the sphere baseline**
   (14.6 vs 18.1 deg at mu_roll=0.6). This is the OPPOSITE of the expected
   non-spherical shape effect (the 30 deg clump reference assumes the clump is
   HIGHER than the ~22 deg sphere).
2. **mu_roll has little effect** on either angle (dumbbell 14.16->14.63 over
   mu_roll 0.4->0.8; sphere 17.77->18.31). Rolling resistance is not a strong
   lever for this geometry/protocol.
3. **angle_hull is n/a** for all runs: the convex-hull cross-check found no
   valid long slanted edge, i.e. the settled heap is not a clean cone (flat /
   irregular flank). The primary profile fit is the only estimator.
4. Finite-size: the angle rises strongly with n (n=512 -> n=5000 adds ~6-7 deg
   for the clump, per R1 m31746: 21.16 deg at n=5000, mu_roll=0.3).

## Implication for the n=5000 full run
Extrapolating the finite-size trend, the clump at n=5000 is expected ~21-22 deg
(mu_roll 0.4-0.8), i.e. ~28-30% below the 30 deg reference -> likely FAIL.
The sphere at n=5000 is expected ~22-24 deg (near the 22 deg reference).

The full n=5000 run (cj16440, mu_roll=0.6) is in flight to confirm.
