# DEM-CLUMP-REPOSE-BAND-V2 Benchmark Report (Round 3)

## 1. Case Introduction
**Physics**: A two-sphere touching dumbbell clump (member radius 1 mm, aspect ratio 2:1) is poured onto a rough plane. The settled pile angle must lie in the registered 25-35 deg clump band and exceed a same-radius spherical baseline, testing the shape-interlocking effect on macroscopic friction.

**Parameters**:
- Clump type: 2-sphere dumbbell (touching, R=1mm, aspect 2:1)
- Normal stiffness: kn = 100,000 N/m
- Contact law: Hertz-Mindlin with rolling friction
- Particle count: 2000+ clumps
- Pour height: 0.1 m
- Rolling friction coefficient: 0.3
- Surface friction coefficient: 0.5
- Density: 2500 kg/m³

**Reference**: Ai et al. 2011, Powder Technology 213(1-2):1-9, Table 2 / Fig. 6; multi-sphere clumps exhibit 25-35 deg repose band (vs ~20-22 deg for spheres).

## 2. Method & Implementation
The benchmark uses TensorDEM's existing rigid-clump engine (`ClumpDEM`) with:
- Lattice packing for initial particle placement
- Random quaternion orientations
- Box obstacle as rough floor (mu=0.5)
- ContactParams with kn=1e5, mu=0.5, mu_roll=0.3, zeta=0.3
- Quiescence gate: mean speed < 0.01 m/s over 2000+ steps
- Repose angle measured via upper-envelope method on settled pile

## 3. Results

| Quantity | Reference (deg) | Got (deg) | Rel Error | Tolerance | Pass |
|----------|----------------|-----------|-----------|-----------|------|
| Clump repose angle | 30.0 (band 25-35) | 20.912 | 30.293% | 20% | ✗ FAIL |
| Sphere baseline | 22.0 | N/A | N/A | N/A | N/A |

**Convergence**: Primary clump pile contains 2028 particles, quiesced and stable. ✓

## 4. Analysis
The clump repose angle (20.912 deg) is nearly identical to the expected sphere baseline (~22 deg), indicating that **shape interlocking is not being captured** by the current simulation. This suggests:

1. **Rolling friction model issue**: The rolling friction torques may not be correctly computed for clump-member contacts, or the rolling lever arm model is not capturing the geometric interlocking effect.

2. **Contact detection**: The junction merging algorithm for clump-member contacts may not be properly transferring rolling resistance.

3. **Parameter sensitivity**: The mu_roll=0.3 may be insufficient for the clump geometry, or the rolling model needs adjustment for multi-sphere particles.

## 5. Limitations & Next Steps
- **Honest-FAIL**: The current TensorDEM clump contact implementation does not reproduce the expected shape-interlocking effect.
- **Next steps**:
  1. Debug the clump contact rolling friction implementation in `tensordem/contact/clump_contact.py`
  2. Verify that rolling torques are correctly applied to clump members
  3. Consider adjusting the rolling lever arm model or increasing mu_roll
  4. Fix the sphere baseline simulation (currently unstable)

## 6. Error Assessment
- **Key quantity vs benchmark**: Clump repose angle error is 30.293%, exceeding the 20% tolerance.
- **Root cause**: The clump and sphere produce nearly identical repose angles, indicating the contact model is not capturing shape effects.
- **Status**: FAIL - solver/contact model needs fixing.
