# TensorDEM polygon CPU v1

Dependency-free ECMAScript module for Node and browser CPU simulation.
Run `node web/cpu/polygon.test.mjs` from this checkout.

```js
import {body,overlap,resolve,advance} from './web/cpu/polygon.mjs';
const a=body(1,[[0,0],[1,0],[1,1],[0,1]],500);
const b=body(2,[[.99,.1],[2,0],[2,1],[.99,.8]],500);
a.vx=1;
const p=overlap(a,b);
if(p)resolve(a,b,p,{stiffness:1e6,damping:.2,friction:.15});
for(const r of [a,b])advance(r,.001);
```

SI. Supply finite convex CCW vertices without repeated endpoint and mass per
area (kg/m²). The mutable world ring drives SAT and rendering. The normal points
from a towards b. Spin is CCW. Positive overlap yields a single shared clipped
support witness. Forces include effective-mass damping, regularised sliding
friction and optional external normal compliance (m/N). Advance once after
accumulating forces. Recompute the sweep every step. The plane split takes a
unit normal and world offset, gives both children the parent velocity field,
and leaves replacement and failure criteria to the caller.

Tests check the rotated square against √2−1.1 m, sweep versus all pairs,
momentum and dissipation, and rigid partition invariants. TensorShip includes
a cross-check of penetration only against src/tensordem/polygon_contact.py.
Separated distances, Python witness equivalence, tangential memory, cohesion,
continuous collision detection and 3D rafting are outside this implementation.
Validate timestep against the smallest mass and contact stiffness in each use.

## Polygon interface bonds v1

Run `node web/cpu/bonds.test.mjs`. See that file for a two-cell load test.
This is a polygon extension of TensorDEM's irreversible tensile/shear
bond and failure ledger approach. It has rotating shared faces and differs
from the PyTorch bonded disk lattice. The public API is `lattice(cells,
{h,modulus,strength})`, then `applyBonds(graph, stepNumber, allowDamage)`.
Use touching, counterclockwise cells, zero initial angles and unique IDs.
Match opposite edge endpoints on a micrometre grid. The caller supplies
normal repulsion throughout using polygon overlap and resolve. Apply
sliding friction after rupture. A new force step consumes and resets any
externally supplied positive bending stress `edge.bending` in Pa.

The co-rotated interface frame resolves midpoint separation into opening
and slip. Positive opening stiffness is EA/L, slip stiffness 0.4 EA/L,
relative rotation stiffness EA b²/(12 L), b edge length, A = b h and L the
normal centroid separation. The signed axial stress plus maximum rotational
fibre stress plus imposed flexure gives the tensile demand after clipping
at zero. Combine its strength ratio and the shear ratio by Euclidean norm.
At utilization 1, damage begins. Softening ends at 1.65 by default. With
maximum historical utilization r and endpoint f the intermediate damage
is f(r−1)/(r(f−1)). Unloading preserves damage. On rupture remove that
edge once and recompute the surviving connected components. No impulses,
deletion, or healing. All cells retain their own mass and velocity.

The in-plane damage work estimate sums undamaged strain energy times
each damage increment. It excludes external bending, kinetic, friction
and damping work. The two-cell test integrates a triangular pure opening
law with known 1000 J area and checks the damage estimate within 8 J.
Other checks cover rigid rotation/spin, balanced force and moment, shear,
crack closure, load reversal, disabling damage and a redundant load path.
This demonstration has mesh-dependent paths and uncalibrated parameters.
It cannot establish an ice fracture energy or a predictive fragment size.

### contact-cpu/1

Create a private `history = new Map()` per run. Use `contacts(dt,{history})` on every step, then register `edge(liveBond)` or `pair(a,b,mu)` once per pair, assemble external forces, call `solve()` once, then advance non-fixed bodies. Endpoints are two half springs on an intact interface. Other convex contacts use one SAT witness. SI effective mass includes rotation and fixed supports. The projected normal impulses solve backward Euler for a unilateral Kelvin–Voigt law. Friction is bounded by the current Coulomb cone. No post-step speed clamp. `change` is the final sweep's largest impulse update in N s, not a force error. The history keeps the square root of stiffness times elastic compression, capped by the current geometric gap on reuse. Store only what the closing velocity has charged. `loss` sums nonnegative impulse work less the change in elastic energy over active rows. `defect` sums negative discrepancies separately. Gap and feature resets, changes of law, bonds and support reactions are excluded. It is not a closed system energy budget.

Run `node --test web/cpu/*.test.mjs`. Tests include a closed-form implicit impact, fixed wall, opening, edge symmetry, momentum and friction. Check time step, iterations, penetration and work for each application. This soft contact law is not calibrated to any particular ice.

### prism-cpu/1

`activate(body,h,water)` promotes a detached, unfixed polygon to a homogeneous prism. Use `buoyancy(body)`, `polyhedron(body.upper,body.lower)`, `intersect(A,B)`, `solver.add(a,b,witness)`, then `advancePrism(body,dt)`. Vertices in matched cyclic order. Spatial rows use a frictionless normal, world inverse inertia and one shared clipped witness, including skew edge contacts. A planar partner constrains vertical DOFs. Use unique contact history keys across different laws. World angular momentum is advanced by torque, attitude by an exponential rotation. Hydrostatics use three integration columns per polygon fan triangle and exact wet length within each column. No fluid solver, waves, entrainment or calibrated ice drag. The single-witness approximation is not a full multi-point contact manifold.

Node 24.22.3 prism tests include upright hydrostatic equilibrium, restoring torque, angular momentum, separation in z, long face clipping and a finite-duration numerical capsize example. The 2 m square, 0.5 m thick, density 900 kg/m³ in 1000 kg/m³ water with a prescribed 40 kN downward load and −40 kN m torque for 0.1 s crosses 90° at 0.3975 s for both 2.5 and 1.25 ms steps. This is a numerical regression, not measured ice behaviour.

### Reusable contacts CPU v2

Pass a dedicated array as `pool` to contacts(dt, {pool,history}) and reuse it at the next step. Rows and witnesses expire at the next call using that array. Keep history separate. The usual fresh-row path is available by omitting pool. At 32 or more pooled constraints the iteration packs planar normal rows and endpoint velocities into Float64 buffers. Mixed spatial and friction rows exchange both endpoints with the same buffer in the original Gauss-Seidel order. The material, unilateral condition and iteration count are unchanged. Polygon body reserves velocity and bounding box fields to keep solver shapes stable.

Run `node --test --test-isolation=none web/cpu/*.test.mjs`. Node 24.22.3 passed 18 tests including exact comparison to the unpooled path across 65, 33, 6 and 102 mixed contacts. In an exploratory 6 s TensorShip continuous ice run (82bd749 integration plus pool, 576 cells, step 2.5 ms) the impulse 241571.72190585305 N s and 58 break events matched the baseline. Host time varied, use the downstream harness for controlled timing. This checks implementation equivalence, not fracture calibration.

### Implicit elastic endpoint in contact-cpu/3

The final optional argument to add(a,b,p,mu,weight,key,port) is a normal elastic response for endpoint a. For spatial frictionless rows the port supplies effective inverse mass in kg⁻¹ and speed() in m/s, and accepts apply(signedImpulse) in N s. Positive speed closes the contact. The solver applies the negative of the normal impulse increment and re-reads the shared trial state on every sweep. The external deformation is relative to rigid motion. Material damping still references the original rigid mass. Omit port to use the prior law. The caller owns prediction and finalization as well as any position correction.

Node 24.22.3 passed 19 checks with node --test --test-isolation=none web/cpu/*.test.mjs. The analytic scalar two-body contact checks the updated impulse, equal and opposite reactions and clearing of stale response on pool reuse. This does not establish crack path convergence.

### Rigid components, prism-cpu/2 and polygon-bonds-cpu/2

`compound(parts,h,water,settlement=0)` activates two or more previously planar free polygons of equal areal density. Supply a disconnected island of coplanar cells after a planar step, with loads cleared. This projects the velocities onto a rigid twist at the common centre of mass, conserves linear and vertical angular momentum, uses exact rotated polygon mass moments plus parallel axes and reports the lost kinetic energy in projectionLoss (J). Settlement is positive down. No external placement work is included. A single free cell still uses activate.

Children keep their original convex surfaces and mass. Apply buoyancy and pressure on each child, then call gather(group) once. Refer SAT contacts to `child.carrier ?? child` with separate material keys per child pair. Skip self contacts and internal edge springs. Advance each group once via advancePrism. Never step a child separately. applyBonds skips locked internal pairs and retains their topology and damage. The rigid projection excludes further internal fracture, slip or bond energy evolution. Breaking an external constraint and seating a group in its surroundings remain application decisions.

Node v24.22.3, `node --test --test-isolation=none web/cpu/*.test.mjs`. Tests include a nonconvex L with an empty corner, off-centre reactions, wet equilibrium, rotated unequal cells, force and moment transfer, and momentum conservation. For 1 s of uniform free fall without fluid, a semi-implicit step gives position errors 0.04905, 0.024525, 0.0122625 m at 10, 5 and 2.5 ms. This checks integration order without claiming ice validation.

### Coherent sweep and endpoint reuse

polygon-cpu/3 accepts optional run-owned scratch in candidates(bodies,visit,scratch). Bodies have unique IDs. A coherent sweep retains the previous ordering and handles membership changes and large reversals. contact-cpu/4 predicts each distinct endpoint once on the packed path. The non-pooled scalar path is retained. Use a separate contact pool and scratch per run. The callback order and solver law are unchanged.

Reproduce the 576-cell synthetic contact comparison from the repository root with Node v24.22.3

```sh
mkdir -p /tmp/dem-old35
git show e962ed4:web/cpu/polygon.mjs > /tmp/dem-old35/polygon.mjs
git show e962ed4:web/cpu/contact.mjs > /tmp/dem-old35/contact.mjs
node web/cpu/sweep-bench.mjs /tmp/dem-old35
```

Seven alternating pairs of 60 frames, two warm-up pairs, six sweeps maximum. Each pair checks the final forces and moments, solver diagnostics and total row count for exact equality. The timing arrays contain wall and process CPU milliseconds. Shared-host timings are noisy and exclude the other solvers.

All 25 CPU tests passed. On a shared Xeon Platinum 8573C, one alternating run measured medians of 915 vs 1220 ms wall and 1100 vs 1267 ms CPU. An earlier timing-only experiment reversed the wall ordering (878 vs 672 ms). Treat this as a reproducibility fixture, with no guaranteed speedup.

contact-cpu/5 corrects a v4 packed predictor ordering error for free 3D endpoints. Copy yaw speed into the shared sweep buffer after the full inverse inertia has acted on external torque. The off-axis torque test fails on 689baca and matches the scalar path exactly on v5. All 26 CPU checks passed under Node v24.22.3.

### Spatial cohesive seams, polygon-bonds-cpu/3

For two newly released independent prisms sharing a surviving lattice edge,
call `bindSpatial(edge)` once after seating both with `activate`. Accumulate
`applyBonds(graph, step, allowDamage)` before external loads and
`advancePrism`. Skip other contact laws for each live spatial pair. On
failure allow contact immediately. Do not use a rigid carrier for these cells.

The reference rectangle has the original edge length and thickness at the
mean of the two seated edge centres. Damage history survives transfer, but
planar prestress is reset. The isotropic vector spring layer uses kn/area
for all three directions, including compression (unlike the planar law).
For a pure relative rotation q about the edge, the restoring moment is
kn h² sin(q)/12. Four Gauss points transfer equal opposite forces through
common witnesses, with damping based on their relative velocities.
At all four corners, combine positive tensile traction and shear magnitude
normalised by the two strengths in quadrature. The maximum drives the
existing irreversible softening rule. g.spatialWork (J) counts only additional
spatial damage, separately from planar g.work. Spatial event.work sums both
for that edge. Each secondary event contains upper-face coordinates in 3D.
The angle field is relative plate tilt (radians), not total relative yaw.

Run `node --test --test-isolation=none web/cpu/*.test.mjs` from the root.
On Node 24.22.3 the suite passes 31 checks. The two 450 kg unit prisms
(0.5 m thick, modulus 20 MPa) match the analytical moment and energy at
0.01 rad within 1e-7 SI. The axial oscillator displacement error at 10 ms
drops by >3.9× per halving of 0.2 ms and is below 1e-8 m at 0.05 ms.
Also tested common rotation, dissipation, torque balance, mixed loading,
unloading, separation and geometric recontact. Explicit integration requires
step refinement per case. No pressure-dependent crushing, continuum
fracture energy regularisation, sub-cell cracks or ice calibration.

### Planar preload transfer, polygon-bonds-cpu/4

Call `const pre = capturePlanar(edge)` after advancing the planar geometry
and before activating either prism. Seat both and call
`bindSpatial(edge, pre)` once. Omitting pre keeps the v3 stress-free
reference. The short-lived handle belongs to that edge and damage state.
The caller must not advance the material between capture and activation.

Symmetric material offsets leave the common witness fixed. In the seated
local frame the initial jump at normalized length coordinate u is
`n (max(0,dn) − u L Δyaw/2) + t (kt/kn) ds`. Integration recovers the
damaged tensile and signed shear resultants and the signed yaw couple.
No planar compression, dashpot force or unsigned plate stress is imported.
The spatial shear law is stiffer. Matching shear force removes
`(1−damage) kt (1−kt/kn) ds²/2` joules. Inspect edge.spatial.transfer
for before_J, after_J, removed_J, tension_N, shear_N and yaw_Nm.
That difference is separate from damage work. This is a constitutive
handover, without conservation of the entire sheet energy.

Run `node --test --test-isolation=none web/cpu/*.test.mjs`. Node 24.22.3
passed 32 tests, including comparison of actual spatial and planar forces,
couple and elastic energy to 1e−7 SI on a damaged, translated pair under
both closure and opening. No tank or full-scale validation.

### Vertical ligaments, internal bending and finite travel

polygon-bonds-cpu/5 accepts optional e.transverse, the signed undamaged
vertical shear traction in Pa from an external plate. It enters the shear
failure norm in quadrature. The plate owns its applied forces and damage
energy while attached. Set e.transverse each step if using this input.

For a released pair use bindSpatial(e, pre, mode) with a v4 planar history
captured before seating. Omit mode for the original v4 response. Pass a
signed upward displacement jump and energy as {vertical,energy} to restore
transverse slip. Its spring stiffness must match the intact fraction of kn.
Alternatively pass {angle,energy} for a surviving hinge. A linear normal
gap through the thickness with endpoint magnitude
sqrt(6 energy/((1−damage)kn)) gives the transferred elastic energy.
These modes are orthogonal to planar opening, tangential slip and yaw.
Read vertical_J or bending_J on spatial.transfer. The angle selects sign
only. This is an energy-equivalent bending mode without exact preservation
of a continuum moment tensor. The v4 planar shear conversion still has
its own separate energy difference.

contact-cpu/6 supports optional positive or zero travel (m) in contacts
or as the final argument of add. The normal impulse is constrained also
by v_close ≤ max(0,travel−depth)/dt using the same effective inverse mass
including the elastic port. An already compressed stop arrests further
closure without imposing separation. In a multi-contact sweep, later rows
can disturb earlier ones. Recheck the accepted geometry and monitor the
last impulse change. This option does not guarantee zero overlap.

Node 24.22.3 passed 36 tests with
`node --test --test-isolation=none web/cpu/*.test.mjs`. Checks include
both signs of transferred energy modes, independently integrated energy,
moment and force, invalid history, softening and the 0.4 m/s closure limit
at 1 mm remaining travel over 2.5 ms in packed and scalar contact sweeps.
No laboratory validation of plate damage or crushing parameters.

## Discrete surface energy gate, polygon-bonds-cpu/6

Pass positive Gc in J/m² to lattice() to opt into brittle cuts with two
conditions. Omit Gc for the v5 maximum-history softening curve. A cut
requires both mixed stress utilization > 1 and available elastic energy
at least Gc times thickness times edge length (one projected crack area).
For a shared plate, supply `applyBonds(g,step,true,cutEnergy)` with a
callback returning released plate energy in J for the given link ID.
The callback must exclude stencils removed by earlier accepted cuts.
Traversal is by bond insertion order. This sequential law can depend on
ordering in competing crack clusters. Blocked links remain elastic
and are tested again even if stress drops below the historical maximum.
Spatial joints exclude mean compression from the driving budget.

Each accepted event records release.surface_J, plate_J, bond_J,
excluded_J and surplus_J. The surplus includes any discarded compressive
energy. A coupled caller can return part of it as kinetic energy and
must account for the rest. The sum of g.work and g.spatialWork covers
only the bond portion. g.fracture tracks the projected area, surface
cost, aggregate plate loss, surplus and number of blocked evaluations.
The fixed-pose gate does not represent a measured material toughness,
a mesh-independent crack trajectory or a complete contact energy budget.

Run `node --test --test-isolation=none web/cpu/*.test.mjs` with Node
24.22.3. All 39 tests passed. In uniaxial extension, splitting a 1 m
joint of thickness 0.5 m into 1, 2, 4 or 8 segments costs 1500 J at
Gc=3000 J/m². Refining 10 to 1000 loading increments reduces overshoot.
The spatial test excludes 12500 J of compressive energy and verifies
that a secondary cut charges its 2000 J area cost exactly once.
