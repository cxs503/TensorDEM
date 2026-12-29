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
