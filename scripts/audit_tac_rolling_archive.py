"""TAC-02: bounded CPU audit of historical and canonical rolling laws.

Run from a complete TensorDEM checkout: python scripts/audit_tac_rolling_archive.py
This is a source-pinned numerical diagnostic, not a full DEM benchmark.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import types

import numpy as np

BASE = '232aa6d0a3b897db260894b5a9fcb2b80ea06380'
MERGE = '6ee05ed0dd35770f9fdcaf667a1c7ceab954a01b'
PATH = 'src/tensordem/contact/rolling_static.py'
CANONICAL = '94bf2a548a63555cf30862d6941728bb269feaed'
ARCHIVE = '7f16896624488898c902b847f649d4b498b35060'


def load(ref, path, expected):
    raw = subprocess.check_output(['git', 'show', f'{ref}:{path}'])
    oid = hashlib.sha1(f'blob {len(raw)}\0'.encode() + raw).hexdigest()
    if oid != expected:
        raise ValueError(f'Unexpected source blob: {oid}, expected {expected}')
    mod = types.ModuleType('rolling_audit')
    exec(compile(raw, f'{ref}:{path}', 'exec'), mod.__dict__)
    return mod


def evaluate(base, merged, archive):
    rng = np.random.default_rng(20270102)
    n = 4096
    radius = rng.uniform(0.001, 0.003, n)
    mass = rng.uniform(1e-5, 1e-4, n)
    effective = radius * rng.uniform(1., 4., n)
    inertia = 0.4 * mass * effective**2
    distance = radius * rng.uniform(0.5, 4., n)
    pts = np.column_stack((distance, np.zeros(n), np.zeros(n)))
    com = np.zeros_like(pts)
    w = rng.normal(size=(n, 3)) * 100.
    w[0] = 0.
    force = rng.uniform(0.01, 1., n)
    dt, mu = 5e-5, 0.3
    kwargs = dict(body_mass=mass, body_inertia_mean=inertia)
    old = archive.rolling_lever_arm(pts, com, radius, 'com')
    no_kw = merged.rolling_lever_arm(pts, com, radius, 'com')
    before = base.rolling_lever_arm(pts, com, radius, 'com', **kwargs)
    after = merged.rolling_lever_arm(pts, com, radius, 'com', **kwargs)
    np.testing.assert_array_equal(old, no_kw)
    np.testing.assert_array_equal(before, after)
    ref = np.array([max(math.hypot(*p), math.sqrt(2.5*i/m))
                    for p, i, m in zip(pts, inertia, mass)])
    np.testing.assert_allclose(after, ref, rtol=1e-12, atol=1e-18)
    np.testing.assert_array_equal(merged.rolling_lever_arm(pts, com, radius, 'member', **kwargs), radius)
    old_limit = archive.rolling_limit(mu, old, force)
    new_limit = merged.rolling_limit(mu, after, force)
    base_limit = base.rolling_limit(mu, before, force)
    np.testing.assert_array_equal(base_limit, new_limit)
    np.testing.assert_allclose(new_limit, mu*ref*force, rtol=1e-12, atol=1e-18)
    differences = {}
    for model in ('viscous', 'coulomb'):
        a = archive.rolling_torque(w, old_limit, inertia, dt, model=model)
        b = base.rolling_torque(w, base_limit, inertia, dt, model=model)
        c = merged.rolling_torque(w, new_limit, inertia, dt, model=model)
        np.testing.assert_array_equal(b, c)
        norm = np.linalg.norm(c, axis=1)
        assert np.all(norm <= new_limit*(1+1e-12)+1e-18)
        assert np.all(np.sum(c*w, axis=1) <= 0.)
        assert np.all(c[0] == 0.)
        if model == 'coulomb':
            speed = np.linalg.norm(w, axis=1)
            np.testing.assert_allclose(norm, np.minimum(new_limit, inertia*speed/dt), rtol=1e-12, atol=1e-18)
            next_w = w + c*dt/inertia[:, None]
            assert np.all(np.linalg.norm(next_w, axis=1) <= speed*(1+1e-12)+1e-12)
        differences[model] = int(np.count_nonzero(np.any(a != c, axis=1)))
    return dict(samples=n, seed=20270102, numpy=np.__version__,
                canonical_base_merge_bitwise_equal=True, archived_no_keyword_bitwise_equal=True,
                lever_changed=int(np.count_nonzero(np.abs(after-old)>1e-15)),
                max_lever_ratio=float(np.max(after/old)), torque_changed=differences,
                scientific_acceptance='NOT_ESTABLISHED')


if __name__ == '__main__':
    base = load(BASE, PATH, CANONICAL)
    merged = load(MERGE, PATH, CANONICAL)
    archive = load(BASE, '.stage_diag/'+PATH, ARCHIVE)
    print(json.dumps(evaluate(base, merged, archive), indent=2))
