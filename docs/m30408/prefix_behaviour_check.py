#!/usr/bin/env python
"""m30408 -- *pre-fix* behaviour evidence.

Extracts the pre-fix contact model (``git show HEAD:src/tensordem/...``) into a
throw-away package and runs the three probes that the regression tests in
``tests/test_shear_cell_macro_friction_m30408.py`` pin down, so the report can
state what the old code did (the "fails before the fix" half of the
regression evidence).

    PYTHONPATH=src python3 docs/m30408/prefix_behaviour_check.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
R = 0.005
DT = 2.542e-05
KN = 1.0e5


def materialise_prefix_code(dst):
    """Copy the current src tree and overwrite the two patched files with HEAD."""
    shutil.copytree(os.path.join(REPO, "src"), dst,
                    ignore=shutil.ignore_patterns("__pycache__"))
    for rel in ("tensordem/shear_cell.py", "tensordem/granular3d_core.py"):
        blob = subprocess.check_output(
            ["git", "-C", REPO, "show", "HEAD:src/" + rel], text=True)
        with open(os.path.join(dst, rel), "w") as fh:
            fh.write(blob)
    return dst


def main():
    tmp = tempfile.mkdtemp(prefix="prefix_src_")
    shutil.rmtree(tmp)
    materialise_prefix_code(tmp)
    out = {}
    script = r'''
import json, math, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
from tensordem.shear_cell import ShearCellCase, _plane_contact, _WallState

R = 0.005; DT = 2.542e-05; KN = 1.0e5
FLOOR_N = np.array([0.0, 0.0, 1.0]); ORIGIN = np.zeros(3)

def case(**kw):
    base = dict(mu=0.5, mu_rolling=0.05, radius=R, density=2500.0, kn=KN,
                kt_ratio=0.5, restitution=0.3)
    base.update(kw)
    return ShearCellCase(**base)

# --- probe 1: a grain that rolls without slipping on the floor --------------
def roll(c, n_steps=200, v=0.05):
    pos = np.array([[0.0, 0.0, R - 1.0e-4]]); vel = np.array([[v, 0.0, 0.0]])
    omega = np.array([[0.0, v / R, 0.0]]); st = _WallState(); hist = []
    for _ in range(n_steps):
        vel[:] = (v, 0.0, 0.0); omega[:] = (0.0, v / R, 0.0)
        f, _t, fn = _plane_contact(c, pos, vel, omega, st, FLOOR_N, ORIGIN,
                                   np.zeros(3), c.mu, c.mu_rolling, DT)
        hist.append(float(f[0, 0]))
    return hist, float(np.asarray(fn).ravel()[0])

hist, fn = roll(case())
out = {"rolling_grain_friction_N": hist[-1], "mu_fn_N": 0.5 * fn,
       "rolling_grain_saturated_coulomb": abs(hist[-1]) > 0.9 * 0.5 * fn}

# --- probe 2: the undamped tangential contact oscillation ------------------
def osc(c, n_steps=600):
    mass = c.mass; z = R - 1.0e-4
    pos = np.array([[0.0, 0.0, z]]); vel = np.array([[0.05, 0.0, 0.0]])
    omega = np.zeros((1, 3)); st = _WallState(); hist = []
    for _ in range(n_steps):
        f, _t, _fn = _plane_contact(c, pos, vel, omega, st, FLOOR_N, ORIGIN,
                                    np.zeros(3), c.mu, 0.0, DT)
        hist.append(abs(float(f[0, 0])))
        vel[0, 2] = 0.0; pos[0, 2] = z
        vel[0, 0] += f[0, 0] / mass * DT; pos[0, 0] += vel[0, 0] * DT
    return np.asarray(hist)

h = osc(case(mu_rolling=0.0))
out["undamped_osc_tail_over_head"] = float(h[-h.size // 4:].max() / h[:h.size // 4].max())

# --- probe 3: the point sampler on an aliased signal ------------------------
block = 25; amp = 300.0; true_mean = 1000.0
point, blocks = [], []
for _ in range(200):
    vals = [true_mean + amp * math.cos(2.0 * math.pi * s / block) for s in range(block)]
    point.append(vals[0]); blocks.append(float(np.mean(vals)))
out["point_sampler_bias"] = abs(float(np.mean(point)) - true_mean)
out["block_sampler_bias"] = abs(float(np.mean(blocks)) - true_mean)

print(json.dumps(out))
'''
    res = subprocess.run([sys.executable, "-c", script, tmp],
                         capture_output=True, text=True, timeout=600)
    if res.returncode != 0:
        print("probe failed:", res.stderr[-2000:])
        return 1
    out = json.loads(res.stdout.strip().splitlines()[-1])
    out["source"] = "git HEAD (pre-fix) src/tensordem/{shear_cell,granular3d_core}.py"
    print(json.dumps(out, indent=2))
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "prefix_behaviour.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())