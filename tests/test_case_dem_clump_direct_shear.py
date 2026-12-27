"""Regression tests for the DEM-CLUMP-DIRECT-SHEAR benchmark device (m35618).

R1 (m35562) failed because the top platen of the direct-shear cell was a
74 mm box centred on the 80 mm shear box: after a shear displacement of
~0.9 * bed_height it no longer covered the bed, so the load servo drove the
platen through the particles and the floor (G1 validity sigma -> 0 for every
ladder point).

These tests pin the geometric and contact invariants of the fixed device:
  * the platen spans the whole box footprint (x and y) for every displacement
    of the full shear stroke, and starts above the bed;
  * a clump that sits in the box stays in contact with the platen at the end
    of the stroke (i.e. the platen still carries normal load after sliding by
    the maximum shear displacement).
"""
import importlib.util
import os

import numpy as np

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_RUN = os.path.join(_REPO, "benchmarks", "DEM-CLUMP-DIRECT-SHEAR", "run.py")


def _load_bench():
    spec = importlib.util.spec_from_file_location("dem_clump_direct_shear_run", _RUN)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_platen_covers_box_for_full_shear_stroke():
    mod = _load_bench()
    box = np.array([0.08, 0.064, 0.08])
    bed_top = 0.072
    max_disp = 1.5 * bed_top
    obstacles, platen, idx = mod.build_obstacles(
        box, bed_top, 0.5, max_displacement=max_disp
    )
    assert obstacles[idx] is platen
    # initial position: platen bottom face above the bed surface
    assert platen.lo[2] >= bed_top
    # the platen must cover the whole box footprint for every displacement d
    for d in np.linspace(0.0, max_disp, 7):
        lo_x = platen.center[0] - platen.half[0] + d
        hi_x = platen.center[0] + platen.half[0] + d
        assert lo_x <= 0.0 + 1e-9, (d, lo_x)
        assert hi_x >= box[0] - 1e-9, (d, hi_x)
        assert platen.lo[1] <= mod.R and platen.hi[1] >= box[1] - mod.R
    # the platen is wide enough that no member sphere can reach an x-edge
    assert platen.half[0] >= box[0] / 2.0 + max_disp


def test_platen_still_carries_load_at_end_of_stroke():
    mod = _load_bench()
    from tensordem.contact.clump_contact import ContactParams
    from tensordem.particle.clump_dem import ClumpDEM

    box = np.array([0.08, 0.064, 0.08])
    bed_top = 2.0 * mod.R
    max_disp = 1.5 * bed_top
    obstacles, platen, idx = mod.build_obstacles(
        box, bed_top, 0.5, max_displacement=max_disp
    )
    # single clump centred on the box floor, under the platen
    pos = np.array([[box[0] / 2.0, box[1] / 2.0, mod.R + 1e-5]])
    quat = np.array([[1.0, 0.0, 0.0, 0.0]])
    params = ContactParams(kn=1e5, kt_ratio=0.5, zeta=0.358, mu=0.5, mu_roll=0.05)
    sim = ClumpDEM([mod.make_particle()], pos, quat, obstacles=obstacles,
                   params=params, dt=2.542e-5)
    # platen bottom face just below the clump top (small normal overlap)
    platen.center[2] = (2.0 * mod.R + 1e-5 - 2e-4) + mod.PLATEN_HALF_Z
    # slide the platen by the maximum stroke displacement and step once
    platen.center[0] += max_disp
    platen.velocity[:] = [0.05, 0.0, 0.0]
    c = sim.step()
    plate_kind = 1 + idx
    pm = c["kind"] == plate_kind
    assert pm.any(), "platen lost contact at the end of the shear stroke"
    assert float(c["fn"][pm].sum()) > 0.0
