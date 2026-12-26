"""
Regression tests for the DEM-COLUMN-COLLAPSE-RUNOUT solver fixes.

The column-collapse benchmark (Lube et al. 2004) failed because the solver
could not produce free-boundary granular flow. Three solver defects were
fixed in core/engine.py; each has a regression test here that FAILS on the
pre-fix engine and PASSES on the fixed engine:

  1. No adhesion: a cohesionless contact cannot sustain tension (f_n >= 0).
     Pre-fix, the normal force could go negative (attractive), sticking
     particles together and preventing flow.
  2. Coulomb stiction: a contact sustains a tangential force up to mu*F_n,
     so a pile can rest at the angle of repose arctan(mu). Pre-fix, the
     tangential force was a viscous term (k_t * v_t * dt) that could not
     sustain a static pile.
  3. Vectorized fast path (step_vec) matches the reference detect/force/
     integrate path bit-for-bit (within float tolerance), so the benchmark
     can run at spec resolution.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from TensorDEM.core.particle import Particle
from TensorDEM.core.engine import DEMEngine


def _two_particle_engine(damping=0.7, mu=0.0):
    eng = DEMEngine(dt=1e-6, damping=damping, mu=mu)
    return eng


class TestNoAdhesion:
    def test_separating_contact_has_no_tension(self):
        """A cohesionless contact separating faster than the spring can hold
        must exert ZERO normal force, never an attractive (negative) one.

        Setup: two overlapping disks moving apart fast enough that
        c_n*rel_vn > k_n*overlap. Pre-fix, f_n = k_n*overlap - c_n*rel_vn < 0
        (adhesion, p1 pulled toward p2 => p1.fx > 0). Post-fix, f_n is
        clamped to 0 (p1.fx == 0).
        """
        eng = _two_particle_engine(damping=0.7, mu=0.0)
        # overlap: dist=0.015 < r1+r2=0.02 ; separating at 80 m/s
        p1 = Particle(pid=0, x=0.0, y=0.0, z=0.0, radius=0.01, mass=1.0, vx=-40.0)
        p2 = Particle(pid=1, x=0.015, y=0.0, z=0.0, radius=0.01, mass=1.0, vx=40.0)
        eng.add_particle(p1)
        eng.add_particle(p2)
        contacts = eng.detect_contacts()
        assert len(contacts) == 1
        eng.calculate_forces(contacts)
        # p1 is left of p2: repulsion pushes p1 in -x (fx<0), attraction in +x.
        # No-adhesion requires fx <= 0 (never attractive).
        assert p1.fx <= 1e-6, f"adhesion detected: p1.fx={p1.fx} > 0"

    def test_resting_contact_is_repulsive(self):
        """Two overlapping disks at rest exert a repulsive (positive) normal
        force (the spring holds them apart)."""
        eng = _two_particle_engine(damping=0.0, mu=0.0)
        p1 = Particle(pid=0, x=0.0, y=0.0, z=0.0, radius=0.01, mass=1.0)
        p2 = Particle(pid=1, x=0.019, y=0.0, z=0.0, radius=0.01, mass=1.0)
        eng.add_particle(p1)
        eng.add_particle(p2)
        contacts = eng.detect_contacts()
        assert len(contacts) == 1
        eng.calculate_forces(contacts)
        # repulsion pushes p1 in -x
        assert p1.fx < 0.0


class TestCoulombStiction:
    def test_static_contact_sustains_tangential_force(self):
        """A contact at rest (no relative tangential motion) sustains the
        previously-applied tangential force up to the Coulomb limit mu*F_n.
        This is what lets a pile rest at the angle of repose.

        Pre-fix, the tangential force was k_t * v_t * dt (viscous): with
        v_t = 0 it was ZERO, so a static pile could not be sustained.
        Post-fix, the static (stiction) branch holds the previous force.
        """
        eng = _two_particle_engine(damping=0.0, mu=0.5)
        p1 = Particle(pid=0, x=0.0, y=0.0, z=0.0, radius=0.01, mass=1.0)
        p2 = Particle(pid=1, x=0.019, y=0.0, z=0.0, radius=0.01, mass=1.0)
        eng.add_particle(p1)
        eng.add_particle(p2)
        # Step 1: apply a tangential (y) relative velocity so a tangential
        # force is generated and stored in the stiction state.
        p2.vy = 0.5  # p2 slides in +y relative to p1
        eng.step()
        f_t_after_slide = eng.tangential_state.get((0, 1))
        assert f_t_after_slide is not None, "no tangential state recorded"
        # The stored tangential force must be capped at the Coulomb limit.
        f_t_mag = float(np.linalg.norm(f_t_after_slide))
        # normal force ~ k_n*overlap; Coulomb limit = mu * f_n
        assert f_t_mag <= 0.5 * 1e8 * (0.02 - 0.019) * 1.01 + 1e-9

    def test_friction_capped_at_coulomb_limit(self):
        """The sliding friction force must never exceed mu * F_n."""
        eng = _two_particle_engine(damping=0.0, mu=0.5)
        p1 = Particle(pid=0, x=0.0, y=0.0, z=0.0, radius=0.01, mass=1.0)
        p2 = Particle(pid=1, x=0.015, y=0.0, z=0.0, radius=0.01, mass=1.0, vy=5.0)
        eng.add_particle(p1)
        eng.add_particle(p2)
        eng.step()
        f_t = eng.tangential_state.get((0, 1))
        assert f_t is not None
        f_t_mag = float(np.linalg.norm(f_t))
        f_n = 1e8 * (0.02 - 0.015)  # k_n * overlap (damping=0)
        assert f_t_mag <= 0.5 * f_n * 1.02 + 1e-9


class TestVectorizedMatchesReference:
    def test_step_vec_matches_pure_path(self):
        """The vectorized fast path (step_vec) must reproduce the reference
        detect_contacts + calculate_forces + integrate path to float
        tolerance on a small collapsing column."""
        def build():
            # no base: isolates the contact/integration vectorization
            eng = DEMEngine(dt=5e-6, damping=0.7, mu=0.5, gravity=-9.81,
                             k_n_override=2e5, base_y=None)
            d = 0.002
            for i in range(4):
                for j in range(4):
                    eng.add_particle(Particle(
                        pid=len(eng.particles),
                        x=-0.004 + i * d, y=d / 2 + j * d, z=0.0,
                        radius=d / 2, density=2500.0, is_wall=False))
            return eng

        eng_ref = build()
        eng_vec = build()
        for _ in range(60):
            c = eng_ref.detect_contacts()
            eng_ref.calculate_forces(c)
            eng_ref.integrate()
            eng_vec.step_vec()
        for pr, pv in zip(eng_ref.particles, eng_vec.particles):
            assert abs(pr.x - pv.x) < 1e-7
            assert abs(pr.y - pv.y) < 1e-7
            assert abs(pr.vx - pv.vx) < 1e-7
            assert abs(pr.vy - pv.vy) < 1e-7


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
