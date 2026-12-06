"""Determinism probe for the bed preparation (m30408).

Runs the bed preparation several times *inside one process* and prints the
hash of the initial lattice and of the settled bed, so that a divergence can
be localised (initial lattice vs. settling loop).
"""
import hashlib
import sys

import numpy as np

from tensordem.shear_cell import ShearCellCase, prepare_bed

case = ShearCellCase(mu=0.5, mu_rolling=0.05, seed=6107, consol_time=0.04,
                     normal_stress=4000.0, tangential_damping_match_normal=True,
                     wall_spin_friction=False, sample_mode="block",
                     box_width=0.080, box_depth=0.064, fill_height=0.080)
for i in range(3):
    bed = prepare_bed(case)
    h = hashlib.md5(np.ascontiguousarray(bed["pos"], dtype=np.float64).tobytes()).hexdigest()[:16]
    print("run %d: settle_steps=%d packing=%.12f bed_top=%.12f pos_hash=%s"
          % (i, bed["steps"], bed["packing_fraction"], bed["bed_top"], h))
    sys.stdout.flush()