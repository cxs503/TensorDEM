import sys
sys.path.insert(0, 'src')
import numpy as np
import time
import json
from tensordem.particle.clump import ClumpParticle, SphereMember, equal_volume_sphere
from tensordem.particle.clump_dem import lifted_box_repose
from tensordem.contact.clump_contact import ContactParams

R_CENTRAL = 0.01
R_SAT = 0.005
D_SAT = 0.015
RHO = 2650.0
KN = 1.0e6
ZETA = 0.5
MU_ROLL = 0.0
MU_FLOOR = 0.5
SEED = 20261224
DT = 1.0e-5
Q_TOL = 0.01

BOX_HALF_X = 0.15
SLAB_HALF_Y = 0.0625
WALL_HEIGHT = 1.5
FILL_HEIGHT = 0.15
SETTLE_STEPS = 2000
LIFT_STEPS = 60000
LIFT_SPEED = 0.30
MIN_TAIL = 1500
MAX_TAIL = 150000
PROBE_EVERY = 500

def make_clump():
    return ClumpParticle(
        (SphereMember(np.array([0.0, 0.0, 0.0]), R_CENTRAL),
         SphereMember(np.array([D_SAT, 0.0, 0.0]), R_SAT),
         SphereMember(np.array([0.0, D_SAT, 0.0]), R_SAT),
         SphereMember(np.array([0.0, 0.0, D_SAT]), R_SAT)),
        density=RHO, name="clump-3sat",
    )

# Test with spacing=0.99*ext (~108 particles)
ext = 0.03
spacing = np.array([0.99*ext, 0.99*ext, 0.99*ext])

params = ContactParams(kn=KN, mu=0.6, mu_roll=MU_ROLL, zeta=ZETA,
                       rolling_model="coulomb", rolling_lever="com")

t0 = time.time()
res = lifted_box_repose(
    lambda: make_clump(), seed=SEED, params=params, dt=DT,
    box_half_x=BOX_HALF_X, slab_half_y=SLAB_HALF_Y,
    fill_height=FILL_HEIGHT, wall_height=WALL_HEIGHT,
    wall_mu=MU_FLOOR,
    settle_steps=SETTLE_STEPS, lift_steps=LIFT_STEPS, tail_steps=MAX_TAIL,
    min_tail_steps=MIN_TAIL, max_tail_steps=MAX_TAIL,
    quiescence_mean_speed=Q_TOL, probe_every=PROBE_EVERY,
    spacing=spacing,
)
wall_s = time.time() - t0

print(f"n_particles: {res['n_particles']}")
print(f"steps: {res['steps']}")
print(f"sim_time: {res['time']} s")
print(f"tail_steps_used: {res['tail_steps_used']}")
print(f"quiesced: {res['quiesced']}")
print(f"angle_profile_deg: {res['measurement']['angle_profile_deg']}")
print(f"angle_hull_deg: {res['measurement']['angle_hull_deg']}")
print(f"peak_height: {res['measurement']['peak_height']}")
print(f"max_radius: {res['measurement']['max_radius']}")
print(f"wall_s: {wall_s:.1f} s")

# Save results
with open('artifacts/DEM-CLUMP-REPOSE-FRICTION-SWEEP/test_spacing099.json', 'w') as f:
    json.dump(res, f, indent=2)
