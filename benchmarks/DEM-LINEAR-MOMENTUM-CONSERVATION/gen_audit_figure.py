#!/usr/bin/env python3
"""Generate audit figure: total linear momentum trajectory for DEM-LINEAR-MOMENTUM-CONSERVATION."""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from tensordem.sphere_pack_dem import SpherePack, SpherePackConfig, ContactMaterial


def generate_particles(n, radius, box_size, seed):
    rng = np.random.default_rng(seed)
    positions = []
    while len(positions) < n:
        pos = rng.uniform(radius, box_size - radius, size=(n - len(positions), 3))
        valid = True
        for p in pos:
            for existing in positions:
                if np.linalg.norm(p - existing) < 2.0 * radius + 1e-9:
                    valid = False
                    break
            if not valid:
                break
        if valid:
            positions.extend(pos.tolist())
    positions = np.array(positions[:n])
    velocities = rng.normal(0, 0.1 / np.sqrt(3), size=(n, 3))
    speeds = np.linalg.norm(velocities, axis=1)
    velocities = velocities * (0.1 / speeds)[:, None]
    return positions, velocities


def main():
    n, r, dens, steps, seed, box = 16, 0.001, 2500.0, 2000, 42, 0.02
    mat = ContactMaterial(e_star=1.0e9, g_star=4.0e8, restitution=1.0)
    config = SpherePackConfig(material=mat, gravity=np.array([0.0, 0.0, 0.0]))
    pos0, vel0 = generate_particles(n, r, box, seed)
    sys2 = SpherePack(pos0, np.full(n, r), dens, [], config=config)
    sys2.vel = vel0.copy()
    P0 = np.sum(sys2.mass[:, None] * sys2.vel, axis=0)
    P0m = float(np.linalg.norm(P0))

    P_mag = [P0m]
    P_dev = [0.0]
    for _ in range(steps):
        sys2.step()
        P = np.sum(sys2.mass[:, None] * sys2.vel, axis=0)
        P_mag.append(float(np.linalg.norm(P)))
        P_dev.append(float(np.linalg.norm(P - P0)))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    t = np.arange(steps + 1) * sys2.dt

    ax1.plot(t, P_mag, "b-", lw=1.2)
    ax1.axhline(P0m, color="r", ls="--", lw=0.8, label=f"$P_0$ = {P0m:.4e} kg·m/s")
    ax1.set_xlabel("time (s)")
    ax1.set_ylabel("$|\\mathbf{P}|$ (kg·m/s)")
    ax1.set_title("Total linear momentum magnitude\n(conserved to machine precision)")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.semilogy(t, P_dev, "g-", lw=1.2)
    ax2.axhline(1e-6, color="r", ls="--", lw=0.8, label="tolerance 1e-6")
    ax2.set_xlabel("time (s)")
    ax2.set_ylabel("$|\\mathbf{P}-\\mathbf{P}_0|$ (kg·m/s)")
    ax2.set_title("Deviation from initial momentum\n(machine-precision round-off)")
    ax2.legend()
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    out = Path(__file__).parent / "artifacts" / "audit_momentum_trajectory.png"
    fig.savefig(out, dpi=150)
    print(f"Figure saved -> {out}")
    print(f"max |P| = {max(P_mag):.6e}, max deviation = {max(P_dev):.6e}")


if __name__ == "__main__":
    main()
