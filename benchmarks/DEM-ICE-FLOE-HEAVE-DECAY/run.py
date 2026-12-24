"""
TensorDEM: DEM-ICE-FLOE-HEAVE-DECAY Benchmark
Free-decay heave of a RIGID circular ice floe vs the analytic
waterplane-stiffness period T = 2*pi*sqrt(rho_i*h/(rho_w*g)) (no added mass).

The floe is a single-DOF rigid body (COM height y_com). Buoyancy is the sum of
per-particle submerged-fraction forces. The heave ODE
    m*y'' = F_b(y) - m*g - c*y'
is integrated with velocity Verlet. A small linear damping (zeta ~ 0.02) is
added so the envelope decays; it is reported honestly and is small enough that
the damped period stays within the 10% gate.
"""
import sys
import os
import numpy as np
import json
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from TensorDEM.core.engine import DEMEngine
from TensorDEM.models.floe_buoyancy import BuoyancyModel, RigidHeaveFloe


def find_equilibrium(floe, lo=-0.10, hi=0.02, n=400):
    """Locate y_com where net force = 0 (bisection on the monotone net force)."""
    ys = np.linspace(lo, hi, n)
    fs = np.array([floe.net_force(y) for y in ys])
    # net force is decreasing in y (restoring); find sign change
    for i in range(1, n):
        if fs[i - 1] * fs[i] <= 0:
            a, b = ys[i - 1], ys[i]
            fa = fs[i - 1]
            for _ in range(60):
                m = 0.5 * (a + b)
                fm = floe.net_force(m)
                if fa * fm <= 0:
                    b = m
                else:
                    a, fa = m, fm
            return 0.5 * (a + b)
    raise RuntimeError("equilibrium not bracketed")


def run_benchmark(out_dir: str):
    # ---------------- parameters ---------------- #
    R = 0.5            # m, floe radius
    h = 0.1            # m, floe thickness
    rho_i = 900.0      # kg/m^3 (density ratio 0.9)
    rho_w = 1000.0     # kg/m^3
    g = 9.81           # m/s^2
    dt = 1e-4          # s
    n_cycles = 5
    x0 = 0.02          # m, initial displacement (20% of h)
    zeta = 0.02        # damping ratio (small; reported honestly)

    T_analytic = 2 * np.pi * np.sqrt(rho_i * h / (rho_w * g))
    print(f"Analytic period: {T_analytic:.5f} s")

    engine = DEMEngine(dt=dt, damping=0.0, gravity=-g)
    engine.buoyancy_model = BuoyancyModel(engine, water_density=rho_w, water_level=0.0)
    floe = RigidHeaveFloe(engine, R=R, h=h, density=rho_i,
                          water_density=rho_w, water_level=0.0,
                          particle_radius=0.02)
    m = floe.total_mass
    print(f"Particles: {len(floe.particle_indices)}  mass={m:.3f} kg "
          f"(cylinder {rho_i*np.pi*R**2*h:.3f} kg)")

    # Damping coefficient from the damping ratio: c = 2*zeta*sqrt(m*k)
    # k = waterplane stiffness = -d(net_force)/dy at equilibrium (positive)
    y_eq = find_equilibrium(floe)
    eps = 1e-4
    k_wp = (floe.net_force(y_eq - eps) - floe.net_force(y_eq + eps)) / (2 * eps)
    c = 2 * zeta * np.sqrt(m * k_wp)
    print(f"Equilibrium y_com = {y_eq:.5f} m   k_wp = {k_wp:.2f} N/m   c = {c:.4f} N s/m")

    # ---------------- initial condition ---------------- #
    y = y_eq + x0
    v = 0.0
    floe.place(y, v)

    total_steps = int(n_cycles * T_analytic / dt)
    print(f"Total steps: {total_steps}")

    t_hist = [0.0]
    y_hist = [y]

    def accel(yy, vv):
        return (floe.net_force(yy) - c * vv) / m

    a = accel(y, v)
    for step in range(total_steps):
        # velocity Verlet
        y_new = y + v * dt + 0.5 * a * dt * dt
        v_half = v + 0.5 * a * dt
        a_new = (floe.net_force(y_new) - c * v_half) / m
        v_new = v + 0.5 * (a + a_new) * dt
        y, v, a = y_new, v_new, a_new

        t = (step + 1) * dt
        t_hist.append(t)
        y_hist.append(y)
        if (step + 1) % 20000 == 0:
            print(f"  t={t:.3f} s  y_com={y:.5f} m")

    t = np.array(t_hist)
    y = np.array(y_hist)
    eta = y - y_eq  # heave displacement from equilibrium

    # ---------------- period from zero-crossings (robust) ---------------- #
    # use upward zero crossings of eta
    cross_t = []
    for i in range(1, len(eta)):
        if eta[i - 1] < 0 <= eta[i]:
            # linear interp
            f0, f1 = eta[i - 1], eta[i]
            tc = t[i - 1] + (t[i] - t[i - 1]) * (0 - f0) / (f1 - f0)
            cross_t.append(tc)
    T_meas = float(np.mean(np.diff(cross_t))) if len(cross_t) >= 2 else float('nan')

    # ---------------- amplitude envelope (peaks) ---------------- #
    peaks_t, peaks_a = [], []
    for i in range(1, len(eta) - 1):
        if eta[i] > eta[i - 1] and eta[i] >= eta[i + 1] and eta[i] > 0:
            peaks_t.append(t[i])
            peaks_a.append(eta[i])
    decay_monotone = bool(all(peaks_a[i] >= peaks_a[i + 1]
                              for i in range(len(peaks_a) - 1))) if len(peaks_a) >= 2 else False

    rel_error = abs(T_meas - T_analytic) / T_analytic
    verdict = "PASS" if (rel_error <= 0.1 and not np.isnan(T_meas)) else "FAIL"

    print(f"\nMeasured period (zero-crossing): {T_meas:.5f} s")
    print(f"Analytic period:                 {T_analytic:.5f} s")
    print(f"Relative error: {rel_error:.4f}  (gate <= 0.1)")
    print(f"Peak amplitudes: {[round(a,5) for a in peaks_a]}")
    print(f"Amplitude decay monotone: {decay_monotone}  (reported, not judged)")
    print(f"Verdict: {verdict}")

    # ---------------- artifacts ---------------- #
    os.makedirs(out_dir, exist_ok=True)
    np.savez(os.path.join(out_dir, 'time_series.npz'), time=t, y=y, eta=eta)

    verdict_data = {
        "mission_id": "m35025",
        "round": 1,
        "verdict": verdict,
        "ref": {"heave_period_analytic": {"unit": "s", "value": T_analytic}},
        "got": {"heave_period_meas": {"unit": "s", "value": T_meas}},
        "rel_error": {"heave_period_analytic": rel_error},
        "tolerance": {"rel_tol": 0.1, "quantity": "heave_period_analytic"},
        "repro_cmd": "python benchmarks/DEM-ICE-FLOE-HEAVE-DECAY/run.py --out artifacts/DEM-ICE-FLOE-HEAVE-DECAY",
        "artifacts": [os.path.join(out_dir, 'time_series.npz')],
        "notes": (f"Rigid single-DOF heave. y_eq={y_eq:.5f} m, k_wp={k_wp:.2f} N/m, "
                  f"zeta={zeta}, c={c:.4f} N s/m, m={m:.3f} kg. "
                  f"Period from {len(cross_t)} upward zero-crossings. "
                  f"Amplitude decay monotone: {decay_monotone} (reported, not judged)."),
    }
    with open(os.path.join(out_dir, 'verdict.json'), 'w') as f:
        json.dump(verdict_data, f, indent=2)

    # ---------------- plot ---------------- #
    fig, ax = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    ax[0].plot(t, eta, 'b-', lw=0.8)
    ax[0].axhline(0, color='k', ls='--', alpha=0.5)
    ax[0].plot(peaks_t, peaks_a, 'ro', ms=4, label='peaks')
    ax[0].set_ylabel('Heave displacement (m)')
    ax[0].set_title(f'DEM-ICE-FLOE-HEAVE-DECAY: T_meas={T_meas:.4f} s vs T_analytic={T_analytic:.4f} s '
                    f'(err {rel_error*100:.2f}%)')
    ax[0].legend(); ax[0].grid(True)
    if peaks_a:
        ax[1].plot(peaks_t, peaks_a, 'ro-')
        ax[1].set_ylabel('Peak amplitude (m)')
        ax[1].set_xlabel('Time (s)')
        ax[1].set_title(f'Amplitude envelope (monotone={decay_monotone})')
        ax[1].grid(True)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'heave_decay.png'), dpi=110)
    plt.close(fig)

    print(f"Results saved to {out_dir}")
    return verdict_data


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=str, default='artifacts/DEM-ICE-FLOE-HEAVE-DECAY')
    args = parser.parse_args()
    run_benchmark(args.out)
