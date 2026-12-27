#!/usr/bin/env python3
"""DEM-PLANE-SHEAR-MUI-3D -- 3-D plane-shear mu(I) benchmark (Lees-Edwards, servo).

Physics
-------
A cubic, gravity-free cell of monodisperse spheres is sheared in the x-y plane
with Lees-Edwards periodic boundaries (periodic in x and z, affine shear image
in y).  The normal stress sigma_yy is held at ``P_target`` by a sampled-data
barostat on ``Ly``; the shear rate follows from the target inertial number,

    gdot = I * sqrt(P/rho) / d ,

so that I = gdot*d/sqrt(P/rho) is *controlled*.  The bulk friction is the
Irving-Kirkwood virial ratio mu_bulk = |sigma_xy| / sigma_yy measured in the
bulk (no walls anywhere in the cell), which is the quantity the Jop et al.
(2006) law mu = mu_s + (mu_2 - mu_s)/(I0/I + 1) predicts.

Reuse
------
Contact detection and contact laws are the TensorDEM 3-D granular kernel
``tensordem.granular3d_core`` (``build_pairs`` + ``contact_forces``: linear
spring-dashpot normal force, Cundall-Strack incremental tangential spring,
optional rolling resistance).  This driver only adds what the kernel does not
ship: the Lees-Edwards image bookkeeping, the normal-stress barostat and the
virial stress estimator.

Usage
-----
    PYTHONPATH=src python benchmarks/DEM-PLANE-SHEAR-MUI-3D/run.py \
        --out artifacts/DEM-PLANE-SHEAR-MUI-3D/results.json

    # one point only (used for the sharded cluster runs)
    PYTHONPATH=src python benchmarks/DEM-PLANE-SHEAR-MUI-3D/run.py \
        --I 0.1 --out artifacts/DEM-PLANE-SHEAR-MUI-3D/point_I0.1.json

    # merge already finished points into results.json
    PYTHONPATH=src python benchmarks/DEM-PLANE-SHEAR-MUI-3D/run.py --collect
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

# Load the TensorDEM 3-D granular kernel straight from its file: the module is
# dependency-light (numpy + scipy cKDTree) and importing it through the
# ``tensordem`` package would pull the whole torch stack in.
import importlib.util  # noqa: E402

_KMOD = ROOT / "src" / "tensordem" / "granular3d_core.py"
_spec = importlib.util.spec_from_file_location("granular3d_core", _KMOD)
_mod = importlib.util.module_from_spec(_spec)
sys.modules["granular3d_core"] = _mod      # dataclasses need the module registered
_spec.loader.exec_module(_mod)
ContactState = _mod.ContactState
Material3D = _mod.Material3D
build_pairs = _mod.build_pairs
contact_forces = _mod.contact_forces

HERE = Path(__file__).resolve().parent
CASE = json.loads((HERE / "case.json").read_text())

# Jop et al. 2006 parameters as stated on the design sheet.
MU_S, MU_2, I0 = 0.32, 0.65, 0.28


def mu_law(I: float) -> float:
    """Jop et al. 2006 mu(I) = mu_s + (mu_2 - mu_s) / (I0/I + 1)."""
    return MU_S + (MU_2 - MU_S) / (I0 / I + 1.0)


# ---------------------------------------------------------------------------
# initial state
# ---------------------------------------------------------------------------
def fcc_packing(n: int, radius: float, a: float, seed: int,
                jitter_frac: float = 5.0e-4) -> tuple[np.ndarray, float]:
    """FCC lattice with random vacancies, jittered, exactly ``n`` spheres.

    The lattice constant ``a`` (metres) fixes the initial density; deleted
    sites (vacancies) bring the count down to ``n``.  No initial overlap as
    long as ``a/sqrt(2) - 2*sqrt(3)*jitter_frac*R > 2R``.
    """
    n_a = int(math.ceil((n / 4.0) ** (1.0 / 3.0)))
    basis = np.array([[0.0, 0.0, 0.0], [0.0, 0.5, 0.5],
                      [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]])
    idx = np.arange(n_a)
    cells = np.stack(np.meshgrid(idx, idx, idx, indexing="ij"), -1).reshape(-1, 3)
    pos = (cells[:, None, :] + basis[None, :, :]).reshape(-1, 3) * a
    rng = np.random.default_rng(seed)
    keep = np.sort(rng.choice(len(pos), size=n, replace=False))
    pos = pos[keep]
    pos = pos + rng.uniform(-jitter_frac, jitter_frac, pos.shape) * radius
    box = n_a * a
    return pos % box, box


# ---------------------------------------------------------------------------
# one shear point
# ---------------------------------------------------------------------------
def simulate_point(I_target: float, *, n_particles: int | None = None,
                   dt_scale: float = 1.0, p_scale: float = 1.0,
                   gamma_pre: float | None = None,
                   gamma_meas: float | None = None,
                   seed: int | None = None, spec_steps: int = 2000,
                   min_pre_steps: int = 8000,
                   log_every: int = 500, tag: str = "") -> dict:
    proto = CASE["resolved_protocol"]
    p = CASE["params"]
    radius = float(proto["radius_m"])
    rho = float(proto["density_kg_m3"])
    kn = float(p["kn"])
    mu_p = float(p["mu_p"])
    restitution = float(p["restitution"])
    n = int(n_particles or p["n_particles"])
    seed = int(seed if seed is not None else p["seed"])
    P_t = float(proto["pressure_target_Pa"]) * p_scale
    gamma_pre = float(gamma_pre if gamma_pre is not None else 2.0)
    gamma_meas = float(gamma_meas if gamma_meas is not None else 1.0)

    mat = Material3D(radius=radius, density=rho, mu=mu_p, mu_rolling=0.0,
                     restitution=restitution, kn=kn, kt_ratio=0.5,
                     gravity=0.0, tangential_damping_match_normal=True)
    dt = mat.timestep * dt_scale
    d = 2.0 * radius
    mass, inertia = mat.mass, mat.inertia
    sqrt_pr = math.sqrt(P_t / rho)
    gdot = I_target * sqrt_pr / d
    strain_step = gdot * dt
    n_pre = max(int(round(gamma_pre / strain_step)), min_pre_steps)  # >= consolidation
    n_meas = max(spec_steps, int(round(gamma_meas / strain_step)))
    n_total = n_pre + n_meas

    # sampled-data barostat: ramp mode while the bed is unstressed, then a
    # regression-slope gain on ln P vs compressive strain
    n_ctl, ctl_skip = 100, 20          # short interval while the bed is unstressed
    # KNOWN LIMIT (m35563): the 400-step fine-control interval averages only
    # 0.029 strain at I = 0.01, so the pressure estimate there is noisy and the
    # I = 0.01 point is not fully stationary.  A strain-scaled interval
    # (~0.25 strain) fixes the averaging but slows the consolidation below the
    # pre-shear budget at low I; it was submitted (cj16259/cj16260) and recalled.
    # The gate point I = 0.1 is unaffected (400 steps = 0.29 strain).
    eps_cum, hist = 0.0, []
    p_acc, p_cnt = 0.0, 0
    servo_log: list[dict] = []

    a_fcc = 3.125 * radius      # phi0 ~ 0.50 (9% vacancies), no contacts
    pos, box = fcc_packing(n, radius, a_fcc, seed)
    Lx = Ly = Lz = box
    rng = np.random.default_rng(seed + 1)
    vel = rng.normal(0.0, 0.2 * sqrt_pr, (n, 3))   # lab velocities
    omega = np.zeros((n, 3))
    state = ContactState()

    # ghost layout: [real | image(+Ly) | image(-Ly)] -> stable pair keys
    off_p, off_m = n, 2 * n
    ext_pos = np.empty((3 * n, 3))
    ext_vel = np.empty((3 * n, 3))
    ext_omega = np.empty((3 * n, 3))

    def build_extended(gamma: float) -> None:
        ext_pos[:n] = pos
        ext_pos[off_p:off_p + n] = pos
        ext_pos[off_m:off_m + n] = pos
        ext_pos[off_p:off_p + n, 0] += gamma * Ly
        ext_pos[off_p:off_p + n, 1] += Ly
        ext_pos[off_m:off_m + n, 0] -= gamma * Ly
        ext_pos[off_m:off_m + n, 1] -= Ly
        ext_vel[:n] = vel
        ext_vel[off_p:off_p + n] = vel
        ext_vel[off_m:off_m + n] = vel
        ext_vel[off_p:off_p + n, 0] += gdot * Ly
        ext_vel[off_m:off_m + n, 0] -= gdot * Ly
        ext_omega[:n] = omega
        ext_omega[off_p:off_p + n] = omega
        ext_omega[off_m:off_m + n] = omega

    def forces(gamma: float):
        box_xz = (Lx, None, Lz)          # periodic x/z, open y (ghosts cover y)
        build_extended(gamma)
        iu, ju = build_pairs(ext_pos, radius, box=box_xz)
        real = iu < n                     # drops ghost-ghost duplicates
        iu, ju = iu[real], ju[real]
        keys = iu.astype(np.int64) * (3 * n) + ju.astype(np.int64)
        f_ext, t_ext, pairs = contact_forces(
            ext_pos, ext_vel, ext_omega, iu, ju, state, mat, dt,
            state_keys=keys, box=box_xz, return_pairs=True)
        force = f_ext[:n] + f_ext[off_p:off_p + n] + f_ext[off_m:off_m + n]
        torque = t_ext[:n] + t_ext[off_p:off_p + n] + t_ext[off_m:off_m + n]
        return force, torque, pairs

    gamma = 0.0
    force, torque, pairs = forces(gamma)
    series = {"gamma": [], "mu": [], "P": [], "phi": [], "Z": []}
    acc = {"tau": 0.0, "P": 0.0, "phi": 0.0, "Z": 0.0, "n": 0}
    spec = {"tau": 0.0, "P": 0.0, "n": 0}
    blocks: list[list[float]] = []
    block_len = max(1, n_meas // 4)
    t0 = time.time()

    for step in range(n_total):
        # --- half kick + drift (velocity Verlet) ---------------------------
        vel += 0.5 * dt * force / mass
        omega += 0.5 * dt * torque / inertia
        pos += dt * vel
        # Lees-Edwards wrap (y crossing -> affine x shift + velocity shift)
        up = pos[:, 1] >= Ly
        if up.any():
            pos[up, 1] -= Ly
            pos[up, 0] -= gamma * Ly
            vel[up, 0] -= gdot * Ly
        down = pos[:, 1] < 0.0
        if down.any():
            pos[down, 1] += Ly
            pos[down, 0] += gamma * Ly
            vel[down, 0] += gdot * Ly
        pos[:, 0] %= Lx
        pos[:, 2] %= Lz
        gamma += strain_step
        # --- forces at the new positions ----------------------------------
        force, torque, pairs = forces(gamma)
        vel += 0.5 * dt * force / mass
        omega += 0.5 * dt * torque / inertia

        # --- stress (Irving-Kirkwood virial, compressive-positive) --------
        vol = Lx * Ly * Lz
        u = vel.copy()
        u[:, 0] -= gdot * pos[:, 1]                    # peculiar velocity
        fo = pairs["force_on_i"]
        br = pairs["branch"]
        sig = np.einsum("pi,pj->ij", -fo, br) / vol + mass * (u.T @ u) / vol
        tau_s, P_s = -float(sig[0, 1]), float(sig[1, 1])
        n_contacts = len(fo)
        phi = n * (4.0 / 3.0) * math.pi * radius ** 3 / vol
        zc = 2.0 * n_contacts / n

        # --- isotropic barostat (sampled data, adaptive slope) --------------
        if step % n_ctl >= ctl_skip:
            p_acc += P_s
            p_cnt += 1
        if (step + 1) % n_ctl == 0 and p_cnt > 0:
            P_bar = p_acc / p_cnt
            ln_p = math.log(max(P_bar, 1.0))
            hist.append((eps_cum, ln_p))
            hist = hist[-8:]
            slope, fitted = 500.0, False
            if len(hist) >= 2:
                e = np.array([h[0] for h in hist])
                l = np.array([h[1] for h in hist])
                if e.max() - e.min() > 1.0e-4:
                    fit = float(np.polyfit(e, l, 1)[0])
                    if np.isfinite(fit) and fit > 0.0:
                        slope, fitted = fit, True
            err = math.log(P_t) - ln_p
            if not fitted and err > 0.0:
                slope = 20.0                      # creep while the bed is unstressed
            slope = min(max(slope, 20.0), 5000.0)
            if abs(err) < 0.05:
                d_eps = 0.0
            elif err > 0.0:
                cap = (0.01 if P_bar < 0.3 * P_t else
                       (0.004 if P_bar < 0.7 * P_t else 0.002))
                d_eps = min(0.5 * err / slope, cap)
            else:
                d_eps = max(0.5 * err / slope, -0.005)
            sc = 1.0 - d_eps
            pos *= sc
            Lx *= sc
            Ly *= sc
            Lz *= sc
            eps_cum += d_eps
            p_acc, p_cnt = 0.0, 0
            n_ctl, ctl_skip = (100, 20) if P_bar < 0.02 * P_t else (400, 100)
            servo_log.append({"step": step, "P_bar": P_bar, "slope": slope,
                              "d_eps": d_eps, "Ly_over_R": Ly / radius})

        if step % log_every == 0 or step == n_total - 1:
            series["gamma"].append(round(gamma, 5))
            series["mu"].append(round(tau_s / max(P_s, 1e-12), 5))
            series["P"].append(round(P_s, 2))
            series["phi"].append(round(phi, 5))
            series["Z"].append(round(zc, 3))
        if step >= n_pre:
            acc["tau"] += tau_s
            acc["P"] += P_s
            acc["phi"] += phi
            acc["Z"] += zc
            acc["n"] += 1
            k = (step - n_pre) // block_len
            if len(blocks) <= k:
                blocks.append([0.0, 0.0, 0])
            blocks[k][0] += tau_s
            blocks[k][1] += P_s
            blocks[k][2] += 1
            if step >= n_total - spec_steps:
                spec["tau"] += tau_s
                spec["P"] += P_s
                spec["n"] += 1
        if step % (log_every * 10) == 0:
            el = time.time() - t0
            print(f"[{tag}I={I_target:g}] step {step}/{n_total} gamma={gamma:.3f} "
                  f"mu={tau_s / max(P_s, 1e-12):.4f} P={P_s:.3e} phi={phi:.4f} "
                  f"Z={zc:.2f} Ly={Ly / radius:.2f}R elapsed={el:.0f}s "
                  f"eta={el / max(step, 1) * (n_total - step):.0f}s", flush=True)

    n_m = max(acc["n"], 1)
    tau_mean = acc["tau"] / n_m
    P_mean = acc["P"] / n_m
    mu_mean = tau_mean / P_mean
    block_mu = [b[0] / b[1] for b in blocks if b[2] > 0]
    mu_se = (float(np.std(block_mu, ddof=1) / math.sqrt(len(block_mu)))
             if len(block_mu) > 1 else float("nan"))
    mu_spec = (spec["tau"] / spec["P"]) if spec["n"] else float("nan")
    I_meas = gdot * d / math.sqrt(P_mean / rho)
    return {
        "I_target": I_target,
        "I_measured": I_meas,
        "mu_bulk": mu_mean,
        "mu_bulk_spec_window": mu_spec,
        "mu_bulk_se": mu_se,
        "mu_block_means": block_mu,
        "tau_mean_Pa": tau_mean,
        "P_mean_Pa": P_mean,
        "P_target_Pa": P_t,
        "p_err": abs(P_mean - P_t) / P_t,
        "phi_mean": acc["phi"] / n_m,
        "Z_mean": acc["Z"] / n_m,
        "n_particles": n,
        "n_steps": n_total,
        "n_pre": n_pre,
        "n_meas": n_meas,
        "dt_s": dt,
        "gdot_1_s": gdot,
        "gamma_total": gamma,
        "Lx_m": Lx, "Ly_m": Ly, "Lz_m": Lz,
        "Ly_over_R": Ly / radius,
        "kn": kn,
        "kappa": kn / (P_t * d),
        "mu_p": mu_p,
        "restitution": restitution,
        "seed": seed,
        "duration_s": time.time() - t0,
        "servo_log": servo_log,
        "servo_valid": bool(abs(P_mean - P_t) / P_t < 0.1),
        "series": series,
    }


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------
def run_all(out: Path, workers: int) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    points = [float(x) for x in CASE["params"]["I_sweep"]]
    results = {"case": CASE["code"], "points": {}}
    if workers > 1:
        import multiprocessing as mp
        with mp.Pool(min(workers, len(points))) as pool:
            res = pool.starmap(
                _worker, [(I, out.parent / f"point_I{I:g}.json") for I in points])
        for r in res:
            results["points"][f"{r['I_target']:g}"] = r
    else:
        for I in points:
            r = simulate_point(I, tag="")
            results["points"][f"{I:g}"] = r
            _dump(out.parent / f"point_I{I:g}.json", r)
    _summarise(results)
    _dump(out, results)
    print(f"wrote {out}")


def _worker(I: float, path: Path) -> dict:
    r = simulate_point(I, tag="")
    _dump(path, r)
    return r


def _dump(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1))


def _summarise(results: dict) -> None:
    pts = results["points"]
    if not pts:
        return
    for key, r in pts.items():
        r["mu_law_at_I_measured"] = mu_law(r["I_measured"])
        r["mu_law_at_I_target"] = mu_law(r["I_target"])
        r["rel_err_mu"] = abs(r["mu_bulk"] - r["mu_law_at_I_target"]) / r["mu_law_at_I_target"]
    gate_I = "0.1"
    if gate_I in pts:
        g = pts[gate_I]
        results["gate"] = {
            "quantity": "mu_bulk_at_I_0.1",
            "ref": 0.407,
            "got": g["mu_bulk"],
            "rel_error": abs(g["mu_bulk"] - 0.407) / 0.407,
            "rel_tol": CASE["tolerance"]["rel_tol"],
        }
    if len(pts) >= 2:
        xs = np.array([r["I_measured"] for r in pts.values()])
        ys = np.array([r["mu_bulk"] for r in pts.values()])
        A = np.vstack([np.ones_like(xs), xs]).T
        coef, *_ = np.linalg.lstsq(A, ys, rcond=None)
        results["low_I_linear_fit"] = {
            "intercept_mu_min": float(coef[0]), "slope_b": float(coef[1]),
            "ref_slope_b_da_cruz": 1.0,
            "rel_error_slope": abs(float(coef[1]) - 1.0) / 1.0,
            "note": "supplementary (not the gating quantity)",
        }


def collect(out: Path) -> None:
    results = {"case": CASE["code"], "points": {}}
    for I in CASE["params"]["I_sweep"]:
        p = out.parent / f"point_I{I:g}.json"
        if p.exists():
            results["points"][f"{I:g}"] = json.loads(p.read_text())
    _summarise(results)
    _dump(out, results)
    print(f"collected {len(results['points'])} points -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "artifacts/DEM-PLANE-SHEAR-MUI-3D/results.json"))
    ap.add_argument("--I", type=float, default=None, help="run a single inertial number")
    ap.add_argument("--n", type=int, default=None, help="override particle count (smoke test)")
    ap.add_argument("--dt-scale", type=float, default=1.0)
    ap.add_argument("--p-scale", type=float, default=1.0, help="scale P_target (stiffness check)")
    ap.add_argument("--gamma-pre", type=float, default=None)
    ap.add_argument("--gamma-meas", type=float, default=None)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--spec-steps", type=int, default=2000)
    ap.add_argument("--min-pre-steps", type=int, default=8000)
    ap.add_argument("--collect", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    if a.collect:
        collect(out)
        return
    if a.I is not None:
        r = simulate_point(a.I, n_particles=a.n, dt_scale=a.dt_scale,
                           p_scale=a.p_scale, gamma_pre=a.gamma_pre,
                           gamma_meas=a.gamma_meas, spec_steps=a.spec_steps,
                           min_pre_steps=a.min_pre_steps, tag="")
        name = out if (a.n is None and a.dt_scale == 1.0 and a.p_scale == 1.0
                       and a.gamma_pre is None and a.gamma_meas is None) else \
            out.with_name(f"point_I{a.I:g}_n{a.n or 'full'}_dt{a.dt_scale:g}"
                          f"_p{a.p_scale:g}.json")
        _dump(name, r)
        print(json.dumps({k: v for k, v in r.items() if k != "series"}, indent=1))
        return
    run_all(out, a.workers)


if __name__ == "__main__":
    main()
