#!/usr/bin/env python3
"""Figures for the round-2 verification report (mission m35625).

Reads the artifacts produced by ``verify_r2.py`` (results.json, verify_extra.json,
verify_analysis.json) and writes three PNGs into ``figures/``:

  * ``verify_snapshot_field.png``  -- particle snapshot + measured velocity
    profile of the homogeneous Lees-Edwards cell against the imposed linear
    profile (the "field" figure of this spatially homogeneous benchmark);
  * ``verify_bagnold_sweep.png``   -- tau vs gdot and tau* vs gdot with the
    Bagnold n=2 reference, the repro / fresh-seed / long-window / N=400 points;
  * ``verify_exponent_ci.png``     -- bootstrap distribution of the exponent
    with the reference value and the predeclared tolerance band.

All numbers are read from the JSON artifacts (no hand-copied values).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
FIG = HERE / "figures"
ART = REPO / "artifacts" / "DEM-SHEAR-CAMPBELL-R1-EXPONENT-SWEEP"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CASE = "DEM-SHEAR-CAMPBELL-R1-EXPONENT-SWEEP"
GDOT_LO, GDOT_HI = 100.0, 1000.0


def _load(name):
    p = ART / name
    return json.loads(p.read_text()) if p.exists() else None


def fig_snapshot(path: Path):
    """Run a short homogeneous-shear point and plot the final state."""
    import run as bench

    # same time-step factor as the benchmark plan (dt/t_c = 0.02); the strain
    # window is shorter because this figure is a state snapshot, not a
    # measurement of tau.
    case = bench.build_case(1000.0, strain_total=3.0, strain_average_from=1.5,
                            dt_factor=0.02, seed=bench.SEED)
    out = bench.simulate_plane_shear(case, verbose=False, trace=[], trace_every=50)
    st = out["final_state"]
    x = np.asarray(st["x"], dtype=float)
    y = np.asarray(st["y"], dtype=float)
    vx = np.asarray(st["vx"], dtype=float)
    vy = np.asarray(st["vy"], dtype=float)
    speed = np.hypot(vx, vy)
    lx, ly = case.lx, case.ly

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6))
    ax = axes[0]
    sc = ax.scatter(x / lx, y / ly, c=speed, s=42, cmap="viridis",
                    edgecolors="k", linewidths=0.3)
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label(r"peculiar speed $|v|$ (m/s)")
    ax.set_xlabel(r"$x / L_x$")
    ax.set_ylabel(r"$y / L_y$")
    ax.set_title(f"snapshot, gdot=1000 1/s, strain=3 "
                 f"(Z={out['coordination']:.2f}, ov_max={out['max_overlap_ratio']:.3f})")
    ax.set_aspect("equal")

    # homogeneity check: the SLLOD cell imposes the affine shear exactly, so the
    # *peculiar* velocity must have a flat (zero) mean profile; any wall slip or
    # localisation would show up as a systematic tilt.
    ax = axes[1]
    nb = 10
    edges = np.linspace(0.0, ly, nb + 1)
    idx = np.clip(np.digitize(y, edges) - 1, 0, nb - 1)
    yc = 0.5 * (edges[:-1] + edges[1:])
    vxm = np.array([vx[idx == b].mean() if np.any(idx == b) else np.nan
                    for b in range(nb)])
    vxs = np.array([vx[idx == b].std(ddof=1) / math.sqrt(np.sum(idx == b))
                    if np.sum(idx == b) > 1 else np.nan for b in range(nb)])
    ax.errorbar(yc / ly, vxm, yerr=vxs, fmt="o", color="tab:blue",
                label=r"binned $\langle v_x\rangle_{pec}$ $\pm$ SEM")
    ax.axhline(0.0, color="k", ls="--", lw=1.0,
               label=r"homogeneous SLLOD reference ($\langle v_x\rangle_{pec}=0$)")
    ax.set_xlabel(r"$y / L_y$")
    ax.set_ylabel(r"peculiar $v_x$ (m/s)")
    ax.set_title(f"homogeneity: peculiar velocity profile "
                 f"($v_{{rms}}$={float(np.sqrt(np.mean(vx**2+vy**2))):.2f} m/s)")
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return {"n_particles": int(len(x)), "coordination": out["coordination"],
            "tau": out["tau"], "tau_star": out["tau_star"],
            "max_overlap_ratio": out["max_overlap_ratio"],
            "v_pec_rms": float(np.sqrt(np.mean(vx ** 2 + vy ** 2))),
            "v_profile_max_abs_mean": float(np.nanmax(np.abs(vxm))),
            "v_profile_max_sem": float(np.nanmax(vxs)),
            "strain_total": 3.0, "dt_factor": 0.02}


def fig_sweep(path: Path):
    results = _load("results.json")
    extra = _load("verify_extra.json")
    if results is None:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6))

    sp = results["seed_points"]
    g_all = sorted({p["gdot"] for p in sp})
    tau_mean = []
    tau_sem = []
    for g in g_all:
        t = np.array([p["tau_2d_N_per_m"] for p in sp if p["gdot"] == g])
        tau_mean.append(t.mean())
        tau_sem.append(t.std(ddof=1) / math.sqrt(len(t)) if len(t) > 1 else 0.0)
    tau_mean = np.array(tau_mean)
    tau_sem = np.array(tau_sem)

    ax = axes[0]
    ax.errorbar(g_all, tau_mean, yerr=tau_sem, fmt="o", color="tab:blue",
                label="repro (spec seeds)")
    if extra is not None:
        styles = {"fresh_seeds": ("s", "tab:orange", "fresh seeds"),
                  "long_window": ("^", "tab:green", "long window"),
                  "finite_size": ("D", "tab:red", "N=400")}
        for label, (mk, col, name) in styles.items():
            for g in sorted({p["gdot"] for p in extra["points"]
                             if p.get("_label") == label}):
                t = np.array([p["tau_2d_N_per_m"] for p in extra["points"]
                              if p.get("_label") == label and p["gdot"] == g])
                ax.errorbar([g], [t.mean()],
                            yerr=[t.std(ddof=1) / math.sqrt(len(t)) if len(t) > 1 else 0.0],
                            fmt=mk, color=col, label=name if g == GDOT_LO else None)
    # Bagnold n=2 reference anchored at the highest repro point
    anchor_g, anchor_tau = g_all[-1], tau_mean[-1]
    gref = np.array([g_all[0], anchor_g])
    ax.plot(gref, anchor_tau * (gref / anchor_g) ** 2, "r--", lw=1.2,
            label=r"Bagnold $n=2$ reference")
    # local slope of the two highest points
    n_hi = math.log(tau_mean[-1] / tau_mean[-2]) / math.log(g_all[-1] / g_all[-2])
    ax.plot(g_all[-2:], tau_mean[-2:], "g-", lw=2.0,
            label=f"local fit $n={n_hi:.3f}$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"shear rate $\dot\gamma$ (1/s)")
    ax.set_ylabel(r"shear stress $\tau$ (N/m, 2-D)")
    ax.set_title("Bagnold exponent sweep")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.3, which="both")

    ax = axes[1]
    sigma = 5.0
    d = 2.0e-3
    tau_star = tau_mean / (sigma * d ** 2 * np.asarray(g_all) ** 2)
    ax.errorbar(g_all, tau_star, yerr=tau_sem / (sigma * d ** 2 * np.asarray(g_all) ** 2),
                fmt="o", color="tab:blue", label="repro")
    if extra is not None:
        for label, (mk, col, name) in styles.items():
            for g in sorted({p["gdot"] for p in extra["points"]
                             if p.get("_label") == label}):
                t = np.array([p["tau_2d_N_per_m"] for p in extra["points"]
                              if p.get("_label") == label and p["gdot"] == g])
                ax.plot([g], [t.mean() / (sigma * d ** 2 * g ** 2)], mk, color=col,
                        label=name if g == GDOT_LO else None)
    ax.plot(g_all, tau_star[-1] * (np.asarray(g_all) / g_all[-1]) ** (-2.0),
            "k:", lw=1.0, label=r"elastic branch slope $-2$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"shear rate $\dot\gamma$ (1/s)")
    ax.set_ylabel(r"$\tau^* = \tau / (\sigma d^2 \dot\gamma^2)$")
    ax.set_title("dimensionless stress plateau (inertial branch)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return {"n_local_high": n_hi}


def fig_ci(path: Path):
    results = _load("results.json")
    extra = _load("verify_extra.json")
    ana = _load("verify_analysis.json")
    if results is None or ana is None:
        return None
    sp = results["seed_points"]
    lo = np.array([p["tau_2d_N_per_m"] for p in sp if p["gdot"] == GDOT_LO])
    hi = np.array([p["tau_2d_N_per_m"] for p in sp if p["gdot"] == GDOT_HI])
    rng = np.random.default_rng(20261227)
    draws = 20000
    i_lo = rng.integers(0, len(lo), size=(draws, len(lo)))
    i_hi = rng.integers(0, len(hi), size=(draws, len(hi)))
    n = np.log(hi[i_hi].mean(axis=1) / lo[i_lo].mean(axis=1)) / math.log(GDOT_HI / GDOT_LO)

    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    ax.hist(n, bins=80, color="tab:blue", alpha=0.75, density=True,
            label="bootstrap (repro seeds)")
    ref = ana["ref_n"]
    tol = ana["abs_tol_n"]
    ax.axvspan(ref - tol, ref + tol, color="green", alpha=0.12,
               label=f"tolerance band [{ref - tol:.1f}, {ref + tol:.1f}]")
    ax.axvline(ref, color="red", lw=1.6, label=f"reference $n={ref:.1f}$")
    for key, col, name in (("fresh_seeds", "tab:orange", "fresh seeds"),
                           ("pooled", "tab:purple", "pooled"),
                           ("long_window", "tab:green", "long window"),
                           ("finite_size_N400", "tab:red", "N=400")):
        b = ana.get(key)
        if b and b.get("n") is not None:
            ax.axvline(b["n"], color=col, ls="--", lw=1.4,
                       label=f"{name}: n={b['n']:.3f}")
    ax.axvline(ana["n_repro_independent"], color="k", lw=1.8,
               label=f"repro: n={ana['n_repro_independent']:.3f}")
    ax.set_xlabel(r"Bagnold exponent $n = d\ln\tau / d\ln\dot\gamma$")
    ax.set_ylabel("density")
    ax.set_title("exponent uncertainty (seed bootstrap) vs reference")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return {"bootstrap_mean": float(n.mean()), "bootstrap_std": float(n.std(ddof=1))}


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    info = {}
    info["snapshot"] = fig_snapshot(FIG / "verify_snapshot_field.png")
    info["sweep"] = fig_sweep(FIG / "verify_bagnold_sweep.png")
    info["ci"] = fig_ci(FIG / "verify_exponent_ci.png")
    (FIG / "verify_figures_info.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
