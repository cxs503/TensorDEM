"""Task-specific mesh-independence (GCI) study for the sectional breakage PBM.

Campaign node ``p9456-n08-pbm-gci`` (N8: PBM 离散化的网格无关性).  This is the
*re-seeded* verification of the ``p488w1-n09`` metrology with the node's own
parameterisation:

* **three-level refinement** ``N in {40, 80, 160}`` (refinement ratio ``r = 2``,
  nested log-log grids, ``R`` fixed) -- the coarsest level ``N=40`` is *below*
  the ``p488w1`` study's ``N=72``, so this run answers "does the GCI machinery
  still certify at a coarser resolution";
* **grading sweep** ``r in {1.3, 1.5, 2.0}`` (per-bin geometric growth of the
  log-log variable mesh) -- the ``p488w1`` study only used ``R in {1, 4}``;
* **fines floor over time** -- the bin-0 mass share is reported as a *curve in
  time* (not just at ``t_end``), which is what the node's criterion C6 asks for
  ("报告 bin0 质量份额随时间与 d₀/v_min 比值的曲线");
* **erosion grid error** -- the same impact ensemble applied to the PSD of the
  three levels, removal-mass relative difference reported per level.

Everything reuses the metrology of :mod:`tensordem.erosion_pbm.mesh_gci`
(analytic bin integrals, exact-in-time uniformisation propagator, Roache GCI,
floor threshold, erosion estimators) -- this module only *selects* the node's
parameter values and adds the time-resolved floor surface.

Usage
-----
``python -m tensordem.erosion_pbm.mesh_study_p9456 [--out DIR] [--quick]``
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .mesh_gci import (LogLogGrid, cascade_error, erosion_removed_mass, floor_share,
                       floor_threshold, mass_ledger, propagate, psd_fingerprint,
                       richardson_gci)
from .mesh_study import (CONFIG, _prepare, _write_tables, initial_particle,
                         order_case, physical_case)
from .pbm import daughter_matrix, two_pivot_weights
from .study import CASE, erosion_law

__all__ = ["run_task_study", "main", "NODE", "TASK_CONFIG"]

NODE = "p9456-n08-pbm-gci"

#: task-specific study configuration (three-level refinement, node's own values)
TASK_CONFIG = {
    "node": NODE,
    # three-level refinement: N in {40, 80, 160}, refinement ratio r = 2
    "task_levels": (40, 80, 160),
    "task_asymptotic_triple": (160, 80, 40),
    # grading sweep: per-bin geometric growth of the log-log variable mesh
    "task_grading": (1.3, 1.5, 2.0),
    # the same physical time for every level (criterion: "同一物理时刻比对")
    "task_t_end": 1.5,               # s
    "t_end": 1.5,                    # s (cache key / order-case default)
    "octaves_below": 20,
    "octaves_above": 4,
    "selection_scale": 4.0,          # 1/s at d_0 (order case)
    "selection_exponent": 1.0 / 3.0,
    # physical case (inherited from p176w2-n08 / p488w1-n09)
    "physical_levels": (40, 80, 160),
    "physical_grading": (1.0, 2.0),
    "gaudin_samples": 1024,
    "gaudin_seed": 20260101,
    "selection_quadrature": (81, 41),
    # floor sweep: octaves of volume below d_0**3, *time-resolved*
    "floor_octaves": (2, 4, 6, 8, 10, 12, 16, 20),
    "floor_limit": 0.05,
    "floor_bins": 160,
    "floor_time_points": (0.05, 0.1, 0.2, 0.4, 0.8, 1.5),
    # negative control
    "crude_bins": 10,
    # accepted nominal order of the two-pivot sectional scheme
    "p_nominal": 1.0,
    "order_band": 0.2,               # p in [0.8, 1.2] * p_nominal
    "gci_limit": 0.05,
    "mass_drift_limit": 1e-12,
    "cascade_limit": 1e-6,
    # cross-correlation anchor (recomputed by check_o501, same as p488w1)
    "cross_correlation_deviation": 0.131,
    "cross_correlation_source": "docs/P176W2_N08_EROSION_PBM_FUSION.md (C4, RP-O501 vs resolved ensemble)",
}


# ---------------------------------------------------------------------------
# time-resolved physical case (for the floor-over-time surface)
# ---------------------------------------------------------------------------
def physical_case_timeseries(grid: LogLogGrid, cfg: dict, t_points) -> dict:
    """Physical case (Gaudin daughters) advanced to *several* time points.

    Returns the full ``n(t)`` matrix so the floor share can be read as a curve
    in time (criterion C6 of the node).  The daughter matrix and selection are
    the same objects as :func:`~.mesh_study.physical_case` -- only the time
    axis is resolved.
    """
    case = cfg["_case"]
    dem_cfg = cfg["_dem_cfg"]
    n_u, n_a = cfg["selection_quadrature"]
    from .dem import meanfield_selection
    S = meanfield_selection(grid, dem_cfg, n_u=int(n_u), n_a=int(n_a))
    M = daughter_matrix(grid, n_fragments=case["n_fragments"], rule="gaudin",
                        gaudin_alpha=case["gaudin_alpha"],
                        n_samples=cfg["gaudin_samples"], seed=cfg["gaudin_seed"])
    n0 = initial_particle(grid, case["d_0"] ** 3)
    t_points = np.atleast_1d(np.asarray(t_points, dtype=float))
    run = propagate(S, M, n0, t_points)
    return {"n0": n0, "n": run["n"], "t": run["t"],
            "tail": float(np.max(np.abs(run["tail"]))),
            "terms": int(run["terms"].max())}


# ---------------------------------------------------------------------------
# criteria (task-specific)
# ---------------------------------------------------------------------------
def check_task_mass(cfg: dict) -> dict:
    """C1: ``sum_k v_k n_k`` drift <= 1e-12 on the task's three levels."""
    v_0 = cfg["_v0"]
    out = {"limit": cfg["mass_drift_limit"], "levels": {}}
    worst = 0.0
    for n_bins in cfg["task_levels"]:
        for grading in cfg["task_grading"]:
            grid = LogLogGrid(v_0 * 2.0 ** -cfg["octaves_below"],
                              v_0 * 2.0 ** cfg["octaves_above"], n_bins, grading)
            run = order_case(grid, cfg, t_end=cfg["task_t_end"])
            led = mass_ledger(grid, run["n0"], run["n"])
            key = f"{n_bins}/r{grading}"
            out["levels"][key] = {
                "n_bins": int(n_bins), "grading": grading,
                "mass_initial": led["mass_initial"], "mass_final": led["mass_final"],
                "mass_drift_relative": led["mass_drift_relative"],
                "propagator_tail": run["tail"],
                "grading_realised": grid.width_grading,
            }
            worst = max(worst, led["mass_drift_relative"])
    out["worst_drift_relative"] = worst
    out["pass"] = bool(worst <= cfg["mass_drift_limit"])
    return out


def check_task_cascade(cfg: dict) -> dict:
    """C2: analytic binary cascade ``e^{-t}(2t)^m/m!`` on the task's grids."""
    v_0 = cfg["_v0"]
    out = {"limit": cfg["cascade_limit"], "uniform": {}, "graded": {}}
    worst = 0.0
    for q in (1, 3, 6, 12, 24):
        grid = LogLogGrid(v_0 * 2.0 ** -cfg["octaves_below"],
                          v_0 * 2.0 ** cfg["octaves_above"],
                          (cfg["octaves_below"] + cfg["octaves_above"]) * q, 1.0)
        res = cascade_error(grid, sections_per_octave=q,
                            j0=cfg["octaves_below"] * q,
                            t_eval=np.linspace(0.25, 2.0, 5))
        res["sections_per_octave"] = q
        out["uniform"][str(q)] = res
        worst = max(worst, res["max_relative_error"])
    # graded ladders: report the price of losing the self-similar reference
    for grading in cfg["task_grading"]:
        grid = LogLogGrid(v_0 * 2.0 ** -cfg["octaves_below"],
                          v_0 * 2.0 ** cfg["octaves_above"],
                          (cfg["octaves_below"] + cfg["octaves_above"]) * 6, grading)
        res = cascade_error(grid, sections_per_octave=6,
                            j0=cfg["octaves_below"] * 6,
                            t_eval=np.linspace(0.25, 2.0, 8), n_generations=6)
        res["grading"] = grading
        res["reference_applicable"] = False
        res["note"] = ("the analytic cascade exists only on a lattice that is "
                       "self-similar under halving; on a graded ladder the "
                       "equal-binary daughter no longer lands on a section "
                       "representative, so this number measures the loss of the "
                       "reference, not a solver defect")
        out["graded"][str(grading)] = res
    out["worst_uniform_relative_error"] = worst
    out["pass"] = bool(worst <= cfg["cascade_limit"])
    return out


def _functionals_of(grid: LogLogGrid, n, cfg: dict) -> dict:
    return grid.functional(n, cfg["_case"]["d_0"])


def check_task_order(cfg: dict) -> dict:
    """C3: observed order of M0/M1/M2 on the task's three-level sequence.

    Richardson on ``(160, 80, 40)`` with ``r = 2``; the order is reported, never
    silently clamped (``richardson_gci`` flags a non-monotone/degenerate
    sequence).  The declared nominal order of the two-pivot scheme is 2 for the
    moment functionals (equal-binary daughters land on a representative).
    """
    v_0 = cfg["_v0"]
    levels = list(cfg["task_levels"])
    fine, mid, coarse = cfg["task_asymptotic_triple"]
    out = {"levels": levels, "triple": [fine, mid, coarse],
           "refinement_ratio": 2.0, "functionals": {}, "certified": []}
    tables = {}
    for n_bins in levels:
        grid = LogLogGrid(v_0 * 2.0 ** -cfg["octaves_below"],
                          v_0 * 2.0 ** cfg["octaves_above"], n_bins, 1.0)
        run = order_case(grid, cfg, t_end=cfg["task_t_end"])
        tables[n_bins] = _functionals_of(grid, run["n"], cfg)
    for name in ("M0", "M1_integral", "M2_integral"):
        res = richardson_gci(tables[fine][name], tables[mid][name],
                             tables[coarse][name], 2.0)
        res.update({"value_fine": tables[fine][name],
                    "value_all": {str(k): tables[k][name] for k in levels}})
        out["functionals"][name] = res
        p_nom = 2.0
        band = (0.8 * p_nom, 1.2 * p_nom)
        if res["certified"] and band[0] <= res["p"] <= band[1]:
            out["certified"].append(name)
    # grading sweep: same three levels on the graded ladders
    out["graded"] = {}
    for grading in cfg["task_grading"]:
        fam = {}
        for n_bins in levels:
            grid = LogLogGrid(v_0 * 2.0 ** -cfg["octaves_below"],
                              v_0 * 2.0 ** cfg["octaves_above"], n_bins, grading)
            run = order_case(grid, cfg, t_end=cfg["task_t_end"])
            fam[n_bins] = _functionals_of(grid, run["n"], cfg)
        out["graded"][str(grading)] = {
            name: richardson_gci(fam[fine][name], fam[mid][name],
                                 fam[coarse][name], 2.0)
            for name in ("M0", "M1_integral", "M2_integral")}
    out["pass"] = bool(all(n in out["certified"] for n in ("M0", "M1_integral", "M2_integral")))
    return out


def check_task_gci(cfg: dict) -> dict:
    """C4: GCI(M0) <= 5% and GCI(M1) <= 5% at the finest level."""
    order = check_task_order(cfg)
    out = {"limit": cfg["gci_limit"],
           "values": {k: {"gci": v["gci"], "p": v["p"]}
                      for k, v in order["functionals"].items()}}
    out["pass"] = bool(out["values"]["M0"]["gci"] <= cfg["gci_limit"]
                       and out["values"]["M1_integral"]["gci"] <= cfg["gci_limit"])
    return out


def check_task_negative_control(cfg: dict) -> dict:
    """C5: three levels must not be bit-identical; a crude mesh must fail."""
    v_0 = cfg["_v0"]
    prints, values = {}, {}
    for n_bins in cfg["task_levels"]:
        grid = LogLogGrid(v_0 * 2.0 ** -cfg["octaves_below"],
                          v_0 * 2.0 ** cfg["octaves_above"], n_bins, 1.0)
        run = order_case(grid, cfg, t_end=cfg["task_t_end"])
        prints[str(n_bins)] = psd_fingerprint(run["n"])
        values[str(n_bins)] = _functionals_of(grid, run["n"], cfg)["M0"]
    distinct = len(set(prints.values())) == len(prints)

    crude = LogLogGrid(v_0 * 2.0 ** -cfg["octaves_below"],
                       v_0 * 2.0 ** cfg["octaves_above"], cfg["crude_bins"], 1.0)
    crude_run = order_case(crude, cfg, t_end=cfg["task_t_end"])
    crude_fun = _functionals_of(crude, crude_run["n"], cfg)
    fine = cfg["task_asymptotic_triple"][0]
    fine_grid = LogLogGrid(v_0 * 2.0 ** -cfg["octaves_below"],
                           v_0 * 2.0 ** cfg["octaves_above"], fine, 1.0)
    fine_fun = _functionals_of(fine_grid, order_case(fine_grid, cfg, t_end=cfg["task_t_end"])["n"], cfg)
    deviation = {name: abs(crude_fun[name] - fine_fun[name]) / abs(fine_fun[name])
                 for name in ("M0", "M1_integral")}
    return {
        "fingerprints_distinct": bool(distinct),
        "n_fingerprints": len(prints),
        "crude_bins": int(cfg["crude_bins"]),
        "crude_vs_fine_relative_deviation": deviation,
        "limit": cfg["gci_limit"],
        "error_detectable": bool(max(deviation.values()) > cfg["gci_limit"]),
        "pass": bool(distinct and max(deviation.values()) > cfg["gci_limit"]),
    }


def check_task_floor(cfg: dict) -> dict:
    """C6: bin-0 mass share vs ``d_0 / v_min**(1/3)``, *as a curve in time*.

    The node asks for the floor share "随时间" (over time): for every floor
    octave the physical case is advanced to ``floor_time_points`` and the bin-0
    share is read at each.  The 5 % threshold is located on the *final* time
    slice (the production criterion), and the time evolution is reported so the
    "fine powder floor" is an explicit, auditable surface rather than a single
    number.
    """
    v_0 = cfg["_v0"]
    t_points = list(cfg["floor_time_points"])
    ratios, shares, rows = [], [], {}
    for octaves in cfg["floor_octaves"]:
        grid = LogLogGrid(v_0 * 2.0 ** -octaves, v_0 * 2.0 ** cfg["octaves_above"],
                          cfg["floor_bins"], float(cfg["physical_grading"][0]))
        run = physical_case_timeseries(grid, cfg, t_points)
        share_series = floor_share(run["n"], grid)
        rows[str(octaves)] = {
            "octaves_below": int(octaves),
            "d0_over_dmin": float(2.0 ** (octaves / 3.0)),
            "floor_mass_share_over_time": [float(s) for s in share_series],
            "t_points": t_points,
            "floor_mass_share_final": float(share_series[-1]),
            "floor_number_share_final": float(run["n"][0, -1] / run["n"][:, -1].sum()),
            "M0_final": float(grid.moment(run["n"][:, -1], 0)),
            "total_mass_final": float(grid.pivot_moment(run["n"][:, -1], 1)),
        }
        ratios.append(2.0 ** (octaves / 3.0))
        shares.append(float(share_series[-1]))
    thr = floor_threshold(ratios, shares, cfg["floor_limit"])
    production = str(cfg["octaves_below"])
    prod_share = rows[production]["floor_mass_share_final"] if production in rows else rows[
        str(max(cfg["floor_octaves"]))]["floor_mass_share_final"]
    return {
        "limit": cfg["floor_limit"],
        "sweep": rows,
        "ratios": ratios,
        "shares_final": shares,
        "threshold": thr,
        "production_octaves_below": int(cfg["octaves_below"]),
        "production_d0_over_dmin": float(2.0 ** (cfg["octaves_below"] / 3.0)),
        "production_floor_share": float(prod_share),
        "verdict": ("PASS" if prod_share <= cfg["floor_limit"] else "WARN"),
        "warning": None if prod_share <= cfg["floor_limit"] else (
            f"floor mass share {prod_share:.3e} exceeds {cfg['floor_limit']:.0%}: "
            f"move v_min below d_0/{thr['threshold']:.2f} (ratio in diameter)"),
        "pass": bool(prod_share <= cfg["floor_limit"]),
    }


def check_task_erosion(cfg: dict) -> dict:
    """C7: removal-mass relative difference across the three levels.

    The same impact ensemble (``u=30 m/s``, ``alpha=90 deg``, ``f_impact``
    impacts per particle per second, ``t_end`` seconds) is applied to the PSD
    of every level; the pivot-vs-integral difference is the grid contribution
    to the predicted erosion rate, reported per level and per grading.
    """
    case = cfg["_case"]
    law = erosion_law(case)
    v_0 = cfg["_v0"]
    rows = {}
    for n_bins in cfg["task_levels"]:
        for grading in cfg["task_grading"]:
            grid = LogLogGrid(v_0 * 2.0 ** -cfg["octaves_below"],
                              v_0 * 2.0 ** cfg["octaves_above"], n_bins, grading)
            run = physical_case(grid, cfg)
            res = erosion_removed_mass(
                grid, run["n"],
                lambda d: law.ratio(case["u_mean"], case["alpha_mean_deg"], d),
                rho_p=case["rho_p"], t_end=case["t_end"], f_impact=case["f_impact"])
            key = f"{n_bins}/r{grading}"
            rows[key] = {"n_bins": int(n_bins), "grading": grading,
                         "removed_pivot": res["removed_pivot"],
                         "removed_integral": res["removed_integral"],
                         "relative_difference": res["relative_difference"]}
    # grid error: relative difference between the coarsest and finest levels
    fine_key = f"{cfg['task_levels'][-1]}/r{cfg['task_grading'][0]}"
    coarse_key = f"{cfg['task_levels'][0]}/r{cfg['task_grading'][0]}"
    mid_key = f"{cfg['task_levels'][1]}/r{cfg['task_grading'][0]}"
    grid_dev = {
        "coarse_vs_fine": abs(rows[coarse_key]["removed_pivot"] - rows[fine_key]["removed_pivot"])
        / rows[fine_key]["removed_pivot"],
        "mid_vs_fine": abs(rows[mid_key]["removed_pivot"] - rows[fine_key]["removed_pivot"])
        / rows[fine_key]["removed_pivot"],
        "pivot_vs_integral_fine": rows[fine_key]["relative_difference"],
    }
    return {"levels": rows, "grid_deviation": grid_dev,
            "limit": cfg["gci_limit"],
            "pass": bool(grid_dev["mid_vs_fine"] <= cfg["gci_limit"])}


# ---------------------------------------------------------------------------
# figures (task-specific)
# ---------------------------------------------------------------------------
def make_task_figures(metrics: dict, out_dir: Path) -> list:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figs = []
    # 1: observed order on the task's three levels
    levels = sorted(set(metrics["C3_order"]["levels"]))
    h = [1.0 / n for n in levels]
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    for name in ("M0", "M1_integral", "M2_integral"):
        vals = metrics["C3_order"]["functionals"][name]["value_all"]
        ref = vals[str(levels[-1])]
        ax.loglog(h, [abs(vals[str(n)] - ref) / abs(ref) for n in levels], "o-",
                  label=f"{name} (p={metrics['C3_order']['functionals'][name]['p']:.2f})")
    ax.loglog(h, [h[0] / x * 1.0 for x in h], "k--", lw=0.8, label="slope 1")
    ax.set_xlabel(r"mesh size $h = 1/N$")
    ax.set_ylabel("relative change vs finest mesh")
    ax.set_title("P9456: PBM sectional mesh, observed order (N=40/80/160)")
    ax.legend(fontsize=7)
    ax.grid(True, which="both", alpha=0.3)
    figs.append(("fig1_order_p9456.png", "Sectional-mesh error of the PSD moments on the "
                                         "task's three levels (N=40/80/160); dashed line is "
                                         "slope 1. Pairs with C3."))
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_order_p9456.png", dpi=140)
    plt.close(fig)

    # 2: floor share over time (the node's C6 asks for a time curve)
    sweep = metrics["C6_floor"]["sweep"]
    t_points = metrics["C6_floor"]["sweep"][list(sweep)[0]]["t_points"]
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    for k in ("2", "4", "6", "8", "10", "12", "16", "20"):
        if k not in sweep:
            continue
        row = sweep[k]
        ax.semilogy(t_points, [max(s, 1e-30) for s in row["floor_mass_share_over_time"]],
                    "o-", label=f"$d_0/d_{{min}}$={row['d0_over_dmin']:.1f}")
    ax.axhline(metrics["C6_floor"]["limit"], color="r", ls="--", lw=0.9, label="5 % criterion")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("bin-0 mass share")
    ax.set_title("Fines floor as a function of time (P9456)")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, which="both", alpha=0.3)
    figs.append(("fig2_floor_time_p9456.png", "Bin-0 mass share vs time for each floor "
                                              "octave, with the 5 % criterion. Pairs with C6."))
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_floor_time_p9456.png", dpi=140)
    plt.close(fig)

    # 3: floor share vs d0/dmin (final time slice, threshold)
    d0_dmin = [sweep[k]["d0_over_dmin"] for k in sweep]
    share = [max(sweep[k]["floor_mass_share_final"], 1e-30) for k in sweep]
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    ax.loglog(d0_dmin, share, "o-", label="bin-0 mass share (t_end)")
    ax.axhline(metrics["C6_floor"]["limit"], color="r", ls="--", lw=0.9, label="5 % criterion")
    thr = metrics["C6_floor"]["threshold"]["threshold"]
    if thr:
        ax.axvline(thr, color="g", ls=":", lw=0.9, label=f"threshold $d_0/d_{{min}}={thr:.2f}$")
    ax.set_xlabel(r"$d_0 / v_{min}^{1/3}$")
    ax.set_ylabel("fines-floor mass share")
    ax.set_title("Fines floor threshold (P9456)")
    ax.legend(fontsize=7)
    ax.grid(True, which="both", alpha=0.3)
    figs.append(("fig3_floor_threshold_p9456.png", "Bin-0 mass share vs the floor ratio at "
                                                   "t_end, with the 5 % criterion and the "
                                                   "interpolated threshold. Pairs with C6."))
    fig.tight_layout()
    fig.savefig(out_dir / "fig3_floor_threshold_p9456.png", dpi=140)
    plt.close(fig)

    # 4: erosion grid error across the three levels
    dec = metrics["C7_erosion"]["grid_deviation"]
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    labels = ["coarse\nvs fine", "mid\nvs fine", "pivot\nvs integral"]
    vals = [dec["coarse_vs_fine"], dec["mid_vs_fine"], dec["pivot_vs_integral_fine"]]
    bars = ax.bar(labels, [100 * v for v in vals], color=["#4c72b0", "#4c72b0", "#c44e52"])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, 100 * v, f"{100 * v:.3f}%", ha="center",
                va="bottom", fontsize=8)
    ax.set_ylabel("relative deviation [%]")
    ax.set_title("Erosion removal mass: grid error (P9456)")
    ax.grid(True, axis="y", alpha=0.3)
    figs.append(("fig4_erosion_grid_p9456.png", "Removal-mass deviation from the mesh "
                                                "(three levels) and the pivot-vs-integral "
                                                "measure difference. Pairs with C7."))
    fig.tight_layout()
    fig.savefig(out_dir / "fig4_erosion_grid_p9456.png", dpi=140)
    plt.close(fig)
    return figs


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------
def _prepare_task(cfg: dict | None = None) -> dict:
    """Merge the task config onto the shared CASE and return a prepared dict."""
    prepared = dict(TASK_CONFIG)
    if cfg:
        prepared.update(cfg)
    prepared["_case"] = dict(CASE)
    prepared["_v0"] = CASE["d_0"] ** 3
    from .study import dem_config
    prepared["_dem_cfg"] = dem_config(CASE)
    return prepared


def run_task_study(out_dir, *, quick: bool = False, config: dict | None = None) -> dict:
    """Run the task-specific study and return the metrics dict (also on disk)."""
    cfg = _prepare_task(config)
    if quick:
        cfg.update({"task_levels": (24, 48, 96),
                    "task_asymptotic_triple": (96, 48, 24),
                    "physical_levels": (24, 48, 96),
                    "floor_octaves": (2, 4, 8, 12, 20),
                    "floor_bins": 96, "gaudin_samples": 512,
                    "floor_time_points": (0.1, 0.4, 1.5)})
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics = {"node": NODE,
               "config": {k: v for k, v in cfg.items() if not k.startswith("_")},
               "case": {k: cfg["_case"][k] for k in
                        ("d_0", "rho_p", "sigma_0", "weibull_m", "u_mean",
                         "alpha_mean_deg", "n_fragments", "gaudin_alpha", "t_end")}}
    metrics["C1_mass"] = check_task_mass(cfg)
    metrics["C2_cascade"] = check_task_cascade(cfg)
    metrics["C3_order"] = check_task_order(cfg)
    metrics["C4_gci"] = check_task_gci(cfg)
    metrics["C5_negative_control"] = check_task_negative_control(cfg)
    metrics["C6_floor"] = check_task_floor(cfg)
    metrics["C7_erosion"] = check_task_erosion(cfg)

    checks = {"C1_mass_conservation": metrics["C1_mass"]["pass"],
              "C2_analytic_cascade": metrics["C2_cascade"]["pass"],
              "C3_observed_order": metrics["C3_order"]["pass"],
              "C4_gci_le_5pct": metrics["C4_gci"]["pass"],
              "C5_negative_control": metrics["C5_negative_control"]["pass"],
              "C6_floor_criterion": metrics["C6_floor"]["pass"],
              "C7_erosion_grid_error": metrics["C7_erosion"]["pass"]}
    metrics["checks"] = checks
    metrics["verdict"] = "PASS" if all(checks.values()) else "FAIL"
    metrics["surfaces"] = {"figures": [], "tables": []}

    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
    tables = _write_task_tables(metrics, out_dir)
    metrics["surfaces"]["tables"] = tables
    try:
        figs = make_task_figures(metrics, out_dir)
        metrics["surfaces"]["figures"] = [f[0] for f in figs]
        metrics["figure_captions"] = {f[0]: f[1] for f in figs}
    except Exception as exc:  # pragma: no cover - matplotlib optional
        metrics["surfaces"]["figures_error"] = f"{type(exc).__name__}: {exc}"
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
    return metrics


def _write_task_tables(metrics: dict, out_dir: Path) -> list:
    lines = ["# p9456-n08 PBM mesh-independence tables (program-generated)", ""]
    lines += ["## C1 mass ledger (drift limit 1e-12)", "",
              "| level | grading | mass drift rel. | propagator tail |", "|---|---|---|---|"]
    for k, r in metrics["C1_mass"]["levels"].items():
        lines.append(f"| {k} | {r['grading']:.1f} | {r['mass_drift_relative']:.3e} | "
                     f"{r['propagator_tail']:.1e} |")
    lines += ["", "## C2 analytic cascade (limit 1e-6)", "",
              "| sections/octave | bins | max rel. error | generations |", "|---|---|---|---|"]
    for k, r in metrics["C2_cascade"]["uniform"].items():
        lines.append(f"| {k} | {r['n_bins']} | {r['max_relative_error']:.3e} | "
                     f"{r['generations_compared']} |")
    for k, r in metrics["C2_cascade"]["graded"].items():
        lines.append(f"| graded={k} | {r['n_bins']} | {r['max_relative_error']:.3e} | "
                     f"{r['generations_compared']} |")
    lines += ["", "## C3 observed order (N=40/80/160, r=2)", "",
              "| functional | p | GCI | certified |", "|---|---|---|---|"]
    for name, r in metrics["C3_order"]["functionals"].items():
        cert = name in metrics["C3_order"]["certified"]
        lines.append(f"| {name} | {r['p']:.4f} | {r['gci']:.3e} | {'yes' if cert else 'no'} |")
    lines += ["", "### graded ladders", "", "| grading | M0 p | M1 p | M2 p |", "|---|---|---|---|"]
    for grading, fam in metrics["C3_order"]["graded"].items():
        lines.append(f"| {grading} | {fam['M0']['p']:.4f} | {fam['M1_integral']['p']:.4f} | "
                     f"{fam['M2_integral']['p']:.4f} |")
    lines += ["", "## C5 negative control", "",
              f"- fingerprints distinct: {metrics['C5_negative_control']['fingerprints_distinct']}",
              f"- crude N={metrics['C5_negative_control']['crude_bins']} vs fine: "
              + ", ".join(f"{k}={v:.3%}" for k, v in
                          metrics['C5_negative_control']['crude_vs_fine_relative_deviation'].items()),
              "", "## C6 floor criterion (time-resolved)", "",
              "| octaves below | d0/dmin | share @t=0.05 | share @t_end |", "|---|---|---|---|"]
    for k, r in metrics["C6_floor"]["sweep"].items():
        t0 = r["floor_mass_share_over_time"][0]
        te = r["floor_mass_share_final"]
        lines.append(f"| {k} | {r['d0_over_dmin']:.2f} | {t0:.3e} | {te:.3e} |")
    thr = metrics["C6_floor"]["threshold"]
    lines += ["", f"threshold d0/dmin = {thr['threshold']}", ""]
    lines += ["## C7 erosion removal mass (grid error)", "",
              "| level | grading | removed (kg) | pivot vs integral |", "|---|---|---|---|"]
    for k, r in metrics["C7_erosion"]["levels"].items():
        lines.append(f"| {k} | {r['grading']:.1f} | {r['removed_pivot']:.6e} | "
                     f"{r['relative_difference']:.2e} |")
    dec = metrics["C7_erosion"]["grid_deviation"]
    lines += ["", "| contribution | value |", "|---|---|",
              f"| grid coarse vs fine | {dec['coarse_vs_fine']:.3%} |",
              f"| grid mid vs fine | {dec['mid_vs_fine']:.3%} |",
              f"| pivot vs integral (fine) | {dec['pivot_vs_integral_fine']:.3%} |", ""]
    (out_dir / "tables.md").write_text("\n".join(lines))
    return ["tables.md", "metrics.json"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="artifacts/p9456_n08", help="output directory")
    ap.add_argument("--quick", action="store_true", help="reduced-resolution run")
    args = ap.parse_args(argv)
    metrics = run_task_study(args.out, quick=args.quick)
    print(json.dumps({"verdict": metrics["verdict"], "checks": metrics["checks"],
                      "out": str(args.out)}, indent=2))
    return 0 if metrics["verdict"] == "PASS" else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
