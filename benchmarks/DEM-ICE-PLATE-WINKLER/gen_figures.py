#!/usr/bin/env python3
"""Figures for the DEM-ICE-PLATE-WINKLER report (all numbers read from JSON).

Reads ``results.json`` (Kirchhoff plate study), ``results_dem_r16.json``
(bonded-sphere lattice run), ``ref_check.json``, ``dem_route_feasibility.json``
and ``field_baseline.npz`` and writes PNGs into ``figures/`` plus
``figures.json`` (base64 payload for the report).

Run:  ``python benchmarks/DEM-ICE-PLATE-WINKLER/gen_figures.py``
"""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "src"))

from tensordem import plate_on_foundation as pof  # noqa: E402

FIGDIR = HERE / "figures"


def _load(name: str):
    path = HERE / name
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def analytic_profile(radii: np.ndarray, d: dict, load: float) -> np.ndarray:
    return pof.patch_load_deflection(radii, load=load, radius=d["a"],
                                     rigidity=d["D"], modulus=d["k"])


def fig_field(d: dict, field) -> dict:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    x = field["x"].reshape(field["ny"], field["nx"])
    y = field["y"].reshape(field["ny"], field["nx"])
    w = field["w"].reshape(field["ny"], field["nx"]) * 1e3
    half = float(field["half_width"])
    l, a = float(field["l"]), float(field["a"])
    ax = axes[0]
    levels = np.linspace(0.0, float(w.max()), 41)
    cf = ax.contourf(x, y, w, levels=levels, cmap="viridis")
    for r, style in ((0.5 * l, "--"), (l, "--")):
        ax.add_patch(plt.Circle((0, 0), r, fill=False, ls=style, lw=0.9, color="w"))
    ax.add_patch(plt.Circle((0, 0), a, fill=False, lw=1.2, color="r"))
    ax.set_xlim(-half, half)
    ax.set_ylim(-half, half)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(f"FEM deflection w(x,y) [mm], patch a = {a:.3f} m (red)\n"
                 f"probe rings r = l/2, l (white dashed)")
    fig.colorbar(cf, ax=ax, label="w [mm]")
    ax = axes[1]
    r = np.hypot(field["x"], field["y"])
    m = r <= 2.6 * l
    ax.tricontourf(field["x"][m], field["y"][m], field["w"][m] * 1e3, levels=40,
                   cmap="viridis")
    for rr, style in ((0.5 * l, "--"), (l, "--")):
        ax.add_patch(plt.Circle((0, 0), rr, fill=False, ls=style, lw=0.9, color="w"))
    ax.add_patch(plt.Circle((0, 0), a, fill=False, lw=1.2, color="r"))
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title("zoom on the loaded region (|r| < 2.6 l)")
    fig.tight_layout()
    return {"name": "fig1_field",
            "caption": "Kirchhoff/ACM plate on a Winkler foundation: deflection "
                       "field of the benchmark case; load patch (red), probe rings "
                       "r = l/2 and r = l (white dashed).",
            "fig": fig}


def fig_profile(d: dict, results: dict, dem: dict) -> dict:
    l = d["l"]
    r = np.linspace(1e-3, 3.5 * l, 400)
    w_ref = analytic_profile(r, d, 10000.0)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    ax = axes[0]
    ax.plot(r / l, w_ref * 1e3, "k-", lw=2.0, label="analytic (kei, patch a=0.05l)")
    base = results["routes"].get("plate_fem/baseline") if results else None
    if base and "profile" in base:
        pr = np.array(base["profile"]["r_m"])
        pw = np.array(base["profile"]["w_m"])
        ps = np.array(base["profile"]["w_std_m"])
        ax.plot(pr / l, pw * 1e3, "o", ms=3, color="tab:blue",
                label="plate FEM (ring average)")
        ax.fill_between(pr / l, (pw - ps) * 1e3, (pw + ps) * 1e3, color="tab:blue",
                        alpha=0.25, lw=0)
    if dem and "profile" in dem:
        pr = np.array(dem["profile"]["r_m"])
        pw = np.array(dem["profile"]["w_m"])
        ax.plot(pr / l, pw * 1e3, "s", ms=3, color="tab:red",
                label=f"bonded-sphere lattice, h/d = {dem.get('h_over_d', 2)}")
    for rr in (0.5, 1.0):
        ax.axvline(rr, color="0.6", lw=0.8, ls=":")
    ax.set_xlabel("r / l")
    ax.set_ylabel("w [mm]")
    ax.set_title("radial deflection profile")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax = axes[1]
    if base and "profile" in base:
        pr = np.array(base["profile"]["r_m"])
        pw = np.array(base["profile"]["w_m"])
        ok = pr > 0.2 * l
        ax.plot(pr[ok] / l, pw[ok] / analytic_profile(pr[ok], d, 10000.0),
                "o-", ms=3, color="tab:blue", label="plate FEM / analytic")
    if dem and "profile" in dem:
        pr = np.array(dem["profile"]["r_m"])
        pw = np.array(dem["profile"]["w_m"])
        ok = pr > 0.2 * l
        ax.plot(pr[ok] / l, pw[ok] / analytic_profile(pr[ok], d, 10000.0),
                "s-", ms=3, color="tab:red", label="bonded-sphere lattice / analytic")
    ax.axhline(1.0, color="k", lw=1.0)
    ax.axhspan(0.9, 1.1, color="0.85", zorder=0, label="+-10 % tolerance band")
    ax.set_xlabel("r / l")
    ax.set_ylabel("w / w_analytic")
    ax.set_title("ratio to the analytic profile")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return {"name": "fig2_profile",
            "caption": "Radial deflection profile: analytic Kelvin solution for the "
                       "finite patch (black), Kirchhoff plate FEM (blue), bonded-sphere "
                       "lattice at h/d = 2 (red); right: ratio to the analytic profile.",
            "fig": fig}


def fig_convergence(results: dict, feasibility: dict, dem: dict, dem12=None) -> dict:
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.2))
    probes = ("w_at_r_l", "w_at_r_half_l", "shape_ratio_w_half_over_w_l")
    labels = ("w(l)", "w(l/2)", "shape ratio")
    colors = ("tab:blue", "tab:orange", "tab:green")
    if results:
        rows = []
        for key, res in results["routes"].items():
            if not key.startswith("plate_fem/") or "comparison" not in res:
                continue
            rows.append((key.split("/")[-1], res))
        dom = [(n, r) for n, r in rows if n.startswith("domain_") or n == "baseline"]
        dom.sort(key=lambda t: t[1]["r_over_l"])
        ax = axes[0]
        for p, lab, c in zip(probes, labels, colors):
            ax.plot([r["r_over_l"] for _, r in dom],
                    [100 * r["comparison"][p]["rel_error"] for _, r in dom],
                    "o-", color=c, label=lab)
        ax.axhline(10.0, color="r", ls="--", lw=1.0)
        ax.set_xlabel("domain half width R / l")
        ax.set_ylabel("rel. error [%]")
        ax.set_title("domain-size convergence (60 cells/l)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        mesh = [(n, r) for n, r in rows if n.startswith("mesh_") or n == "baseline"]
        mesh.sort(key=lambda t: t[1]["cells_per_l"])
        ax = axes[1]
        for p, lab, c in zip(probes, labels, colors):
            ax.plot([r["cells_per_l"] for _, r in mesh],
                    [100 * r["comparison"][p]["rel_error"] for _, r in mesh],
                    "o-", color=c, label=lab)
        ax.axhline(10.0, color="r", ls="--", lw=1.0)
        ax.set_xlabel("cells per characteristic length")
        ax.set_ylabel("rel. error [%]")
        ax.set_title("mesh convergence (R = 5 l)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    ax = axes[2]
    if feasibility:
        rows = feasibility["predictions"]
        for p, lab, c in zip(probes, labels, colors):
            key = {"w_at_r_l": "rel_error_w_at_r_l",
                   "w_at_r_half_l": "rel_error_w_at_r_half_l",
                   "shape_ratio_w_half_over_w_l": "rel_error_shape_ratio"}[p]
            ax.plot([r["h_over_d"] for r in rows], [100 * r[key] for r in rows],
                    "o-", color=c, label=lab + " (predicted)")
        for run_, marker in ((dem, "*"), (dem12, "P")):
            if run_ and "comparison" in run_:
                for p, lab, c in zip(probes, labels, colors):
                    ax.plot([run_["h_over_d"]],
                            [100 * run_["comparison"][p]["rel_error"]], marker,
                            ms=13, color=c,
                            label=lab + f" (measured, R={run_['domain_half_width_m']:.0f} m)")
    ax.axhline(10.0, color="r", ls="--", lw=1.0)
    ax.set_xscale("log")
    ax.set_xlabel("lattice resolution h/d")
    ax.set_ylabel("rel. error [%]")
    ax.set_title("bonded-sphere route: anisotropy + h/d excess")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return {"name": "fig3_convergence",
            "caption": "Convergence of the Kirchhoff plate route in domain size and "
                       "mesh (left, middle); bonded-sphere prediction from lattice "
                       "anisotropy plus measured h/d excess, with the measured runs "
                       "(right).",
            "fig": fig}


def fig_refcheck(ref_check: dict) -> dict:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    radii = np.array(ref_check["radii_m"])
    l = ref_check["derived"]["l_plate_m"]
    ax = axes[0]
    for key, style in (("R1_kelvin_point_closed_form", "o-"), ("R2_module_hankel_patch", "s--"),
                       ("R3_own_hankel_patch", "^:"),
                       ("R4_axisymmetric_fd_patch", "v-.")):
        vals = ref_check["routes"][key]
        if isinstance(vals, dict):
            vals = vals["n_per_l=400"]
        ax.plot(radii / l, np.array(vals) * 1e3, style, ms=5, label=key)
    ax.set_xlabel("r / l")
    ax.set_ylabel("w [mm]")
    ax.set_title("reference verification: four independent routes")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    ax = axes[1]
    names = ["w(l)\ndesign sheet", "w(l)\nverified", "shape ratio\ndesign sheet",
             "shape ratio\nverified"]
    vals = [ref_check["design_sheet"]["w_at_r_l_claimed_m"],
            ref_check["reference"]["w_at_r_l"],
            ref_check["design_sheet"]["shape_ratio_claimed"],
            ref_check["reference"]["shape_ratio_w_half_over_w_l"]]
    ax.bar(range(4), vals, color=["tab:red", "tab:blue", "tab:red", "tab:blue"])
    ax.set_yscale("log")
    ax.set_xticks(range(4))
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylabel("value (log scale)")
    ax.set_title("design sheet vs verified reference")
    for i, v in enumerate(vals):
        ax.text(i, v * 1.3, f"{v:.4g}", ha="center", fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    return {"name": "fig4_refcheck",
            "caption": "Reference verification. Left: four independent routes agree "
                       "to 6e-4. Right: design sheet's claimed values against the "
                       "verified ones (claimed deflection is 6.8e4 times too small).",
            "fig": fig}


def main() -> None:
    FIGDIR.mkdir(exist_ok=True)
    results = _load("results.json")
    dem = _load("results_dem_r16_v2.json") or _load("results_dem_r16.json")
    if dem is not None and "routes" in dem:
        dem = dem["routes"].get("bonded_sphere_lattice", dem)
    dem12 = _load("results_dem_r12_v2.json") or _load("results_dem_r12.json")
    if dem12 is not None and "routes" in dem12:
        dem12 = dem12["routes"].get("bonded_sphere_lattice", dem12)
    ref_check = _load("ref_check.json")
    feasibility = _load("dem_route_feasibility.json")
    field = None
    fpath = HERE / "field_baseline.npz"
    if fpath.exists():
        field = dict(np.load(fpath))

    d = None
    if results:
        d = results["derived"]
    elif ref_check:
        dd = ref_check["derived"]
        d = {"D": dd["D_Nm"], "k": dd["k_N_per_m3"], "l": dd["l_plate_m"],
             "a": dd["patch_radius_m"]}

    payload = []
    figs = []
    if field is not None and d is not None:
        figs.append(fig_field(d, field))
    if d is not None and (results or dem):
        figs.append(fig_profile(d, results, dem))
    if results or feasibility:
        figs.append(fig_convergence(results, feasibility, dem, dem12))
    if ref_check:
        figs.append(fig_refcheck(ref_check))

    for item in figs:
        path = FIGDIR / f"{item['name']}.png"
        item["fig"].savefig(path, dpi=100)
        plt.close(item["fig"])
        # the report endpoint silently drops payloads above ~250 kB, so the PNGs
        # are palette-quantised (target ~15-30 kB each) before being embedded
        try:
            from PIL import Image
            with Image.open(path) as im:
                im.convert("RGB").quantize(colors=48).save(path, optimize=True)
        except Exception as exc:                              # pragma: no cover
            print(f"quantisation skipped for {path}: {exc}")
        with open(path, "rb") as f:
            payload.append({"name": item["name"], "caption": item["caption"],
                            "png_base64": base64.b64encode(f.read()).decode()})
        print(f"written {path} ({path.stat().st_size // 1024} kB)")
    with open(HERE / "figures.json", "w") as f:
        json.dump(payload, f)
    print(f"written {HERE / 'figures.json'}")


if __name__ == "__main__":
    main()
