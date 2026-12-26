#!/usr/bin/env python3
"""Bonded-sphere lattice plate on a Winkler foundation (rate-free static solve).

This is the solver family the design sheet of DEM-ICE-PLATE-WINKLER asks for:
"rate-free static equilibrium of the live bond network (as in
DEM-ICE-PLATE-BENDING-MOMENT)".  The bond network is the one
:class:`tensordem.dem3d.IceDEM3D` builds (13 half-space neighbours of the simple
cubic lattice, :mod:`tensordem.lattice_elasticity3d`), the stiffness is assembled
by :func:`tensordem.shear_static.shear_stiffness_matrix` and the bond stiffness is
inverted from the target Young's modulus through the same lattice modulus factor
that :func:`tensordem.ice_beam_bending.lattice_elastic_properties` uses.

Why a quarter model
-------------------
The plate is 30 characteristic lengths wide and 2 particle diameters thick at the
largest lattice resolution that fits in memory, so the full box would need ~1.2e6
particles.  The load and the lattice are mirror symmetric about ``x = 0`` and
``y = 0`` (both planes pass through lattice nodes), so the quadrant ``x >= 0,
y >= 0`` with roller conditions ``u_x = 0`` on ``x = 0`` and ``u_y = 0`` on
``y = 0`` is exact: the bonds that cross the planes carry only normal forces on
the plane nodes (their tangential components cancel pairwise by symmetry), and
those normal forces are precisely what the rollers react.

Discretisation notes
--------------------
* ``nz = round(h/d) + 1`` layers, so the thickness is the centre-to-centre span
  ``(nz-1) d = h`` -- the convention of the beam benchmark.
* The Winkler foundation acts on the **bottom** layer (``k * d^2`` per node, the
  planform area of one lattice node); the patch load acts on the **top** layer.
* ``w`` is the vertical displacement of the **mid** layer, averaged over rings.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy import sparse
from scipy.sparse import linalg as sparse_linalg

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "src"))

from tensordem import lattice_elasticity3d as lattice  # noqa: E402
from tensordem.ice_beam_bending import (  # noqa: E402
    IceBeamSpec, lattice_elastic_properties,
)
from tensordem.shear_static import shear_stiffness_matrix  # noqa: E402


def _engine_lattice(nx: int, ny: int, nz: int, spacing: float,
                    bond_stiffness: float):
    """The engine's own box lattice (``IceDEM3D``) with its live bond list."""
    from tensordem.dem3d import DEM3DConfig, IceDEM3D

    cfg = DEM3DConfig(nx=nx, ny=ny, nz=nz, radius=spacing / 2.0,
                      density=917.0, bond_stiffness=bond_stiffness,
                      contact_stiffness=1.0e5, breaking_strain=1.0e-3,
                      shear_breaking_strain=5.0e-2, contact_damping=5.0,
                      drag=2.0, fix_x_edges=False, fix_bottom=False)
    return IceDEM3D(cfg)


def verify_module_lattice_matches_engine(nx: int = 9, ny: int = 8, nz: int = 4,
                                         spacing: float = 0.05) -> dict:
    """Cross-check ``lattice_positions``/``lattice_bonds`` against the engine.

    The module claims its bond list is "identical to the topology built by
    ``IceDEM3D``"; the particle *ordering* differs (the engine runs x fastest,
    the module z fastest), so the two stiffness matrices are compared after the
    permutation that matches particles by position.
    """
    sim = _engine_lattice(nx, ny, nz, spacing, 1.0e8)
    k_engine = shear_stiffness_matrix(sim).tocsr()
    pos_engine = sim.positions.cpu().numpy()
    pos_module = lattice.lattice_positions(nx, ny, nz, spacing)
    pairs_module = lattice.lattice_bonds(nx, ny, nz)
    # match module particles to engine particles (engine z starts at 0)
    keys_e = {tuple(np.round(p - pos_engine.min(axis=0), 9)): i
              for i, p in enumerate(pos_engine)}
    perm = np.array([keys_e[tuple(np.round(p - pos_module.min(axis=0), 9))]
                     for p in pos_module], dtype=np.int64)
    if len(set(perm.tolist())) != len(perm):
        raise RuntimeError("could not match module particles to engine particles")
    pairs_perm = np.sort(perm[pairs_module], axis=1)
    pairs_engine = np.sort(sim.pairs.cpu().numpy(), axis=1)
    same_pairs = bool(np.array_equal(pairs_perm[np.lexsort(pairs_perm.T)],
                                     pairs_engine[np.lexsort(pairs_engine.T)]))
    # assemble the module lattice in engine ordering
    inv = np.empty_like(perm)
    inv[perm] = np.arange(len(perm))
    k_module = shear_stiffness_matrix(
        SimpleNamespace(
            config=SimpleNamespace(bond_stiffness=1.0e8),
            positions=torch.as_tensor(pos_module, dtype=torch.float64),
            pairs=torch.as_tensor(pairs_module, dtype=torch.long),
            alive=torch.ones(len(pairs_module), dtype=torch.bool),
        )).tocsr()
    # permute rows/cols of k_module into engine ordering
    inv_dof = np.empty(3 * len(inv), dtype=np.int64)
    for a_ in range(3):
        inv_dof[a_::3] = 3 * inv + a_
    k_perm = k_module[inv_dof][:, inv_dof]
    diff = k_perm - k_engine
    return {"identical_bond_topology": same_pairs,
            "max_abs_dK_N_per_m": float(np.abs(diff.data).max()) if diff.nnz else 0.0}


def build_quadrant(radius: float, h: float, h_over_d: float, bond_stiffness: float):
    """Quadrant lattice ``x >= 0, y >= 0`` of the engine's box lattice."""
    d = h / h_over_d
    nx = int(math.floor(radius / d + 1e-9)) + 1
    nz = int(round(h_over_d)) + 1
    sim = _engine_lattice(nx, nx, nz, d, bond_stiffness)
    pos = sim.positions.cpu().numpy().astype(float)
    pos[:, 0] -= pos[:, 0].min()
    pos[:, 1] -= pos[:, 1].min()
    sim.positions = torch.as_tensor(pos, dtype=sim.positions.dtype)
    return sim, pos, d, nx, nz


def run_dem_case(params: dict, d_case: dict, *, quick: bool = False,
                 h_over_d: float = 2.0, radius: float | None = None) -> dict:
    """Solve the benchmark case on the bonded-sphere lattice and probe it."""
    h = params["plate_thickness"]
    E = params["E_ice"]
    P = params["load_P"]
    k_w = d_case["k"]
    l = d_case["l"]
    a = d_case["a"]

    # lattice resolution: the largest that fits (see dem_route_feasibility.py)
    if radius is None:
        radius = 6.0 if quick else 16.0
    # bond stiffness from the engine's own lattice calibration
    d = h / h_over_d
    nx = int(math.floor(radius / d + 1e-9)) + 1
    spec = IceBeamSpec(length_m=(nx - 1) * d, width_m=(nx - 1) * d,
                       thickness_m=h, particle_diameter_m=d,
                       target_young_modulus_Pa=E)
    props = lattice_elastic_properties(spec)
    bond_stiffness = props["bond_stiffness_N_m"]

    sim, pos, d, nx, nz = build_quadrant(radius, h, h_over_d, bond_stiffness)
    pairs = sim.pairs.cpu().numpy()

    t0 = time.time()
    k_mat = shear_stiffness_matrix(sim).tocsr()
    t_asm = time.time() - t0

    n = len(pos)
    z = pos[:, 2]
    bottom = np.isclose(z, z.min())
    top = np.isclose(z, z.max())
    # the engine's box lattice starts at z = 0, so the middle layer of the
    # (nz - 1) * d thick slab sits at z = (nz - 1) d / 2, not at z = 0
    mid = np.isclose(z, 0.5 * (z.min() + z.max()))

    # Winkler foundation on the bottom layer (k per unit planform area, d^2 per node)
    diag = np.zeros(3 * n)
    diag[3 * np.flatnonzero(bottom) + 2] = k_w * d * d
    k_mat = k_mat + sparse.diags(diag, format="csr")

    # patch load on the top layer, quadrant share P/4 with symmetry multiplicity
    ii = np.round(pos[:, 0] / d).astype(int)
    jj = np.round(pos[:, 1] / d).astype(int)
    full_nodes = {(i, j) for i in range(-nx, nx + 1) for j in range(-nx, nx + 1)
                  if (i * d) ** 2 + (j * d) ** 2 <= a * a}
    n_full = len(full_nodes)
    load = np.zeros(3 * n)
    applied = 0.0
    for idx in np.flatnonzero(top & (np.hypot(pos[:, 0], pos[:, 1]) <= a + 1e-12)):
        i, j = int(ii[idx]), int(jj[idx])
        if (i, j) not in full_nodes:
            continue
        mult = 1.0
        if i == 0:
            mult *= 0.5
        if j == 0:
            mult *= 0.5
        f = P / n_full * mult
        load[3 * idx + 2] += f
        applied += f

    # roller conditions on the symmetry planes
    constrained = np.zeros(3 * n, dtype=bool)
    constrained[3 * np.flatnonzero(np.isclose(pos[:, 0], 0.0)) + 0] = True
    constrained[3 * np.flatnonzero(np.isclose(pos[:, 1], 0.0)) + 1] = True
    free = ~constrained

    t0 = time.time()
    k_free = k_mat[free][:, free].tocsc()
    solver = "splu"
    iterations = 0
    try:
        lu = sparse_linalg.splu(k_free, permc_spec="MMD_AT_PLUS_A")
        u_free = lu.solve(load[free])
        rel_res = float(np.linalg.norm(k_free @ u_free - load[free])
                        / np.linalg.norm(load[free]))
    except Exception as exc:                                  # pragma: no cover
        solver = f"cg (splu failed: {type(exc).__name__})"
        diag_pre = 1.0 / k_free.diagonal()
        m_inv = sparse.diags(diag_pre)
        u_free, info = sparse_linalg.cg(k_free, load[free], rtol=1e-8, maxiter=400000,
                                        M=m_inv)
        iterations = int(info)
        rel_res = float(np.linalg.norm(k_free @ u_free - load[free])
                        / np.linalg.norm(load[free]))
    t_solve = time.time() - t0

    u = np.zeros(3 * n)
    u[free] = u_free
    w_mid = u[2::3][mid]
    x_mid = pos[mid, 0]
    y_mid = pos[mid, 1]
    r_mid = np.hypot(x_mid, y_mid)
    r_bot = np.hypot(pos[bottom, 0], pos[bottom, 1])
    w_bot = u[2::3][bottom]

    probes = {}
    for name, r_t in (("w_at_r_half_l", 0.5 * l), ("w_at_r_l", l),
                      ("w_at_r_half_design_l", 0.5 * d_case["l_design_sheet"]),
                      ("w_at_r_design_l", d_case["l_design_sheet"])):
        mask = np.abs(r_mid - r_t) <= 0.5 * d
        if not np.any(mask):
            probes[name] = {"value": float("nan"), "radius_m": r_t,
                            "note": "radius outside the lattice"}
            continue
        vals = w_mid[mask]
        probes[name] = {"value": float(vals.mean()),
                        "azimuthal_std": float(vals.std()),
                        "n_nodes": int(mask.sum()), "radius_m": r_t}
    probes["w_centre"] = {"value": float(w_mid[np.argmin(r_mid)]), "radius_m": 0.0}
    # diagnostic: the foundation (bottom) layer, to show the through-thickness
    # spread of the coarse 3-layer lattice
    for name, r_t in (("w_at_r_half_l_foundation_layer", 0.5 * l),
                      ("w_at_r_l_foundation_layer", l)):
        mask = np.abs(r_bot - r_t) <= 0.5 * d
        if np.any(mask):
            probes[name] = {"value": float(w_bot[mask].mean()), "radius_m": r_t,
                            "n_nodes": int(mask.sum())}
    if np.isfinite(probes["w_at_r_l"]["value"]) and probes["w_at_r_l"]["value"] != 0.0:
        probes["shape_ratio_w_half_over_w_l"] = {
            "value": probes["w_at_r_half_l"]["value"] / probes["w_at_r_l"]["value"]}

    reaction = float(np.sum(k_w * d * d * u[2::3][bottom]))

    # isotropic-equivalent rigidity implied by the centre deflection
    # (w(0) = P / (8 sqrt(k D)) for an infinite isotropic plate; the quarter
    # model reproduces the full-plate centre deflection, so the *full* load P
    # enters, not P/4)
    w0 = probes["w_centre"]["value"]
    d_eff = (P / (8.0 * w0)) ** 2 / k_w if w0 > 0.0 else float("nan")

    # radial profile (quadrant angular average) for the report figure
    edges = np.linspace(0.0, 3.5 * l, 71)
    idx = np.digitize(r_mid, edges) - 1
    prof_r, prof_w, prof_s = [], [], []
    for b in range(len(edges) - 1):
        m = idx == b
        if np.any(m):
            prof_r.append(float(r_mid[m].mean()))
            prof_w.append(float(w_mid[m].mean()))
            prof_s.append(float(w_mid[m].std()))

    return {
        "solver": "bonded-sphere lattice (tensordem.dem3d bond network) + "
                  "tensordem.shear_static.shear_stiffness_matrix, rate-free "
                  "static equilibrium, quarter symmetry",
        "h_over_d": h_over_d,
        "particle_diameter_m": d,
        "n_layers": nz,
        "domain_half_width_m": (nx - 1) * d,
        "n_particles": n,
        "n_bonds": int(len(pairs)),
        "n_dof_free": int(free.sum()),
        "bond_stiffness_N_m": bond_stiffness,
        "lattice_modulus_factor": props["modulus_factor"],
        "lattice_nu": props["poisson_ratio"],
        "lattice_zener_anisotropy": props["zener_anisotropy"],
        "linear_solver": solver,
        "cg_info": iterations,
        "relative_residual": rel_res,
        "assembly_s": t_asm,
        "solve_s": t_solve,
        "applied_load_N": applied,
        "applied_over_quarter_load": applied / (0.25 * P),
        "foundation_reaction_N": reaction,
        "D_eff_from_centre_Nm": d_eff,
        "D_eff_over_D_isotropic": d_eff / d_case["D"],
        "l_eff_from_centre_m": (d_eff / k_w) ** 0.25 if d_eff > 0 else float("nan"),
        "reaction_over_quarter_load": reaction / (0.25 * P),
        "probes": probes,
        "profile": {"r_m": prof_r, "w_m": prof_w, "w_std_m": prof_s},
    }


if __name__ == "__main__":
    print(json.dumps(verify_module_lattice_matches_engine(), indent=2))
