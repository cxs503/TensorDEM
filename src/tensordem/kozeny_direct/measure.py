"""Direct Kozeny-constant measurement: DEM packing -> pore-scale LBM -> C(φ).

Physics
-------
The Kozeny--Carman (K-C) equation for a monodisperse sphere packing of
diameter ``d`` and porosity ``phi`` is

    k_int = phi^3 d^2 / (C (1 - phi)^2)          (K-C)

with the classical Kozeny constant ``C = 180`` (``k0 = C/36 = 5``).  The
*measurement* here is the inverse problem: run a genuine pore-scale Stokes
flow (D3Q19 lattice Boltzmann, body-force driven, no-slip bounce-back on the
voxelised grain surfaces) through a DEM-generated packing, read off the
intrinsic permeability ``k_int``, and invert (K-C) for the Kozeny constant

    C = phi^3 d^2 / (k_int (1 - phi)^2).        (K-C)^-1

The K-C formula is used only as the comparison yardstick (the classical
value 180), never as an input to the measurement.  This is the C3 link that
:mod:`tensordem.seepage.dem_measure` reports as ``withheld`` for lack of a
pore-scale solve; the pore-scale solver itself is the D3Q19 core of
:mod:`tensordem.lbmdem` with the porosity-preserving bounce-back of the
verified benchmark ``DEM-SEEPAGE-KOZENY-CARMAN`` (m32218).

Units: SI (m, s, Pa) for the reported quantities; lattice units internally.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import torch

from ..bedcoupling.packing import make_random_close_packing
from ..lbmdem import Lattice, LatticeShape, Sphere, solid_fraction
from ..lbmdem.lattice import OPPOSITE
from ..seepage.kozeny_carman import kozeny_carman_intrinsic

__all__ = [
    "KOZENY_CONSTANT_CLASSICAL",
    "KozenyDirectConfig",
    "voxelize_packing",
    "PackingBounceBack",
    "run_pore_scale_flow",
    "kozeny_constant",
    "kozeny_constant_from_kc",
    "measure_kozeny_constant",
    "kozeny_constant_sweep",
]

#: Classical Kozeny constant for packed spheres (Kozeny 1927; k0 = 5).
KOZENY_CONSTANT_CLASSICAL = 180.0


# ---------------------------------------------------------------------------
# analytic inversion (pure math, no solver)
# ---------------------------------------------------------------------------


def kozeny_constant(phi: float, d: float, k_int: float) -> float:
    """Invert the Kozeny--Carman equation for the Kozeny constant ``C``.

    ``C = phi^3 d^2 / (k_int (1 - phi)^2)``.

    Parameters
    ----------
    phi : float
        Porosity (0, 1).
    d : float
        Particle diameter (m).
    k_int : float
        Intrinsic permeability (m^2), as measured by a pore-scale solve.
    """
    if not 0.0 < phi < 1.0:
        raise ValueError(f"porosity must be in (0, 1), got {phi}")
    if d <= 0.0:
        raise ValueError(f"diameter must be positive, got {d}")
    if k_int <= 0.0:
        raise ValueError(f"permeability must be positive, got {k_int}")
    return phi**3 * d**2 / (k_int * (1.0 - phi) ** 2)


def kozeny_constant_from_kc(phi: float, d: float, C: float) -> float:
    """K-C forward map (yardstick only): ``k_int = phi^3 d^2 / (C (1-phi)^2)``."""
    if not 0.0 < phi < 1.0:
        raise ValueError(f"porosity must be in (0, 1), got {phi}")
    if C <= 0.0:
        raise ValueError(f"Kozeny constant must be positive, got {C}")
    return phi**3 * d**2 / (C * (1.0 - phi) ** 2)


# ---------------------------------------------------------------------------
# voxelisation (periodic, porosity-preserving) -- same construction as the
# verified benchmark DEM-SEEPAGE-KOZENY-CARMAN (m32218)
# ---------------------------------------------------------------------------


def voxelize_packing(
    positions: np.ndarray,
    box_length: float,
    d_phys: float,
    d_lat: int,
    L_lat: int,
    *,
    sub: int = 4,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Solid-fraction field of a *periodic* monodisperse packing on a D3Q19 lattice.

    ``positions`` are particle centres in physical units inside the periodic
    cell ``[0, box_length)^3``.  Each particle is mapped to lattice units and
    its solid fraction accumulated with periodic wrapping (own image plus the
    ``+/- L_lat`` images that overlap the cell), so a particle straddling the
    cell boundary contributes to both sides.
    """
    if L_lat < 4:
        raise ValueError("L_lat must be at least 4")
    eps = torch.zeros((L_lat, L_lat, L_lat), dtype=dtype)
    r_lat = 0.5 * d_phys * L_lat / box_length
    for pos in positions:
        c = (pos / box_length * L_lat).astype(float)
        shifts = []
        for ci in c:
            s = [0.0]
            if ci - r_lat < 0.0:
                s.append(float(L_lat))
            if ci + r_lat >= L_lat:
                s.append(-float(L_lat))
            shifts.append(s)
        for dx in shifts[0]:
            for dy in shifts[1]:
                for dz in shifts[2]:
                    c_img = (c[0] + dx, c[1] + dy, c[2] + dz)
                    if (c_img[0] + r_lat < 0.0 or c_img[0] - r_lat >= L_lat
                            or c_img[1] + r_lat < 0.0 or c_img[1] - r_lat >= L_lat
                            or c_img[2] + r_lat < 0.0 or c_img[2] - r_lat >= L_lat):
                        continue
                    eps += solid_fraction(
                        (L_lat, L_lat, L_lat), Sphere(c_img, r_lat), sub=sub, dtype=dtype
                    )
    return eps


class PackingBounceBack:
    """Partially-saturated bounce-back over a whole packing.

    ``blending="simple"`` uses ``B = eps`` (porosity-preserving: the effective
    fluid fraction ``1 - B`` equals the true fluid fraction ``1 - eps``);
    ``blending="nt"`` uses the Noble--Torczynski blend
    ``B = eps (tau-1/2) / ((1-eps) + (tau-1/2))``.
    """

    def __init__(self, lattice: Lattice, eps: torch.Tensor, *, blending: str = "simple") -> None:
        self.lattice = lattice
        self.blending_mode = blending
        self.interface = eps > 1.0e-12
        self.ix, self.iy, self.iz = torch.nonzero(self.interface, as_tuple=True)
        eps_iface = eps[self.interface]
        if blending == "simple":
            self.blending = eps_iface.clamp(0.0, 1.0).unsqueeze(0)
        elif blending == "nt":
            tau_term = lattice.tau0 - 0.5
            self.blending = (
                eps_iface * tau_term / ((1.0 - eps_iface) + tau_term)
            ).clamp(0.0, 1.0).unsqueeze(0)
        else:
            raise ValueError(f"unknown blending mode {blending!r}")
        self._opposite = torch.tensor(OPPOSITE, dtype=torch.long)
        self.n_interface = int(self.interface.sum().item())

    def apply(self, f_post: torch.Tensor) -> torch.Tensor:
        f_iface = f_post[:, self.ix, self.iy, self.iz]
        f_opp = f_iface[self._opposite]
        f_new = (1.0 - self.blending) * f_iface + self.blending * f_opp
        f_post[:, self.ix, self.iy, self.iz] = f_new
        return f_post


# ---------------------------------------------------------------------------
# pore-scale Stokes flow (body-force driven D3Q19)
# ---------------------------------------------------------------------------


def run_pore_scale_flow(
    eps: torch.Tensor,
    L_lat: int,
    *,
    tau0: float = 0.8,
    F_lat: float = 1.0e-6,
    u_guess: float | None = None,
    max_steps: int = 20000,
    min_steps: int = 500,
    sample_every: int = 50,
    rtol: float = 1.0e-6,
    dtype: str = "float64",
    blending: str = "simple",
) -> dict:
    """Body-force-driven D3Q19 Stokes flow through the voxelised packing.

    Returns the converged superficial (Darcy) velocity ``u_sup`` (mean fluid
    momentum / box volume, lattice units) and the lattice permeability
    ``k_lat = u_sup * nu / F``.
    """
    lattice = Lattice(
        LatticeShape(L_lat, L_lat, L_lat),
        tau0=tau0,
        body_force=(F_lat, 0.0, 0.0),
        dtype=dtype,
    )
    nu = (tau0 - 0.5) / 3.0
    if u_guess is None:
        u_guess = 1.0e-6
    lattice.initialize_velocity((u_guess, 0.0, 0.0))
    bb = PackingBounceBack(lattice, eps, blending=blending)

    def hook(f_post: torch.Tensor) -> torch.Tensor:
        return bb.apply(f_post)

    def measure() -> dict:
        momentum = lattice.fluid_momentum()
        u_sup = float(momentum[0].item() / lattice.shape.volume)
        rho, u = lattice.macroscopic(lattice.f)
        return {
            "u_sup": u_sup,
            "max_vel": float(u.abs().max().item()),
            "max_mach": float(u.abs().max().item() * math.sqrt(3.0)),
            "mean_rho": float(rho.mean().item()),
        }

    history: list[dict] = []
    converged = False
    prev_u = None
    t_start = time.time()
    for step in range(1, max_steps + 1):
        lattice.step(post_collision_hook=hook)
        if step % sample_every == 0:
            m = measure()
            history.append({"step": float(step), **m})
            if prev_u is not None and step >= min_steps:
                if abs(m["u_sup"] - prev_u) <= rtol * max(abs(m["u_sup"]), 1e-30):
                    converged = True
                    break
            prev_u = m["u_sup"]

    final = measure()
    k_lat = final["u_sup"] * nu / F_lat
    return {
        "u_sup_lat": final["u_sup"],
        "k_lat": k_lat,
        "nu_lat": nu,
        "F_lat": F_lat,
        "max_vel_lat": final["max_vel"],
        "max_mach": final["max_mach"],
        "mean_rho": final["mean_rho"],
        "steps": int(lattice.steps),
        "converged": bool(converged),
        "wall_time_s": time.time() - t_start,
        "history": history,
        "n_interface": bb.n_interface,
    }


# ---------------------------------------------------------------------------
# full pipeline
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KozenyDirectConfig:
    """Configuration of the direct Kozeny-constant measurement."""

    n_particles: int = 125
    d_phys: float = 1.0e-3
    d_lat: int = 16
    seed: int = 20261222
    tau0: float = 0.8
    F_lat: float = 1.0e-6
    max_steps: int = 20000
    rtol: float = 1.0e-6
    dtype: str = "float64"
    blending: str = "simple"
    C_classical: float = KOZENY_CONSTANT_CLASSICAL


def measure_kozeny_constant(
    porosity: float,
    cfg: KozenyDirectConfig | None = None,
) -> dict:
    """Full pipeline: DEM packing -> voxelise -> pore-scale LBM -> C(φ).

    Returns a dict with the measured permeability ``k_int_m2``, the inverted
    Kozeny constant ``C_measured``, the classical reference ``C_classical``,
    and the relative error ``rel_error = |C_measured - C_classical|/C_classical``.
    """
    cfg = cfg or KozenyDirectConfig()
    bed = make_random_close_packing(
        cfg.n_particles, cfg.d_phys, porosity, seed=cfg.seed
    )
    L_phys = bed.box_length
    L_lat = int(round(L_phys / cfg.d_phys * cfg.d_lat))
    if L_lat < 4:
        raise ValueError(f"lattice too small: L_lat={L_lat}")
    dx = L_phys / L_lat  # physical cell size (m)

    # K-C estimate for the initial velocity guess only (never the measurement)
    k_guess = kozeny_carman_intrinsic(porosity, cfg.d_phys, cfg.C_classical)
    nu_lat = (cfg.tau0 - 0.5) / 3.0
    u_guess = k_guess / dx**2 * cfg.F_lat / nu_lat

    eps = voxelize_packing(bed.positions, L_phys, cfg.d_phys, cfg.d_lat, L_lat)
    phi_lat = float((eps < 0.5).to(torch.float64).mean().item())

    flow = run_pore_scale_flow(
        eps, L_lat, tau0=cfg.tau0, F_lat=cfg.F_lat, u_guess=u_guess,
        max_steps=cfg.max_steps, rtol=cfg.rtol, dtype=cfg.dtype,
        blending=cfg.blending,
    )
    k_phys = flow["k_lat"] * dx**2
    C_measured = kozeny_constant(porosity, cfg.d_phys, k_phys)
    rel_error = abs(C_measured - cfg.C_classical) / cfg.C_classical
    return {
        "porosity": porosity,
        "porosity_lattice": phi_lat,
        "n_particles": cfg.n_particles,
        "d_phys_m": cfg.d_phys,
        "d_lat": cfg.d_lat,
        "L_lat": L_lat,
        "L_phys_m": L_phys,
        "dx_m": dx,
        "k_int_m2": k_phys,
        "k_lat": flow["k_lat"],
        "u_sup_lat": flow["u_sup_lat"],
        "nu_lat": flow["nu_lat"],
        "F_lat": flow["F_lat"],
        "max_vel_lat": flow["max_vel_lat"],
        "max_mach": flow["max_mach"],
        "steps": flow["steps"],
        "converged": flow["converged"],
        "wall_time_s": flow["wall_time_s"],
        "n_interface": flow["n_interface"],
        "packing_max_overlap_over_d": float(bed.max_overlap / cfg.d_phys),
        "C_measured": C_measured,
        "C_classical": cfg.C_classical,
        "rel_error": rel_error,
        "pass": bool(rel_error <= 0.15),
        "history": flow["history"],
    }


def kozeny_constant_sweep(
    porosities: Sequence[float],
    cfg: KozenyDirectConfig | None = None,
) -> list[dict]:
    """Measure C(φ) at several porosities (different packing densities)."""
    cfg = cfg or KozenyDirectConfig()
    return [measure_kozeny_constant(phi, cfg) for phi in porosities]
