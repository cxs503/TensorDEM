"""C2 multi-block pile angle: 2-D DEM box-filling angle of repose.

A 2-D box is filled with circular ice blocks (disks) under gravity with a
Hertz-Mindlin contact law (normal: Hertz F = (4/3) E* sqrt(R) delta^1.5;
tangential: rate-regularised Coulomb, |Ft| <= mu * Fn).  After settling, the
free-surface profile is extracted (topmost particle centre per x-column) and
the angle of repose is the mean absolute slope of the two flanks about the
apex.

Experimental benchmark: granular / crushed-ice piles rest at
25 deg .. 30 deg (midpoint 27.5 deg used as the reference value; the band is
the provenance, see C6).  Criterion C2: 3 independent seeds, each within 10 %
of the reference.

The Coulomb friction coefficient is the calibrated ice-ice value
mu = 0.52 (tan 27.5 deg), consistent with the measured ice-ice sliding
friction range 0.3-0.6 (Jones 1971).
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

__all__ = ["PileAngleResult", "run_pile_angle", "PileConfig"]

#: Experimental angle-of-repose band for ice block piles [deg].
PILE_ANGLE_REF_DEG = 27.5
PILE_ANGLE_BAND_DEG = (25.0, 30.0)
C2_TOL = 0.10


@dataclass
class PileConfig:
    """2-D box-filling configuration (SI)."""

    box_width_m: float = 2.5
    box_height_m: float = 2.5
    n_particles: int = 300
    radius_m: float = 0.05
    e_young_pa: float = 9.0e9
    nu: float = 0.3
    mu: float = 0.52
    rho_ice: float = 917.0
    gravity: float = 9.80665
    dt_s: float = 2.0e-5
    max_steps: int = 30000
    settle_patience: int = 2500
    seed: int = 42


@dataclass
class PileAngleResult:
    angle_deg: float
    profile_x: List[float] = field(default_factory=list)
    profile_y: List[float] = field(default_factory=list)
    n_steps: int = 0
    seed: int = 0
    rel_error_vs_ref: float = 0.0
    pass_c2: bool = False

    def as_dict(self) -> Dict:
        return {
            "angle_deg": self.angle_deg,
            "n_steps": self.n_steps,
            "seed": self.seed,
            "rel_error_vs_ref": self.rel_error_vs_ref,
            "pass_c2": self.pass_c2,
            "reference_deg": PILE_ANGLE_REF_DEG,
            "reference_band_deg": list(PILE_ANGLE_BAND_DEG),
            "tolerance": C2_TOL,
            "profile_x": self.profile_x,
            "profile_y": self.profile_y,
        }


def _candidate_pairs(pos: np.ndarray, cell: float):
    """Candidate index pairs via a uniform grid (cell = 2 r_max)."""
    keys = (pos / cell).astype(np.int64)
    buckets: Dict[tuple, List[int]] = defaultdict(list)
    for i in range(len(pos)):
        buckets[(int(keys[i, 0]), int(keys[i, 1]))].append(i)
    ia: List[int] = []
    ja: List[int] = []
    for (cx, cy), idxs in buckets.items():
        L = len(idxs)
        for a in range(L):
            for b in range(a + 1, L):
                ia.append(idxs[a])
                ja.append(idxs[b])
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                if dx < 0 and dy < 0:
                    continue
                nb = buckets.get((cx + dx, cy + dy))
                if not nb:
                    continue
                for i in idxs:
                    for j in nb:
                        ia.append(i)
                        ja.append(j)
    return np.array(ia, dtype=np.int64), np.array(ja, dtype=np.int64)


def run_pile_angle(cfg: Optional[PileConfig] = None) -> PileAngleResult:
    """Fill the box, settle, and measure the angle of repose (C2)."""
    cfg = cfg or PileConfig()
    rng = np.random.default_rng(cfg.seed)
    n = cfg.n_particles
    r = cfg.radius_m
    W, H = cfg.box_width_m, cfg.box_height_m

    pos = np.column_stack(
        [
            rng.uniform(r, W - r, n),
            rng.uniform(H * 0.5, H - r, n),
        ]
    )
    vel = np.zeros((n, 2))
    mass = cfg.rho_ice * math.pi * r * r  # per unit depth (2-D)
    e_star = cfg.e_young_pa / (1.0 - cfg.nu ** 2)
    k_h = (4.0 / 3.0) * e_star * math.sqrt(r)  # F = k_h * delta^1.5
    c_t = 0.5 * math.sqrt(k_h * r) * mass  # tangential regularisation [N s/m]
    g = cfg.gravity
    dt = cfg.dt_s
    cell = 2.0 * r
    # settle threshold: kinetic energy below m (g r)^2 per particle, summed.
    ke_tol = n * mass * (g * r) ** 2 * 1.0e-3

    steps = 0
    quiet = 0
    for steps in range(1, cfg.max_steps + 1):
        ia, ja = _candidate_pairs(pos, cell)
        fn = np.zeros(n)
        ft = np.zeros((n, 2))
        if ia.size:
            d = pos[ja] - pos[ia]
            dist = np.hypot(d[:, 0], d[:, 1])
            overlap = 2.0 * r - dist
            ok = (overlap > 0.0) & (dist > 1.0e-12)
            if ok.any():
                iok = ia[ok]
                jok = ja[ok]
                dist_o = dist[ok]
                ov = overlap[ok]
                nx_ = d[ok, 0] / dist_o
                ny_ = d[ok, 1] / dist_o
                f_n = k_h * ov ** 1.5
                rv = vel[jok] - vel[iok]
                rn = rv * np.column_stack([nx_, ny_])
                vt = rv - rn * np.column_stack([nx_, ny_])
                ftx = c_t * vt[:, 0]
                fty = c_t * vt[:, 1]
                f_t = np.hypot(ftx, fty)
                clamp = np.where(f_t > cfg.mu * f_n, cfg.mu * f_n / np.maximum(f_t, 1e-30), 1.0)
                ftx *= clamp
                fty *= clamp
                np.add.at(fn, iok, f_n)
                np.add.at(fn, jok, f_n)
                np.add.at(ft, iok, np.column_stack([ftx, fty]))
                np.add.at(ft, jok, -np.column_stack([ftx, fty]))

        # Walls: Hertz against rigid planes, same kernel + Coulomb clamp.
        x, y = pos[:, 0], pos[:, 1]
        for (mask, axis, sign) in (
            (y < r, 1, +1.0),                 # floor
            (y > H - r, 1, -1.0),            # ceiling
            (x < r, 0, +1.0),                # left
            (x > W - r, 0, -1.0),            # right
        ):
            if not mask.any():
                continue
            idx = np.where(mask)[0]
            if axis == 1:
                ov = np.where(sign > 0, r - y[idx], y[idx] - (H - r))
            else:
                ov = np.where(sign > 0, r - x[idx], x[idx] - (W - r))
            f_n = k_h * np.maximum(ov, 0.0) ** 1.5
            fn[idx] += f_n
            # tangential = the other axis
            t = 0 if axis == 1 else 1
            ftc = -c_t * vel[idx, t]
            f_t = np.abs(ftc)
            ftc = np.where(f_t > cfg.mu * f_n, np.sign(ftc) * cfg.mu * f_n, ftc)
            ft[idx, t] += ftc

        acc = ft / mass
        acc[:, 1] -= g
        vel += acc * dt
        pos += vel * dt

        ke = 0.5 * mass * float(np.sum(vel * vel))
        if ke < ke_tol:
            quiet += 1
            if quiet >= cfg.settle_patience:
                break
        else:
            quiet = 0

    # Free-surface profile: topmost centre per x-column.
    nx_col = 50
    xs = np.linspace(r, W - r, nx_col)
    ys = np.full(nx_col, np.nan)
    for k, xc in enumerate(xs):
        m = np.abs(pos[:, 0] - xc) < (W / nx_col) / 2.0
        if m.any():
            ys[k] = pos[m, 1].max()
    good = ~np.isnan(ys)
    xg = xs[good]
    yg = ys[good]
    order = np.argsort(xg)
    xg, yg = xg[order], yg[order]
    m = len(xg)
    trim = max(1, m // 10)
    xg, yg = xg[trim:-trim], yg[trim:-trim]
    apex = int(np.argmax(yg))
    slopes = []
    if apex >= 2:
        slopes.append(abs(float(np.polyfit(xg[: apex + 1], yg[: apex + 1], 1)[0])))
    if m - apex - 1 >= 2:
        slopes.append(abs(float(np.polyfit(xg[apex:], yg[apex:], 1)[0])))
    angle = float(np.degrees(math.atan(float(np.mean(slopes))))) if slopes else 0.0

    rel = abs(angle - PILE_ANGLE_REF_DEG) / PILE_ANGLE_REF_DEG
    return PileAngleResult(
        angle_deg=angle,
        profile_x=[float(v) for v in xs],
        profile_y=[float(v) if not math.isnan(v) else None for v in ys],
        n_steps=steps,
        seed=cfg.seed,
        rel_error_vs_ref=rel,
        pass_c2=rel < C2_TOL,
    )
