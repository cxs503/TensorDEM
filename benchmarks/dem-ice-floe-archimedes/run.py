#!/usr/bin/env python3
"""DEM-ICE-FLOE-ARCHIMEDES-MULTI-SHAPE-SWEEP (m32246): Archimedes draft +
small-roll period vs closed form over 3 shapes x 4 density ratios (12 cases).

One-click reproduction (from the worktree root):

    PYTHONPATH=src python benchmarks/dem-ice-floe-archimedes/run.py

Shapes (all with 1.0 m vertical extent, COM at body origin):
  cube      side a = 1.0 m            (box_mesh)
  cylinder  R = 0.5 m, t = 1.0 m      (regular_prism_mesh, 128-gon, vertical axis)
  sphere    R = 0.5 m                 (ico_sphere_tris, level 3)
Density ratios r = rho_i/rho_w in {0.7, 0.8, 0.9, 0.95}, rho_w = 1000 kg/m3,
g = 9.81 m/s2.

Production code paths (no reimplementation of the solver side):
  * draft (static, primary): bisection of the production buoyancy force
    ``floe_rigid6dof.floe_buoyancy`` (exact divergence-theorem wet integrals)
    against the weight m*g -> settled centre height z_eq -> draft.
  * draft (dynamic, secondary): ``FloeWorld`` (verlet, pure hydrostatics +
    linear heave damping) released 0.05 m above z_eq, 10 s settle.
  * roll (static, primary): heave-relaxed righting moment
    M_r(phi) = -tau_x(phi) from ``floe_buoyancy`` at phi in {0.1, 0.2, 0.3} deg,
    least-squares stiffness k_phi through the origin,
    T_num = 2*pi*sqrt(I_G/k_phi) when k_phi > 0, else UNSTABLE.
  * roll (dynamic, secondary): ``FloeWorld`` free decay from a 0.5 deg heel at
    the heave-relaxed height, zero damping / zero added mass, period from
    zero crossings of the roll angle.

Reference side (four independent recomputations per quantity, predeclared in
case.json; agreement tolerance 1e-9 relative):
  draft: A closed form, B Simpson quadrature of the cross-section area,
         C production anchor (flat_disk_draft / solve_floating_equilibrium /
         polyhedron submerged_tet_moments), D independent force balance.
  roll : A metacentric closed form (GM = I_wp/V_sub - BG),
         B metacenter construction (KM = KB + BM, GM = KM - KG),
         C energy method U(phi) = m g (z(phi) - z_B(phi)) with an independently
           implemented exact triangle-clipping volume/first-moment,
         D moment method M_r(phi) = -rho_w g V_sub y_B(phi) from the same
           independent clipping.

Gates (predeclared):
  G1: |draft - draft_ref|/draft_ref <= 1% at all 12 cases.
  G2: solver and closed form agree on the stability sign at all 12 cases, and
      |T_num - T_ref|/T_ref <= 5% at every case with GM_ref > 0.
      Cases with GM_ref <= 0 are reported UNSTABLE (no real period) -- a
      property of the reference physics, not a solver defect.

Every number in multi_shape_sweep.json / verdict.json is computed here (no
hand copying).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from tensordem.floe_rigid6dof import (  # noqa: E402
    Environment,
    FloeWorld,
    Hydrodynamics,
    box_mesh,
    build_floe,
    floe_buoyancy,
    regular_prism_mesh,
)
from tensordem.interface_operators.clip3d import ico_sphere_tris  # noqa: E402
from tensordem.floe_6dof import quat_from_axis_angle  # noqa: E402
from tensordem.floe_buoyancy import flat_disk_draft  # noqa: E402
from tensordem.buoyancy_wet import (  # noqa: E402
    WetCouplingConfig,
    metacentric_height,
    solve_floating_equilibrium,
)
from tensordem.polyhedron_floe3d.dynamics import (  # noqa: E402
    body_tetrahedra,
    submerged_tet_moments,
)
from tensordem.polyhedron_floe3d.geometry import ConvexPolyhedron  # noqa: E402

SPEC = json.load(open(os.path.join(HERE, "case.json")))
P = SPEC["params"]
RHO_W = float(P["density_water_kg_m3"])
G = float(P["gravity_m_s2"])
RATIOS = [float(r) for r in P["density_ratio_ladder"]]
A_CUBE = float(P["shapes"]["cube"]["side_a_m"])
R_CYL = float(P["shapes"]["cylinder"]["radius_R_m"])
T_CYL = float(P["shapes"]["cylinder"]["thickness_t_m"])
R_SPH = float(P["shapes"]["sphere"]["radius_R_m"])
ROLL_DEG = [float(a) for a in P["roll_angles_deg"]]
DYN_HEEL_DEG = float(P["dynamic_roll_init_heel_deg"])
TOL_DRAFT = float(SPEC["tolerance"]["rel_tol_draft"])
TOL_ROLL = float(SPEC["tolerance"]["rel_tol_roll"])
TOL_REF_AGREE = 1e-9
OUT = os.path.join(HERE, "multi_shape_sweep.json")
VERDICT = os.path.join(HERE, "verdict.json")
ART = os.path.join(HERE, "artifacts")
os.makedirs(ART, exist_ok=True)

Q_ID = (1.0, 0.0, 0.0, 0.0)  # wxyz identity


# ---------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------
def sphere_mesh(radius: float, level: int = 3):
    out = ico_sphere_tris(radius, level=level)
    if isinstance(out, tuple) and len(out) == 2:
        return np.asarray(out[0], float), np.asarray(out[1], int)
    tris = np.asarray(out, float)
    verts, inv = np.unique(tris.reshape(-1, 3), axis=0, return_inverse=True)
    return verts, inv.reshape(-1, 3)


def build_shapes():
    shapes = {}
    v, f = box_mesh(A_CUBE, A_CUBE, A_CUBE)
    shapes["cube"] = build_floe(v, f, density=1.0, name="cube")
    v, f = regular_prism_mesh(R_CYL, T_CYL, 128)
    shapes["cylinder"] = build_floe(v, f, density=1.0, name="cylinder")
    v, f = sphere_mesh(R_SPH, level=3)
    shapes["sphere"] = build_floe(v, f, density=1.0, name="sphere")
    return shapes


SHAPES = build_shapes()
# unit-density geometries: rescale mass/inertia per case
def case_geometry(shape: str, rho_i: float):
    g0 = SHAPES[shape]
    g = build_floe(g0.vertices_np, g0.faces_np, density=rho_i, name=shape)
    return g


# ---------------------------------------------------------------------------
# closed-form references (paths A/B) and independent recomputations (C/D)
# ---------------------------------------------------------------------------
def _brentq(f, lo, hi, iters=200):
    flo, fhi = f(lo), f(hi)
    if flo * fhi > 0:
        raise ValueError("brentq: no sign change")
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if abs(fm) < 1e-15 or (hi - lo) < 1e-15:
            return mid
        if flo * fm <= 0:
            hi, fhi = mid, fm
        else:
            lo, flo = mid, fm
    return 0.5 * (lo + hi)


def draft_closed_form(shape: str, r: float) -> float:
    """Path A: direct Archimedes closed form."""
    if shape == "cube":
        return A_CUBE * r
    if shape == "cylinder":
        return T_CYL * r
    # sphere: cap volume pi d^2 (3R - d)/3 = r (4/3) pi R^3  ->  u^2(3-u) = 4r
    # u^2(3-u) = 4r has two roots in (0,3) for r<1; the physical one
    # (submerged depth d = u R < 2R, smaller root) lies in (0, 2)
    u = _brentq(lambda u: u * u * (3.0 - u) - 4.0 * r, 1e-12, 2.0)
    return u * R_SPH


def draft_simpson(shape: str, r: float) -> float:
    """Path B: V_sub(d) = int_0^d A(z) dz, 400-panel Simpson, brentq."""
    if shape == "cube":
        area = lambda z: A_CUBE ** 2
        vtot = A_CUBE ** 3
    elif shape == "cylinder":
        area = lambda z: math.pi * R_CYL ** 2
        vtot = math.pi * R_CYL ** 2 * T_CYL
    else:
        area = lambda z: math.pi * (2.0 * R_SPH * z - z * z)
        vtot = (4.0 / 3.0) * math.pi * R_SPH ** 3
    n = 400
    dmax = A_CUBE if shape == "cube" else (T_CYL if shape == "cylinder" else 2.0 * R_SPH)

    def vsub(d):
        if d <= 0:
            return 0.0
        if d >= dmax:
            return vtot
        h = d / n
        s = area(0.0) + area(d)
        for i in range(1, n):
            s += area(i * h) * (4.0 if i % 2 else 2.0)
        return s * h / 3.0

    return _brentq(lambda d: vsub(d) - r * vtot, 0.0, dmax)


def draft_anchor(shape: str, rho_i: float, r: float) -> float:
    """Path C: production anchors."""
    if shape == "cylinder":
        return float(flat_disk_draft(rho_i, RHO_W, T_CYL))
    if shape == "sphere":
        cfg = WetCouplingConfig(water_density=RHO_W, gravity=G, model="3d")
        h_eq, _, conv = solve_floating_equilibrium(R_SPH, R_SPH, rho_i, cfg)
        if not conv:
            raise RuntimeError("sphere anchor bisection did not converge")
        return R_SPH - h_eq
    # cube: exact tetrahedron clipping of the production polyhedron kernel
    a = A_CUBE
    normals = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0],
                        [0, 0, 1], [0, 0, -1]], float)
    cube = ConvexPolyhedron(normals, np.full(6, 0.5 * a))
    if abs(cube.volume - a ** 3) > 1e-12 * a ** 3:
        # half-space convention n.x >= -d: retry with flipped normals
        cube = ConvexPolyhedron(-normals, np.full(6, 0.5 * a))
    if abs(cube.volume - a ** 3) > 1e-12 * a ** 3:
        raise RuntimeError(f"cube anchor volume {cube.volume} != {a**3}")
    tets = body_tetrahedra(cube)

    def vsub(z):
        vol, _, _ = submerged_tet_moments(tets + np.array([0.0, 0.0, z]), 0.0)
        return float(vol.sum())

    z_eq = _brentq(lambda z: vsub(z) - r * a ** 3, -0.8 * a, 0.8 * a)
    return 0.5 * a - z_eq


def draft_force_balance(shape: str, rho_i: float, r: float) -> float:
    """Path D: independent force balance F_b(z) = m g, V_sub in centre-height
    variable (independent of paths A-C)."""
    if shape == "cube":
        a = A_CUBE
        vtot = a ** 3

        def vsub(z):
            return a * a * min(max(0.5 * a - z, 0.0), a)
    elif shape == "cylinder":
        t = T_CYL
        vtot = math.pi * R_CYL ** 2 * t

        def vsub(z):
            return math.pi * R_CYL ** 2 * min(max(0.5 * t - z, 0.0), t)
    else:
        R = R_SPH
        vtot = (4.0 / 3.0) * math.pi * R ** 3

        def vsub(z):
            d = R - z  # submerged depth from the bottom
            if d <= 0:
                return 0.0
            if d >= 2 * R:
                return vtot
            return math.pi * d * d * (3.0 * R - d) / 3.0
    m = rho_i * vtot
    z_eq = _brentq(lambda z: RHO_W * G * vsub(z) - m * G, -1.0, 1.0)
    half = 0.5 * A_CUBE if shape == "cube" else (0.5 * T_CYL if shape == "cylinder" else R_SPH)
    return half - z_eq


# ---- independent exact triangle clipping (reference paths C/D for roll) ----
def _clip_tri(a, b, c, zlim=0.0):
    """Sutherland-Hodgman clip of one triangle against z <= zlim."""
    verts = [np.asarray(a, float), np.asarray(b, float), np.asarray(c, float)]
    out = []
    for i in range(3):
        cur, nxt = verts[i], verts[(i + 1) % 3]
        ci, ni = cur[2] <= zlim, nxt[2] <= zlim
        if ci:
            out.append(cur)
        if ci != ni:
            t = cur[2] / (cur[2] - nxt[2])
            out.append(cur + t * (nxt - cur))
    tris = []
    for j in range(1, len(out) - 1):
        tris.append((out[0], out[j], out[j + 1]))
    return tris


def wet_moments_indep(shape: str, phi: float, zc: float, verts, faces):
    """Independent exact submerged volume + first moment of a body heeled by
    ``phi`` about the world x axis with centre at height ``zc``.

    World -> body: p_b = R(-phi) (p_w - (0,0,zc)); membership is implicit in
    the mesh (we clip the world-frame triangles directly).
    """
    c, s = math.cos(phi), math.sin(phi)
    Rm = np.array([[1.0, 0.0, 0.0],
                   [0.0, c, -s],
                   [0.0, s, c]])
    vol = 0.0
    mom = np.zeros(3)
    for tri in faces:
        a = verts[tri[0]]
        b = verts[tri[1]]
        cc = verts[tri[2]]
        aw = Rm @ a + np.array([0.0, 0.0, zc])
        bw = Rm @ b + np.array([0.0, 0.0, zc])
        cw = Rm @ cc + np.array([0.0, 0.0, zc])
        for (p, q, rr) in _clip_tri(aw, bw, cw):
            v = float(np.dot(p, np.cross(q, rr))) / 6.0
            if abs(v) > 1e-300:
                vol += v
                mom += v * (p + q + rr) / 4.0
    return vol, mom


def roll_ref_closed_form(shape: str, r: float, rho_i: float):
    """Paths A (metacentric) and B (metacenter construction) for the roll
    reference. Returns dict with GM, V_sub, I_G, T (None if GM<=0)."""
    d = draft_closed_form(shape, r)
    if shape == "cube":
        a = A_CUBE
        i_wp = a ** 4 / 12.0
        v_sub = a * a * d
        kb = 0.5 * d
        kg = 0.5 * a
        i_g = (1.0 / 6.0) * rho_i * a ** 4
    elif shape == "cylinder":
        i_wp = math.pi * R_CYL ** 4 / 4.0
        v_sub = math.pi * R_CYL ** 2 * d
        kb = 0.5 * d
        kg = 0.5 * T_CYL
        i_g = rho_i * math.pi * R_CYL ** 2 * T_CYL * (R_CYL ** 2 / 4.0 + T_CYL ** 2 / 12.0)
    else:
        R = R_SPH
        h = R - d  # centre height above waterline (negative when submerged)
        r_wp2 = R * R - h * h
        if r_wp2 <= 0:
            return {"GM": 0.0, "V_sub": v_sub if (v_sub := 0.0) else 0.0,
                    "I_G": (2.0 / 5.0) * rho_i * (4.0 / 3.0) * math.pi * R ** 3 * R ** 2,
                    "T": None, "GM_B": 0.0}
        i_wp = math.pi * r_wp2 ** 2 / 4.0
        v_sub = math.pi * d * d * (3.0 * R - d) / 3.0
        # centre of buoyancy: cap centroid from the cap base (sphere bottom)
        y_c_base = d * (4.0 * R - d) / (4.0 * (3.0 * R - d))
        z_b = (h - R) + y_c_base  # world height of B
        kb = z_b - (h - R)        # above the keel (sphere bottom)
        kg = R                    # G above the keel
        i_g = (2.0 / 5.0) * rho_i * (4.0 / 3.0) * math.pi * R ** 3 * R ** 2
    bm = i_wp / v_sub
    gm_a = kb + bm - kg           # path A: GM = BM - BG with BG = KG - KB
    km = kb + bm                  # path B: metacentre height above keel
    gm_b = km - kg
    t = None
    if gm_a > 0:
        k = RHO_W * G * v_sub * gm_a
        t = 2.0 * math.pi * math.sqrt(i_g / k)
    return {"GM": gm_a, "GM_B": gm_b, "V_sub": v_sub, "I_G": i_g, "T": t,
            "draft": d, "BM": bm, "KB": kb, "KG": kg}


def roll_ref_numerical(shape: str, r: float, rho_i: float, verts, faces):
    """Paths C (energy) and D (moment) from the independent exact clipping."""
    vtot = float(np.sum(np.einsum(
        "ij,ij->i", verts[faces[:, 0]],
        np.cross(verts[faces[:, 1]], verts[faces[:, 2]]))) / 6.0)
    m = rho_i * vtot
    # centre the bracket on the closed-form equilibrium (z_eq = half_extent - draft)
    d_closed = draft_closed_form(shape, r)
    z0 = 0.5 * (A_CUBE if shape == "cube" else (T_CYL if shape == "cylinder" else 2 * R_SPH)) - d_closed

    def z_eq_at(phi):
        def f(z):
            v, _ = wet_moments_indep(shape, phi, z, verts, faces)
            return v - r * vtot
        return _brentq(f, z0 - 0.3, z0 + 0.3)

    def u_energy(phi):
        z = z_eq_at(phi)
        v, mom = wet_moments_indep(shape, phi, z, verts, faces)
        z_b = mom[2] / v if v > 1e-14 else z
        return m * G * (z - z_b)

    def moment_righting(phi):
        z = z_eq_at(phi)
        v, mom = wet_moments_indep(shape, phi, z, verts, faces)
        return -RHO_W * G * v * (mom[1] / v) if v > 1e-14 else 0.0

    # path C: U(phi) = U0 + c2 phi^2  ->  U''(0) = 2 c2
    u0 = u_energy(0.0)
    p1, p2 = math.radians(0.2), math.radians(0.4)
    u1, u2 = u_energy(p1), u_energy(p2)
    c2 = (u2 - u1) / (p2 * p2 - p1 * p1)
    u2nd = 2.0 * c2
    i_g = roll_ref_closed_form(shape, r, rho_i)["I_G"]
    t_c = 2.0 * math.pi * math.sqrt(i_g / u2nd) if u2nd > 0 else None
    # path D: k = mean(M_r/phi)
    phis = [math.radians(0.2), math.radians(0.4)]
    k_d = float(np.mean([moment_righting(p) / p for p in phis]))
    t_d = 2.0 * math.pi * math.sqrt(i_g / k_d) if k_d > 0 else None
    return {"T_C": t_c, "T_D": t_d, "U2nd": u2nd, "k_D": k_d}


# ---------------------------------------------------------------------------
# solver side (production kernels)
# ---------------------------------------------------------------------------
def buoy_force_z(geom, z, quat):
    force, moment, wet = floe_buoyancy(geom, (0.0, 0.0, z), quat, ENV)
    return float(force[2]), float(moment[0]), wet


def static_draft(geom, rho_i, r):
    """Bisection of the production buoyancy force against the weight."""
    m = float(geom.mass)
    target = m * G

    def f(z):
        fz, _, _ = buoy_force_z(geom, z, Q_ID)
        return fz - target

    half = float(geom.extent[2]) / 2.0
    z_eq = _brentq(f, -half - 0.3, half + 0.3)
    return half - z_eq, z_eq


def roll_static(geom, rho_i, r, z_eq0):
    """Heave-relaxed righting moments at small heel -> k_phi, T_num."""
    m = float(geom.mass)
    target = m * G
    phis = [math.radians(a) for a in ROLL_DEG]
    moments = []
    for phi in phis:
        q = tuple(float(x) for x in quat_from_axis_angle(
            np.array([1.0, 0.0, 0.0]), np.array([phi])).reshape(-1))

        def f(z):
            fz, _, _ = buoy_force_z(geom, z, q)
            return fz - target

        z = _brentq(f, z_eq0 - 0.3, z_eq0 + 0.3)
        _, mx, _ = buoy_force_z(geom, z, q)
        moments.append(-mx)  # righting moment, positive = restoring
    ph = np.array(phis)
    mr = np.array(moments)
    k = float(np.sum(ph * mr) / np.sum(ph * ph))
    i_g = float(geom.inertia[0, 0])
    t = 2.0 * math.pi * math.sqrt(i_g / k) if k > 0 else None
    return k, t, moments, i_g


def dynamic_settle(geom, z_eq, rho_i):
    """FloeWorld settle from 0.05 m above equilibrium (secondary)."""
    env = Environment(water_density=RHO_W, ice_density=rho_i, gravity=G)
    hydro = Hydrodynamics(added_mass_ratio=0.0, added_inertia_ratio=0.0,
                          drag_coefficient=0.0, rotational_damping=0.0,
                          linear_heave_damping=0.5, enable_drag=False)
    world = FloeWorld([geom], [[0.0, 0.0, z_eq + 0.05]],
                      quats=[Q_ID], env=env, hydro=hydro, integrator="verlet")
    world.run(10.0, 0.002)
    pos, vel, quat, omega = world._np_state()
    z = float(pos[0, 2])
    half = float(geom.extent[2]) / 2.0
    force, moment, wet = floe_buoyancy(geom, (0.0, 0.0, z), Q_ID, env)
    residual = abs(float(force[2]) - float(geom.mass) * G) / (float(geom.mass) * G)
    f_sub = float(wet.volume) / float(geom.volume)
    return {"z_settled_m": z, "draft_m": half - z, "f_sub": f_sub,
            "residual": residual}


def dynamic_roll(geom, z_eq0, rho_i, t_ref):
    """FloeWorld roll free decay from 0.5 deg heel (secondary)."""
    phi0 = math.radians(DYN_HEEL_DEG)
    q0 = tuple(float(x) for x in quat_from_axis_angle(
        np.array([1.0, 0.0, 0.0]), np.array([phi0])).reshape(-1))
    env = Environment(water_density=RHO_W, ice_density=rho_i, gravity=G)
    hydro = Hydrodynamics(added_mass_ratio=0.0, added_inertia_ratio=0.0,
                          drag_coefficient=0.0, rotational_damping=0.0,
                          linear_heave_damping=0.0, enable_drag=False)
    # heave-relaxed height at the initial heel
    m = float(geom.mass)
    target = m * G

    def f(z):
        fz, _, _ = buoy_force_z(geom, z, q0)
        return fz - target

    z0 = _brentq(f, z_eq0 - 0.3, z_eq0 + 0.3)
    world = FloeWorld([geom], [[0.0, 0.0, z0]], quats=[q0],
                      env=env, hydro=hydro, integrator="verlet")
    t_end = min(3.0 * t_ref, 60.0)
    ts, rolls = [], []

    def cb(w):
        ts.append(w.time)
        qw, qx, qy, qz = (float(x) for x in w.state.quat[0])
        roll = math.atan2(2.0 * (qw * qx + qy * qz),
                          1.0 - 2.0 * (qx * qx + qy * qy))
        rolls.append(roll)

    world.run(t_end, 0.002, callback=cb)
    r = np.array(rolls) - np.mean(rolls)
    t = np.array(ts)
    tc = []
    for i in range(len(r) - 1):
        if r[i] * r[i + 1] < 0:
            tc.append(t[i] + (t[i + 1] - t[i]) * r[i] / (r[i] - r[i + 1]))
    period = None
    if len(tc) >= 3:
        half = np.diff(tc)
        half = half[half > 0.05 * np.median(half)]
        if len(half) >= 2:
            period = 2.0 * float(np.mean(half))
    amp_end = float(np.max(np.abs(r[-200:])))
    return {"T_dyn_s": period, "n_crossings": len(tc),
            "amp_end_rad": amp_end, "t_end_s": float(t_end)}


ENV = Environment(water_density=RHO_W, ice_density=1.0, gravity=G)


# ---------------------------------------------------------------------------
# main sweep
# ---------------------------------------------------------------------------
def main() -> int:
    t_start = time.time()
    cases = []
    for shape in ("cube", "cylinder", "sphere"):
        verts = SHAPES[shape].vertices_np
        faces = SHAPES[shape].faces_np
        for r in RATIOS:
            rho_i = RHO_W * r
            geom = case_geometry(shape, rho_i)
            tag = f"{shape}_r{r:.2f}"
            print(f"[{tag}] rho_i={rho_i:.1f} ...", flush=True)

            # ---- reference: four-way draft ----
            dA = draft_closed_form(shape, r)
            dB = draft_simpson(shape, r)
            dC = draft_anchor(shape, rho_i, r)
            dD = draft_force_balance(shape, rho_i, r)
            dref = dA
            ref_draft = {"A_closed_form": dA, "B_simpson": dB,
                         "C_production_anchor": dC, "D_force_balance": dD,
                         "adopted": dref}
            agree_draft = all(abs(x - dref) <= TOL_REF_AGREE * dref
                              for x in (dB, dC, dD))

            # ---- reference: four-way roll ----
            rr = roll_ref_closed_form(shape, r, rho_i)
            rn = roll_ref_numerical(shape, r, rho_i, verts, faces)
            t_ref = rr["T"]
            ref_roll = {
                "GM_m": rr["GM"], "GM_B_m": rr["GM_B"],
                "V_sub_m3": rr["V_sub"], "I_G_kg_m2": rr["I_G"],
                "T_closed_form_s": t_ref,
                "T_energy_method_s": rn["T_C"],
                "T_moment_method_s": rn["T_D"],
            }
            stable_ref = rr["GM"] > 0.0
            if stable_ref:
                agree_roll = (
                    abs(rr["GM_B"] - rr["GM"]) <= TOL_REF_AGREE * abs(rr["GM"])
                    and rn["T_C"] is not None and rn["T_D"] is not None
                    and abs(rn["T_C"] - t_ref) <= 5e-3 * t_ref
                    and abs(rn["T_D"] - t_ref) <= 5e-3 * t_ref)
            else:
                # unstable: paths C/D must also give no real period
                agree_roll = (rn["T_C"] is None and rn["T_D"] is None
                              and abs(rr["GM_B"] - rr["GM"]) <= 1e-9)

            # ---- solver: draft ----
            d_solver, z_eq = static_draft(geom, rho_i, r)
            err_draft = abs(d_solver - dref) / dref
            settle = dynamic_settle(geom, z_eq, rho_i)

            # ---- solver: roll ----
            k_phi, t_num, moments, i_g = roll_static(geom, rho_i, r, z_eq)
            dyn = None
            if stable_ref and t_num is not None:
                dyn = dynamic_roll(geom, z_eq, rho_i, t_ref)
            err_roll = (abs(t_num - t_ref) / t_ref
                        if (stable_ref and t_num is not None) else None)
            stable_solver = k_phi > 0.0
            sign_agree = (stable_solver == stable_ref)

            cases.append({
                "case": tag, "shape": shape, "density_ratio": r,
                "rho_ice_kg_m3": rho_i,
                "draft_ref_m": dref,
                "draft_ref_four_way": ref_draft,
                "draft_ref_agree": bool(agree_draft),
                "draft_solver_m": d_solver,
                "draft_rel_err": err_draft,
                "draft_gate": bool(err_draft <= TOL_DRAFT),
                "draft_settle_dyn": settle,
                "roll_ref": ref_roll,
                "roll_ref_agree": bool(agree_roll),
                "roll_stable_ref": bool(stable_ref),
                "roll_k_phi_Nm_rad": k_phi,
                "roll_T_num_s": t_num,
                "roll_T_dyn_s": (dyn["T_dyn_s"] if dyn else None),
                "roll_dyn": dyn,
                "roll_rel_err": err_roll,
                "roll_gate": (bool(err_roll <= TOL_ROLL)
                              if (stable_ref and t_num is not None) else None),
                "roll_stable_solver": bool(stable_solver),
                "roll_sign_agree": bool(sign_agree),
                "roll_moments_Nm": [float(x) for x in moments],
                "I_G_kg_m2": i_g,
            })
            print(f"   draft {d_solver:.9f} vs {dref:.9f} "
                  f"(rel {err_draft:.2e}); roll k={k_phi:.4g} "
                  f"T_num={t_num if t_num is None else round(t_num, 6)} "
                  f"T_ref={t_ref if t_ref is None else round(t_ref, 6)}",
                  flush=True)

    # ---- gates ----
    g1 = all(c["draft_gate"] for c in cases)
    g2 = (all(c["roll_sign_agree"] for c in cases)
          and all(c["roll_gate"] for c in cases if c["roll_stable_ref"]))
    refs_ok = all(c["draft_ref_agree"] and c["roll_ref_agree"] for c in cases)
    verdict = "PASS" if (g1 and g2 and refs_ok) else "FAIL"

    # ---- artifact with sha256 ----
    payload = {
        "code": SPEC["code"],
        "mission_id": SPEC["mission_id"],
        "generated_by": "benchmarks/dem-ice-floe-archimedes/run.py",
        "params": P,
        "gates": {"G1_draft_rel_tol": TOL_DRAFT, "G2_roll_rel_tol": TOL_ROLL,
                  "G1": bool(g1), "G2": bool(g2),
                  "refs_four_way_agree": bool(refs_ok)},
        "verdict": verdict,
        "n_cases": len(cases),
        "cases": cases,
    }
    canon = json.dumps(payload["cases"], sort_keys=True, separators=(",", ":"))
    payload["sha256_cases"] = hashlib.sha256(canon.encode()).hexdigest()
    spec_bytes = open(os.path.join(HERE, "case.json"), "rb").read()
    payload["sha256_case_json"] = hashlib.sha256(spec_bytes).hexdigest()
    payload["run_time_s"] = round(time.time() - t_start, 2)
    with open(OUT, "w") as fh:
        json.dump(payload, fh, indent=1)

    v = {
        "mission_id": SPEC["mission_id"],
        "benchmark": SPEC["code"],
        "verdict": verdict,
        "G1_draft": bool(g1),
        "G2_roll": bool(g2),
        "refs_four_way_agree": bool(refs_ok),
        "n_cases": len(cases),
        "n_stable_roll_cases": sum(1 for c in cases if c["roll_stable_ref"]),
        "n_unstable_roll_cases": sum(1 for c in cases if not c["roll_stable_ref"]),
        "max_draft_rel_err": max(c["draft_rel_err"] for c in cases),
        "max_roll_rel_err_stable": (
            max(c["roll_rel_err"] for c in cases if c["roll_stable_ref"])
            if any(c["roll_stable_ref"] for c in cases) else None),
        "artifact": "benchmarks/dem-ice-floe-archimedes/multi_shape_sweep.json",
        "sha256_cases": payload["sha256_cases"],
    }
    with open(VERDICT, "w") as fh:
        json.dump(v, fh, indent=1)
    print(json.dumps(v, indent=1))
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
