#!/usr/bin/env python3
"""Diagnose the patch-value discrepancy at r = l_design = 4.2552 m.

Three independent evaluations of the circular-patch deflection:
  A) direct 1-D Hankel quad over [0, kmax]  (my original)
  B) 1-D Hankel with s = l*tan(theta) substitution (like ref_check R3)
  C) direct 2-D quadrature over the disc  w(r)=q0*int rho d rho int dtheta G(|r-r'|)
plus the point-load Kelvin value for reference.
"""
import math
import numpy as np
from scipy.integrate import quad
from scipy.special import j0, j1, kei

E, h, nu = 9.0e9, 0.1, 0.3
rho_w, g, P = 1025.0, 9.81, 10000.0
D = E * h**3 / (12.0 * (1.0 - nu**2))
k_f = rho_w * g
l = (D / k_f) ** 0.25
l_design = (4.0 * D / k_f) ** 0.25
a = 0.05 * l
q0 = P / (math.pi * a**2)


def A_direct(r, kmax=400.0, limit=2000):
    f = lambda kk: j0(kk * r) * j1(kk * a) / (D * kk**4 + k_f)
    val, err = quad(f, 0.0, kmax, limit=limit)
    return P / (math.pi * a) * val, err


def B_tan(r):
    rho = r / l
    eps = a / l
    f = lambda th: (j1(eps * math.tan(th)) * j0(rho * math.tan(th))
                    / (1.0 + math.tan(th)**4) / math.cos(th)**2)
    val, err = quad(f, 0.0, 0.5 * math.pi - 1e-13, limit=8000,
                    epsabs=1e-15, epsrel=1e-13)
    return P / (math.pi * a * k_f * l) * val, err


def C_2d(r, n_rho=600, n_th=4000):
    rhos = np.linspace(0.0, a, n_rho)
    ths = np.linspace(0.0, 2.0 * math.pi, n_th, endpoint=False)
    RR, TT = np.meshgrid(rhos, ths, indexing="ij")
    dist = np.sqrt(r**2 + RR**2 - 2.0 * r * RR * np.cos(TT))
    G = -(l**2 / (2.0 * math.pi * D)) * kei(dist / l)
    dth = 2.0 * math.pi / n_th
    drho = a / (n_rho - 1)
    w = q0 * dth * (0.5 * np.sum(G[0] * RR[0]) + np.sum(G[1:-1] * RR[1:-1])
                    + 0.5 * np.sum(G[-1] * RR[-1])) * drho
    return float(w)


def point(r):
    return -(P * l**2 / (2.0 * math.pi * D)) * kei(r / l)


for r in (0.5 * l, l, 0.5 * l_design, l_design):
    pa, ea = A_direct(r)
    pb, eb = B_tan(r)
    pc = C_2d(r)
    pp = point(r)
    print(f"r={r:.6f}  (r/l={r/l:.4f})")
    print(f"   A direct1D = {pa:.9e}  (quad err {ea:.1e})")
    print(f"   B tan1D    = {pb:.9e}  (quad err {eb:.1e})")
    print(f"   C 2D       = {pc:.9e}")
    print(f"   point      = {pp:.9e}")
    print(f"   spread A/B/C rel = {max(pa,pb,pc)-min(pa,pb,pc):.3e} "
          f"({(max(pa,pb,pc)-min(pa,pb,pc))/pp*100:.4f} % of point)")
    print()
