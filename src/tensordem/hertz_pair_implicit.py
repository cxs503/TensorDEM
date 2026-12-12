"""Frictionless Hertz pair force/tangent and implicit midpoint in relative coordinates.

An opt-in pair kernel; no change to DEM3D's explicit integrator. FP64 only,
matching the existing Hertz primitives. Not a multi-contact or friction model.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch.func import grad_and_value, jacrev, vmap

from .dem3d import hertz_contact_potential, hertz_normal_force


def _validate(q, radius_sum, e_star, r_eff):
    if q.ndim < 1 or q.shape[-1] != 3 or q.numel() == 0 or q.dtype != torch.float64:
        raise ValueError("nonempty FP64 separation with shape (...,3) required")
    if not all(math.isfinite(x) and x > 0 for x in (radius_sum, e_star, r_eff)):
        raise ValueError("positive finite Hertz parameters required")
    if not bool(torch.isfinite(q).all() and (torch.linalg.vector_norm(q, dim=-1) > 0).all()):
        raise ValueError("finite noncoincident particle centers required")


def hertz_pair_response(q, radius_sum, e_star, r_eff, *, backend="analytic"):
    """Return U, force on first center, and d(force)/dq; q=x_first-x_second.

    The force is -grad(U). The Jacobian includes geometric normal rotation.
    At first touch the Hertz potential is C2 and the force Jacobian is zero.
    All other particle DOFs, including tangential history, are excluded.
    """
    _validate(q, radius_sum, e_star, r_eff)
    if backend == "analytic":
        r = torch.linalg.vector_norm(q, dim=-1)
        n = q / r[..., None]
        delta = (radius_sum - r).clamp_min(0)
        u = hertz_contact_potential(delta, e_star, r_eff)
        mag = hertz_normal_force(delta, e_star, r_eff)
        k = 2 * e_star * math.sqrt(r_eff) * delta.sqrt()
        nn = n[..., :, None] * n[..., None, :]
        eye = torch.eye(3, dtype=q.dtype, device=q.device)
        j = -k[..., None, None] * nn + (mag / r)[..., None, None] * (eye - nn)
        return u, mag[..., None] * n, j
    if backend != "ad":
        raise ValueError("backend must be analytic or ad")

    def potential(x):
        return hertz_contact_potential(radius_sum - torch.linalg.vector_norm(x), e_star, r_eff)

    grad_value = grad_and_value(potential)

    def force_aux(x):
        g, u = grad_value(x)
        return -g, (u, -g)

    j, (u, f) = vmap(jacrev(force_aux, has_aux=True))(q.reshape(-1, 3))
    return u.reshape(q.shape[:-1]), f.reshape_as(q), j.reshape(*q.shape[:-1], 3, 3)


@dataclass(frozen=True)
class MidpointResult:
    separation: torch.Tensor
    velocity: torch.Tensor
    iterations: int
    residual: float


def hertz_midpoint_step(q, v, dt, reduced_mass, radius_sum, e_star, r_eff,
                        *, backend="analytic", tolerance=1e-12, max_iterations=20):
    """Implicit midpoint step of independent conservative relative pair ODEs.

    M=q''=F(q)/reduced_mass in acceleration form. Inputs are unchanged on
    failure; the returned residual is a length norm, tolerance in length units.
    Newton with backtracking fails closed. Not unconditionally stable for a
    changing/nonlinear contact network.
    """
    _validate(q, radius_sum, e_star, r_eff)
    if v.shape != q.shape or v.dtype != q.dtype or v.device != q.device or not bool(torch.isfinite(v).all()):
        raise ValueError("finite matching relative velocity required")
    if not all(math.isfinite(x) and x > 0 for x in (dt, reduced_mass, tolerance)) or max_iterations < 1:
        raise ValueError("invalid time step, mass or solver controls")
    eye = torch.eye(3, dtype=q.dtype, device=q.device)
    c = dt * dt / (2 * reduced_mass)
    x = q + dt * v

    def residual(y):
        _, f, j = hertz_pair_response((q + y) / 2, radius_sum, e_star, r_eff, backend=backend)
        return y - q - dt * v - c * f, j

    def norm(r):
        return float(torch.linalg.vector_norm(r, dim=-1).max())

    for it in range(max_iterations + 1):
        r, j = residual(x)
        rn = norm(r)
        if rn <= tolerance:
            _validate(x, radius_sum, e_star, r_eff)
            return MidpointResult(x, 2 * (x - q) / dt - v, it, rn)
        if it == max_iterations:
            break
        dx = torch.linalg.solve(eye - .5 * c * j, -r[..., None]).squeeze(-1)
        for ls in range(12):
            candidate = x + (0.5 ** ls) * dx
            if norm(residual(candidate)[0]) < rn:
                x = candidate
                break
        else:
            break
    raise RuntimeError("Hertz midpoint Newton did not converge")
