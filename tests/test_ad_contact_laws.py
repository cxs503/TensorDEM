"""Autograd of the transit contact kernels against central differences (float64).

The kernels of :mod:`tensordem.ice_transit.laws` are the layer every hull--floe
sensitivity passes through.  These tests pin, in CI:

* the gradient of the contact force and potential with respect to the hull
  geometry (bow entry angle), the floe position, radius and thickness, and the
  strength parameters -- autograd against a central finite difference below
  1e-6 (sweep over the step, :mod:`gradcheck_kit`);
* the closed-form identities ``dU/ddelta = F_n`` and ``dF_n/ddelta = k_t``;
* the traps: a fully engaged (capped) contact has exactly zero stiffness,
  floe--floe forces sum to zero with an exactly zero gradient, and a field
  without contact returns zeros that stay connected to the inputs.
"""
import math

import pytest
import torch

from gradcheck_kit import (
    autograd_of,
    central_fd,
    check_fd_floor,
    check_gradient,
    check_zero_gradient,
    format_sweep,
    rel_error,
    require_float64,
)
from tensordem.ice_transit.laws import (
    CrushingLaw,
    floe_floe_contacts,
    hull_contacts,
    polygon_distance,
)

DT = torch.float64
SIGMA_C = 1.0e6          # Pa, first-year ice
MODULUS = 5.0e9          # Pa
THICKNESS = 1.0          # m
DENSITY = 917.0
HALF_BEAM = 13.0         # m, MT Uikku equivalent
LENGTH = 105.0
SPEED = 3.0              # m/s
HULL_VELOCITY = torch.tensor([SPEED, 0.0], dtype=DT)
FRICTION = 0.1
ZETA_N = 0.2
ZETA_T = 0.2
ENTRY_ANGLE = math.radians(18.0)


def floe_mass(radius: float) -> float:
    return DENSITY * math.pi * radius**2 * THICKNESS


def bow_outline(theta: torch.Tensor, half_beam: float = HALF_BEAM,
                length: float = LENGTH) -> tuple[torch.Tensor, torch.Tensor]:
    """Wedge outline of ``ShipForm`` (counter-clockwise) for an entry angle ``theta``.

    ``theta`` is a tensor so that the gradient with respect to the hull geometry
    flows through both the vertices and the face normals derived from them.
    """
    bow = half_beam / torch.tan(theta)
    stem, stern = theta * 0.0, theta * 0.0 - length
    hb = theta * 0.0 + half_beam
    points = torch.stack((
        torch.stack((stem, stem)),
        torch.stack((stem - bow, hb)),
        torch.stack((stern, hb)),
        torch.stack((stern, -hb)),
        torch.stack((stem - bow, -hb)),
    ))
    edges = torch.roll(points, shifts=-1, dims=0) - points
    normals = torch.stack((edges[:, 1], -edges[:, 0]), dim=1)
    return points, normals / torch.linalg.vector_norm(normals, dim=1, keepdim=True)


def starboard_edge_midpoint(theta: float = ENTRY_ANGLE, half_beam: float = HALF_BEAM) -> torch.Tensor:
    """Midpoint of the starboard bow edge and its outward normal (constants)."""
    bow = half_beam / math.tan(theta)
    edge = torch.tensor([-bow, half_beam], dtype=DT)
    normal = torch.stack((edge[1], -edge[0])) / torch.linalg.vector_norm(edge)
    return 0.5 * edge, normal


def floe_on_bow(penetration: float = 0.3, radius: float = 5.0) -> torch.Tensor:
    """Centre of a floe of ``radius`` pressed ``penetration`` into the bow edge."""
    midpoint, normal = starboard_edge_midpoint()
    return midpoint + (radius - penetration) * normal


def hull_force(theta, centre, radius, thickness=None, *, sigma_c=SIGMA_C,
               modulus=MODULUS, friction=FRICTION, zeta_n=ZETA_N, zeta_t=ZETA_T,
               speed=SPEED, component=0):
    """x (``component=0``) or y component of the hull force on one floe [N]."""
    thickness = torch.tensor(THICKNESS, dtype=DT) if thickness is None else thickness
    points, normals = bow_outline(theta)
    pos = centre.reshape(1, 2)
    signed, normal = polygon_distance(pos, points, normals)
    out = hull_contacts(
        pos, torch.zeros_like(pos), torch.zeros(1, dtype=DT),
        radius.reshape(1), thickness.reshape(1), torch.tensor([floe_mass(5.0)], dtype=DT),
        CrushingLaw(sigma_c=sigma_c, modulus=modulus),
        friction, zeta_n, zeta_t, signed, normal,
        torch.stack((torch.as_tensor(speed, dtype=DT),) * 2) * torch.tensor([1.0, 0.0], dtype=DT))
    return out["force"][0, component]


def hull_potential(theta, centre, radius, thickness=None, **kwargs):
    thickness = torch.tensor(THICKNESS, dtype=DT) if thickness is None else thickness
    points, normals = bow_outline(theta)
    pos = centre.reshape(1, 2)
    signed, normal = polygon_distance(pos, points, normals)
    out = hull_contacts(
        pos, torch.zeros_like(pos), torch.zeros(1, dtype=DT),
        radius.reshape(1), thickness.reshape(1), torch.tensor([floe_mass(5.0)], dtype=DT),
        CrushingLaw(sigma_c=kwargs.get("sigma_c", SIGMA_C), modulus=kwargs.get("modulus", MODULUS)),
        FRICTION, ZETA_N, ZETA_T, signed, normal,
        HULL_VELOCITY)
    return out["potential"]


# --------------------------------------------------------------------------
# the kit itself must be able to fail
# --------------------------------------------------------------------------
def test_kit_rejects_float32_inputs():
    x = torch.ones(3, dtype=torch.float32)
    with pytest.raises(AssertionError, match="float64"):
        require_float64(x)
    with pytest.raises(AssertionError, match="float64"):
        check_gradient(lambda t: t.sum(), x)


def test_kit_rejects_an_objective_disconnected_from_its_input():
    x = torch.tensor([0.3, 5.0], dtype=DT)
    with pytest.raises(AssertionError, match="does not require grad"):
        autograd_of(lambda t: t.detach().square().sum(), x)
    leaf = torch.tensor(0.3, dtype=DT, requires_grad=True)
    with pytest.raises(AssertionError, match="does not depend"):
        autograd_of(lambda t: leaf.square().sum(), torch.tensor(0.3, dtype=DT))


def test_kit_rejects_a_vacuous_zero_gradient():
    x = torch.tensor([0.3, 5.0], dtype=DT)
    with pytest.raises(AssertionError, match="identically zero"):
        check_gradient(lambda t: 0.0 * t.sum(), x)
    assert check_zero_gradient(lambda t: (t * t).sum() * 0.0 + 1.0, x) < 1e-12


def test_kit_passes_a_curved_function_and_finds_the_rounding_floor():
    x = torch.tensor([0.3, 5.0, -1.2], dtype=DT)

    def fn(t):
        return (torch.sin(t) * t.square()).sum()

    sweep = check_gradient(fn, x, tol=1e-8)
    assert min(sweep.values()) < 1e-8, format_sweep(sweep)
    floor = check_fd_floor(fn, x)
    assert floor[1e-10] > 1e-7 and floor[1e-6] < 1e-8 and floor[1e-2] > 1e-4, format_sweep(floor)


def test_kit_relative_error_ignores_near_zero_components():
    ad = torch.tensor([1.0, 1e-14], dtype=DT)
    fd = torch.tensor([1.0 + 1e-13, 3e-9], dtype=DT)
    assert rel_error(ad, fd) < 1e-6
    assert rel_error(torch.zeros(2, dtype=DT), torch.zeros(2, dtype=DT)) == 0.0


# --------------------------------------------------------------------------
# closed-form identities of the crushing law
# --------------------------------------------------------------------------
def test_crushing_law_potential_force_and_stiffness_are_consistent():
    law = CrushingLaw(sigma_c=SIGMA_C, modulus=MODULUS)
    generator = torch.Generator().manual_seed(7)
    pen = (0.05 + 2.0 * torch.rand(64, generator=generator, dtype=DT)).requires_grad_(True)
    radius = torch.full((64,), 5.0, dtype=DT)
    thickness = torch.full((64,), THICKNESS, dtype=DT)
    potential = law.potential(pen, radius, thickness)
    (dpotential,) = torch.autograd.grad(potential.sum(), pen)
    force = law.force(pen, radius, thickness)
    assert rel_error(dpotential, force) < 1e-13
    (dforce,) = torch.autograd.grad(force.sum(), pen)
    stiffness = law.tangent_stiffness(pen, radius, thickness)
    assert rel_error(dforce, stiffness) < 1e-12

    sweeps = {
        "dU/dpen": check_gradient(lambda p: law.potential(p, radius, thickness).sum(), pen),
        "dF/dpen": check_gradient(lambda p: law.force(p, radius, thickness).sum(), pen),
    }
    assert all(min(s.values()) < 1e-6 for s in sweeps.values())
    assert all(min(s.values()) < 1e-8 for s in sweeps.values()), format_sweep(sweeps["dU/dpen"])


def test_crushing_law_is_differentiable_in_its_parameters():
    pen = torch.tensor([0.2, 0.5], dtype=DT)
    radius = torch.tensor([5.0, 3.0], dtype=DT)
    thickness = torch.tensor([1.0, 0.6], dtype=DT)

    def potential_in_strength(sigma_c, modulus):
        law = CrushingLaw(sigma_c=sigma_c, modulus=modulus)
        return law.potential(pen, radius, thickness).sum()

    sweep_sigma = check_gradient(lambda s: potential_in_strength(s, MODULUS),
                                 torch.tensor(SIGMA_C, dtype=DT), name="dU/dsigma_c")
    sweep_modulus = check_gradient(lambda m: potential_in_strength(SIGMA_C, m),
                                   torch.tensor(MODULUS, dtype=DT), name="dU/dmodulus")
    assert min(sweep_sigma.values()) < 1e-7 and min(sweep_modulus.values()) < 1e-7
    assert CrushingLaw(sigma_c=torch.tensor(1e6, dtype=DT), modulus=5e9).as_dict() == {
        "sigma_c_pa": 1e6, "modulus_pa": 5e9, "cap_diameters": 1.0}
    with pytest.raises(ValueError, match="finite positive scalar tensor"):
        CrushingLaw(sigma_c=torch.tensor([1e6, 2e6], dtype=DT), modulus=5e9)


def test_fully_engaged_contact_has_exactly_zero_stiffness():
    """Chord cap: beyond ``pen_cap`` the elastic force no longer depends on the penetration."""
    law = CrushingLaw(sigma_c=SIGMA_C, modulus=MODULUS)
    engaged = torch.tensor([3.0, 4.5], dtype=DT)     # > pen_cap = 2.6 m for R = 5 m
    assert check_zero_gradient(lambda p: law.force(p, torch.tensor(5.0, dtype=DT), torch.tensor(1.0, dtype=DT)).sum(),
                               engaged, name="dF_n/dpen at the cap") < 1e-12
    # the same through the kernel, with respect to the signed hull distance
    radius = torch.tensor(5.0, dtype=DT)
    hull_dist = (radius - engaged).requires_grad_(True)
    out = hull_contacts(
        torch.zeros(2, dtype=DT), torch.zeros(2, dtype=DT), torch.zeros(2, dtype=DT),
        radius.expand(2), torch.ones(2, dtype=DT), torch.full((2,), floe_mass(5.0), dtype=DT),
        law, FRICTION, ZETA_N, ZETA_T, hull_dist,
        torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=DT), HULL_VELOCITY)
    (grad,) = torch.autograd.grad(out["force"].sum(), hull_dist)
    assert bool(grad.abs().max() == 0.0) and bool(out["force"].abs().max() > 0)


# --------------------------------------------------------------------------
# hull contact: dJ/d(bow angle), dJ/dr, dJ/d(position, thickness, parameters)
# --------------------------------------------------------------------------
def test_hull_force_gradient_in_bow_angle():
    theta = torch.tensor(ENTRY_ANGLE, dtype=DT)
    centre, radius = floe_on_bow(), torch.tensor(5.0, dtype=DT)
    for component, label in ((0, "x"), (1, "y")):
        sweep = check_gradient(
            lambda t, c=component: hull_force(t, centre, radius, component=c),
            theta, name=f"dF_{label}/dtheta")
        assert min(sweep.values()) < 1e-9, format_sweep(sweep)


def test_hull_force_gradient_in_bow_angle_has_a_rounding_floor():
    theta = torch.tensor(ENTRY_ANGLE, dtype=DT)
    sweep = check_fd_floor(lambda t: hull_force(t, floe_on_bow(), torch.tensor(5.0, dtype=DT)), theta)
    assert min(sweep.values()) < 1e-9, format_sweep(sweep)


def test_hull_force_gradient_in_radius_position_and_thickness():
    centre = floe_on_bow()
    theta = torch.tensor(ENTRY_ANGLE, dtype=DT)
    radius = torch.tensor(5.0, dtype=DT)
    position = centre.clone()
    thickness = torch.tensor(THICKNESS, dtype=DT)
    sweeps = {
        "dF_x/dr": check_gradient(lambda r: hull_force(theta, centre, r), radius),
        "dF_x/dcentre": check_gradient(lambda c: hull_force(theta, c, radius), position),
        "dF_x/dh": check_gradient(lambda h: hull_force(theta, centre, radius, h), thickness),
        "dU/dtheta": check_gradient(lambda t: hull_potential(t, centre, radius), theta),
        "dU/dr": check_gradient(lambda r: hull_potential(theta, centre, r), radius),
        "dU/dh": check_gradient(lambda h: hull_potential(theta, centre, radius, h), thickness),
    }
    for name, sweep in sweeps.items():
        assert min(sweep.values()) < 1e-6, f"{name}: {format_sweep(sweep)}"


def test_hull_force_gradient_in_strength_and_damping_parameters():
    centre = floe_on_bow()
    theta = torch.tensor(ENTRY_ANGLE, dtype=DT)
    radius = torch.tensor(5.0, dtype=DT)
    sweeps = {
        "dF_x/dsigma_c": check_gradient(
            lambda s: hull_force(theta, centre, radius, sigma_c=s), torch.tensor(SIGMA_C, dtype=DT)),
        "dF_x/dmodulus": check_gradient(
            lambda m: hull_force(theta, centre, radius, modulus=m), torch.tensor(MODULUS, dtype=DT)),
        "dF_x/dzeta_n": check_gradient(
            lambda z: hull_force(theta, centre, radius, zeta_n=z), torch.tensor(ZETA_N, dtype=DT)),
        "dF_x/dspeed": check_gradient(
            lambda u: hull_force(theta, centre, radius, speed=u), torch.tensor(SPEED, dtype=DT)),
        "dF_y/dfriction": check_gradient(
            lambda mu: hull_force(theta, centre, radius, friction=mu, component=1),
            torch.tensor(FRICTION, dtype=DT)),
        # at 3 m/s the contact slides at the Coulomb cap, where the tangential
        # damping ratio has no influence: the gradient is exactly zero (trap 3)
    }
    for name, sweep in sweeps.items():
        assert min(sweep.values()) < 1e-6, f"{name}: {format_sweep(sweep)}"
    zeta_t = torch.tensor(ZETA_T, dtype=DT)
    assert check_zero_gradient(
        lambda z: hull_force(theta, centre, radius, zeta_t=z, component=1), zeta_t,
        name="dF_y/dzeta_t at the Coulomb cap") < 1e-12
    # slow enough to stay below the cap, the tangential dashpot carries the load
    sweep = check_gradient(
        lambda z: hull_force(theta, centre, radius, zeta_t=z, component=1, speed=0.2), zeta_t,
        name="dF_y/dzeta_t below the cap")
    assert min(sweep.values()) < 1e-6, format_sweep(sweep)


def test_hull_force_passes_torch_gradcheck():
    def objective(theta, centre, radius, thickness):
        return hull_force(theta, centre, radius, thickness)

    theta = torch.tensor(ENTRY_ANGLE, dtype=DT, requires_grad=True)
    centre = floe_on_bow().requires_grad_(True)
    radius = torch.tensor(5.0, dtype=DT, requires_grad=True)
    thickness = torch.tensor(THICKNESS, dtype=DT, requires_grad=True)
    assert torch.autograd.gradcheck(objective, (theta, centre, radius, thickness),
                                    eps=1e-6, atol=1e-6, rtol=1e-5)


def test_hull_force_gradient_sweep_table():
    """Recorded evidence: autograd against central FD for the two acceptance gradients."""
    theta = torch.tensor(ENTRY_ANGLE, dtype=DT)
    radius = torch.tensor(5.0, dtype=DT)
    centre = floe_on_bow()
    table = {
        "dF_x/dtheta [N/rad]": check_gradient(lambda t: hull_force(t, centre, radius), theta),
        "dF_x/dr [N/m]": check_gradient(lambda r: hull_force(theta, centre, r), radius),
    }
    for label, sweep in table.items():
        print(f"\n{label}: " + format_sweep(sweep))
    assert all(min(s.values()) < 1e-6 for s in table.values())


def test_hull_contact_field_with_inactive_floes():
    """Several floes, some far from the hull: the total potential and force are smooth."""
    theta = torch.tensor(ENTRY_ANGLE, dtype=DT)
    generator = torch.Generator().manual_seed(11)
    radius = 3.0 + 2.0 * torch.rand(6, generator=generator, dtype=DT)
    mid, normal = starboard_edge_midpoint()
    edge_dir = torch.tensor([normal[1], -normal[0]], dtype=DT)
    along = torch.linspace(-12.0, 12.0, 6, dtype=DT)
    # four floes pressed 0.2-0.4 m into the bow edge (below the chord cap), two far off
    offset = radius - 0.3 + 0.1 * torch.randn(6, generator=generator, dtype=DT)
    centre = mid + along[:, None] * edge_dir + offset[:, None] * normal
    centre[4:] += 40.0 * torch.tensor([1.0, 1.0], dtype=DT)
    thickness = 0.5 + 0.5 * torch.rand(6, generator=generator, dtype=DT)
    def total_force(t, c, r, h, sigma_c, zeta_n):
        points, normals = bow_outline(t)
        signed, normal = polygon_distance(c, points, normals)
        out = hull_contacts(
            c, torch.zeros_like(c), torch.zeros(6, dtype=DT), r, h,
            DENSITY * math.pi * r**2 * h, CrushingLaw(sigma_c=sigma_c, modulus=MODULUS),
            FRICTION, zeta_n, ZETA_T, signed, normal, HULL_VELOCITY)
        return out["force"][:, 0].sum()

    inputs = {"theta": theta, "centre": centre, "radius": radius, "thickness": thickness,
              "sigma_c": torch.tensor(SIGMA_C, dtype=DT), "zeta_n": torch.tensor(ZETA_N, dtype=DT)}
    assert 4 <= int((radius - polygon_distance(centre, *bow_outline(theta))[0] > 0).sum()) <= 5
    order = ("theta", "centre", "radius", "thickness", "sigma_c", "zeta_n")
    for name, value in inputs.items():
        fixed = {k: v for k, v in inputs.items() if k != name}

        def objective(v, n=name):
            return total_force(*(v if k == n else fixed[k] for k in order))

        sweep = check_gradient(objective, value, name=name)
        assert min(sweep.values()) < 1e-6, f"{name}: {format_sweep(sweep)}"


# --------------------------------------------------------------------------
# floe--floe contact
# --------------------------------------------------------------------------
def two_floes(penetration=0.3, radius=5.0):
    radius_t = torch.tensor([radius, radius], dtype=DT)
    pos = torch.zeros(2, 2, dtype=DT)
    pos[1, 0] = 2 * radius - penetration
    vel = torch.zeros(2, 2, dtype=DT)
    vel[0, 0] = 1.0                    # floe 0 approaches ...
    vel[0, 1] = 2.0                    # ... and slides along floe 1
    thickness = torch.tensor([1.0, 0.8], dtype=DT)
    mass = DENSITY * math.pi * radius_t**2 * thickness
    return radius_t, pos, vel, thickness, mass


def floe_floe_outputs(pos, vel, radius, thickness, mass, *, sigma_c=SIGMA_C, modulus=MODULUS,
                      friction=FRICTION, zeta_n=ZETA_N, zeta_t=ZETA_T):
    return floe_floe_contacts(
        pos, vel, torch.zeros(2, dtype=DT), radius, thickness, mass,
        CrushingLaw(sigma_c=sigma_c, modulus=modulus), friction, zeta_n, zeta_t)


def test_floe_floe_potential_gradient_in_geometry():
    radius, pos, vel, thickness, mass = two_floes()
    sweeps = {
        "dU/dpos": check_gradient(lambda p: floe_floe_outputs(p, vel, radius, thickness, mass)["potential"], pos),
        "dU/dr": check_gradient(lambda r: floe_floe_outputs(pos, vel, r, thickness, mass)["potential"], radius),
        "dU/dh": check_gradient(lambda h: floe_floe_outputs(pos, vel, radius, h, mass)["potential"], thickness),
    }
    for name, sweep in sweeps.items():
        assert min(sweep.values()) < 1e-6, f"{name}: {format_sweep(sweep)}"


def test_floe_floe_force_gradient_in_velocity_and_contact_parameters():
    radius, pos, vel, thickness, mass = two_floes()

    def force(component):
        return lambda *args, **kwargs: floe_floe_outputs(*args, **kwargs)["force"][0, component]

    force_x, force_y = force(0), force(1)
    sweeps = {
        "dF_x/dvel": check_gradient(lambda v: force_x(pos, v, radius, thickness, mass), vel),
        "dF_y/dvel": check_gradient(lambda v: force_y(pos, v, radius, thickness, mass), vel),
        "dF_x/dsigma_c": check_gradient(lambda s: force_x(pos, vel, radius, thickness, mass, sigma_c=s),
                                        torch.tensor(SIGMA_C, dtype=DT)),
        "dF_x/dmodulus": check_gradient(lambda m: force_x(pos, vel, radius, thickness, mass, modulus=m),
                                        torch.tensor(MODULUS, dtype=DT)),
        "dF_x/dzeta_n": check_gradient(lambda z: force_x(pos, vel, radius, thickness, mass, zeta_n=z),
                                       torch.tensor(ZETA_N, dtype=DT)),
        "dF_y/dfriction": check_gradient(lambda mu: force_y(pos, vel, radius, thickness, mass, friction=mu),
                                         torch.tensor(FRICTION, dtype=DT)),
    }
    for name, sweep in sweeps.items():
        assert min(sweep.values()) < 1e-6, f"{name}: {format_sweep(sweep)}"
    # the normal force does not see the friction coefficient, and at the Coulomb
    # cap the tangential dashpot is not consulted: both gradients are exactly zero
    friction = torch.tensor(FRICTION, dtype=DT)
    assert check_zero_gradient(lambda mu: force_x(pos, vel, radius, thickness, mass, friction=mu), friction,
                               name="dF_x/dfriction") < 1e-12
    assert check_zero_gradient(lambda z: force_y(pos, vel, radius, thickness, mass, zeta_t=z),
                               torch.tensor(ZETA_T, dtype=DT), name="dF_y/dzeta_t at the cap") < 1e-12


def test_floe_floe_potential_does_not_depend_on_velocity():
    radius, pos, vel, thickness, mass = two_floes()
    out = floe_floe_outputs(pos, vel.clone().requires_grad_(True), radius, thickness, mass)
    assert bool(out["potential"] > 0) and not out["potential"].requires_grad
    assert out["force"].requires_grad           # the dashpots do see the velocity


def test_floe_floe_forces_sum_to_zero_with_zero_gradient():
    radius, pos, vel, thickness, mass = two_floes(penetration=0.5)
    generator = torch.Generator().manual_seed(3)
    pos = pos + 0.05 * torch.randn(2, 2, generator=generator, dtype=DT)
    pos = (pos + torch.tensor([3.0, -2.0], dtype=DT)).requires_grad_(True)
    out = floe_floe_outputs(pos, vel, radius, thickness, mass)
    scale = float(out["force"].abs().max())
    net = out["force"].sum(dim=0)
    assert float(net.abs().max()) <= 1e-13 * scale        # action minus reaction, to rounding
    weights = torch.tensor([0.7, -1.3], dtype=DT)
    (grad,) = torch.autograd.grad((net * weights).sum(), pos)
    assert bool(grad.abs().max() == 0.0)                  # the gradient is zero exactly
    fd = central_fd(lambda p: (floe_floe_outputs(p, vel, radius, thickness, mass)["force"].sum(dim=0) * weights).sum(),
                    pos.detach(), 1e-6)
    # the difference of a conserved quantity is rounding noise: about 1e-10 of a pair force
    assert float(fd.abs().max()) <= 1e-6 * scale


# --------------------------------------------------------------------------
# fields without contact stay connected to their inputs
# --------------------------------------------------------------------------
@pytest.mark.parametrize("count", [1, 2])
def test_field_without_contact_returns_connected_zeros(count):
    radius = torch.full((count,), 5.0, dtype=DT)
    pos = (torch.arange(count, dtype=DT)[:, None] * torch.tensor([30.0, 0.0], dtype=DT)).requires_grad_(True)
    vel = torch.zeros(count, 2, dtype=DT, requires_grad=True)
    thickness = torch.ones(count, dtype=DT)
    mass = DENSITY * math.pi * radius**2 * thickness
    out = floe_floe_contacts(pos, vel, torch.zeros(count, dtype=DT), radius, thickness, mass,
                             CrushingLaw(sigma_c=SIGMA_C, modulus=MODULUS), FRICTION, ZETA_N, ZETA_T)
    assert out["count"] == 0
    for key in ("force", "torque", "potential", "p_normal_damp", "p_tangential"):
        assert out[key].requires_grad and out[key].grad_fn is not None, key
    (grad,) = torch.autograd.grad(out["potential"] + out["p_tangential"] + out["torque"].sum(), pos)
    (grad_vel,) = torch.autograd.grad(out["force"].sum() + out["p_normal_damp"], vel)
    assert bool(grad.abs().max() == 0.0) and bool(grad_vel.abs().max() == 0.0)

    far = (pos.detach() + torch.tensor([500.0, 500.0], dtype=DT)).requires_grad_(True)
    points, normals = bow_outline(torch.tensor(ENTRY_ANGLE, dtype=DT))
    signed, normal = polygon_distance(far, points, normals)
    hull = hull_contacts(far, torch.zeros_like(far), torch.zeros(count, dtype=DT), radius, thickness,
                         mass, CrushingLaw(sigma_c=SIGMA_C, modulus=MODULUS), FRICTION, ZETA_N, ZETA_T,
                         signed, normal, HULL_VELOCITY)
    assert not bool(hull["active"].any()) and hull["force"].requires_grad
    (grad_hull,) = torch.autograd.grad(hull["force"].sum() + hull["potential"], far)
    assert bool(grad_hull.abs().max() == 0.0)


# --------------------------------------------------------------------------
# contact moments: the torque is the moment of the contact force about the
# floe centre.  It is carried entirely by the tangential (friction) branch --
# the normal force is applied along the line through the centre, so its
# moment vanishes by construction -- and must be differentiable in the same
# geometry (bow angle, floe radius) as the force itself.
# --------------------------------------------------------------------------
def hull_torque(theta, centre, radius, thickness=None, *, sigma_c=SIGMA_C,
                modulus=MODULUS, friction=FRICTION, zeta_n=ZETA_N, zeta_t=ZETA_T,
                speed=SPEED):
    """z-component of the hull-contact moment on one floe [N m]."""
    thickness = torch.tensor(THICKNESS, dtype=DT) if thickness is None else thickness
    points, normals = bow_outline(theta)
    pos = centre.reshape(1, 2)
    signed, normal = polygon_distance(pos, points, normals)
    out = hull_contacts(
        pos, torch.zeros_like(pos), torch.zeros(1, dtype=DT),
        radius.reshape(1), thickness.reshape(1), torch.tensor([floe_mass(5.0)], dtype=DT),
        CrushingLaw(sigma_c=sigma_c, modulus=modulus),
        friction, zeta_n, zeta_t, signed, normal,
        torch.stack((torch.as_tensor(speed, dtype=DT),) * 2) * torch.tensor([1.0, 0.0], dtype=DT))
    return out["torque"][0]


def floe_floe_torque(pos, vel, radius, thickness, mass, *, sigma_c=SIGMA_C,
                     modulus=MODULUS, friction=FRICTION, zeta_n=ZETA_N, zeta_t=ZETA_T):
    """z-component of the floe-floe contact moment on floe 0 [N m]."""
    return floe_floe_contacts(
        pos, vel, torch.zeros(2, dtype=DT), radius, thickness, mass,
        CrushingLaw(sigma_c=sigma_c, modulus=modulus), friction, zeta_n, zeta_t)["torque"][0]


def test_hull_torque_gradient_in_bow_angle_and_radius():
    """The contact moment is differentiable in the hull geometry and the floe size."""
    theta = torch.tensor(ENTRY_ANGLE, dtype=DT)
    centre, radius = floe_on_bow(), torch.tensor(5.0, dtype=DT)
    sweeps = {
        "dT/dtheta [N m/rad]": check_gradient(lambda t: hull_torque(t, centre, radius), theta),
        "dT/dr [N m/m]": check_gradient(lambda r: hull_torque(theta, centre, r), radius),
        "dT/dh [N m/m]": check_gradient(lambda h: hull_torque(theta, centre, radius, h),
                                        torch.tensor(THICKNESS, dtype=DT)),
    }
    for label, sweep in sweeps.items():
        print(f"\n{label}: " + format_sweep(sweep))
    assert all(min(s.values()) < 1e-6 for s in sweeps.values())


def test_hull_torque_passes_torch_gradcheck():
    def objective(theta, centre, radius, thickness):
        return hull_torque(theta, centre, radius, thickness)

    theta = torch.tensor(ENTRY_ANGLE, dtype=DT, requires_grad=True)
    centre = floe_on_bow().requires_grad_(True)
    radius = torch.tensor(5.0, dtype=DT, requires_grad=True)
    thickness = torch.tensor(THICKNESS, dtype=DT, requires_grad=True)
    assert torch.autograd.gradcheck(objective, (theta, centre, radius, thickness),
                                    eps=1e-6, atol=1e-6, rtol=1e-5)


def test_floe_floe_torque_gradient_in_geometry():
    radius, pos, vel, thickness, mass = two_floes()
    sweeps = {
        "dT/dpos": check_gradient(lambda p: floe_floe_torque(p, vel, radius, thickness, mass), pos),
        "dT/dr": check_gradient(lambda r: floe_floe_torque(pos, vel, r, thickness, mass), radius),
        "dT/dh": check_gradient(lambda h: floe_floe_torque(pos, vel, radius, h, mass), thickness),
    }
    for name, sweep in sweeps.items():
        assert min(sweep.values()) < 1e-6, f"{name}: {format_sweep(sweep)}"


def test_torque_is_carried_by_the_tangential_branch_only():
    """The normal force is applied along the line through the floe centre, so its
    moment about the centre is zero by construction; the whole torque is the
    moment of the tangential (friction) force.  This pins the sign convention
    of the moment against the closed-form ``T = -arm * f_t``."""
    theta = torch.tensor(ENTRY_ANGLE, dtype=DT)
    centre, radius = floe_on_bow(), torch.tensor(5.0, dtype=DT)
    points, normals = bow_outline(theta)
    pos = centre.reshape(1, 2)
    signed, normal = polygon_distance(pos, points, normals)
    law = CrushingLaw(sigma_c=SIGMA_C, modulus=MODULUS)
    out = hull_contacts(
        pos, torch.zeros_like(pos), torch.zeros(1, dtype=DT),
        radius.reshape(1), torch.tensor([THICKNESS], dtype=DT),
        torch.tensor([floe_mass(5.0)], dtype=DT), law, FRICTION, ZETA_N, ZETA_T,
        signed, normal, HULL_VELOCITY)
    pen = out["pen"]
    arm = -(radius - 0.5 * pen)
    tangent = torch.stack((-normal[:, 1], normal[:, 0]), dim=1)
    # the normal branch of the force has zero moment: normal x (normal * f_n) = 0
    f_n = (out["force"] * normal).sum(dim=1)
    normal_force = normal * f_n[:, None]
    normal_moment = arm * (normal[:, 0] * normal_force[:, 1]
                           - normal[:, 1] * normal_force[:, 0])
    assert bool(normal_moment.abs().max() < 1e-9 * out["torque"].abs().max())
    # the whole torque equals the moment of the tangential branch, -arm * f_t
    f_t = -(out["force"] * tangent).sum(dim=1)
    assert rel_error(out["torque"], -arm * f_t) < 1e-12
