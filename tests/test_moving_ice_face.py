"""Regression for moving normal and tangential faces in the ice-floe solver."""
import numpy as np
import pytest
from tensordem.floe_rigid6dof import (FloeWorld,PlaneBoundary,ContactSettings,
    Environment,Hydrodynamics,box_mesh,build_floe)


def world(integrator, moving=True, friction=0., drift=0.):
    env=Environment(enable_buoyancy=False,enable_gravity=False)
    hydro=Hydrodynamics(added_mass_ratio=0.,added_inertia_ratio=0.,enable_drag=False)
    body=build_floe(*box_mesh(1.,1.,1.),density=906.)
    plane=PlaneBoundary((1.,0.,0.),offset=0.,velocity=(float(moving),drift,0.))
    return FloeWorld([body],[[.55,0,0]],velocities=[[float(moving)-1,0,0]],
            env=env, hydro=hydro,contact=ContactSettings(friction=friction),
            planes=[plane],integrator=integrator)


@pytest.mark.parametrize("method",["verlet","rk4"])
def test_normal_approach_and_galilean_invariance(method):
    moving=world(method)
    fixed=world(method,False)
    for i in range(800):
        moving.step(.00025)
        fixed.step(.00025)
        if i==198:
            assert moving.max_penetration==0.
        if i==300:
            assert moving.state.velocity[0,0]>.01
            assert moving.input_work>0
            assert moving.external_input_power()>0 and fixed.external_input_power()==0.
    assert moving.max_penetration>0
    assert moving.state.velocity[0,0].item()==pytest.approx(2.,abs=2e-4)
    np.testing.assert_allclose((moving.state.position-fixed.state.position).numpy(),[[.2,0,0]],atol=1e-10)
    np.testing.assert_allclose((moving.state.velocity-fixed.state.velocity).numpy(),[[1,0,0]],atol=1e-10)
    assert abs(moving.input_work-2*906.)<.5
    assert abs(moving.energy_ledger()['residual'])<.5


def test_sliding_boundary_work_not_double_counted():
    sliding=world('rk4',True,.04,.25)
    sliding.run(.12,.00025)
    assert sliding.state.velocity[0,1]>0
    assert sliding.contact_work<0
    assert abs(sliding.energy_ledger()['residual'])<.5


def test_adaptive_trial_restores_time_and_does_not_shift_wall():
    body=world("rk4")
    body.run(.045,.001)
    t=body.time
    body._adaptive_ratio(.01,1e-5)
    assert body.time==t and body.max_penetration==0
    body.run(.09,.0005,adaptive=True,dt_bounds=(1e-5,.001))
    assert body.state.velocity[0,0]>.05
