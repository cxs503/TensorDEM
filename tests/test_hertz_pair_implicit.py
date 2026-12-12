import pytest
import torch

from tensordem.hertz_pair_implicit import hertz_midpoint_step, hertz_pair_response

D = torch.float64
PARAM = (.1, 1e6, .025)


@pytest.mark.parametrize('r', [.099, .1, .101])
def test_contact_branches(r):
    q = torch.tensor([r, 0., 0.], dtype=D)
    a = hertz_pair_response(q, *PARAM)
    b = hertz_pair_response(q, *PARAM, backend='ad')
    for x, y in zip(a, b):
        torch.testing.assert_close(x, y, atol=1e-10, rtol=1e-12)
    if r >= .1:
        assert all(torch.count_nonzero(x) == 0 for x in b)
    else:
        assert a[1][0] > 0 and a[2][0, 0] < 0 and a[2][1, 1] > 0


def test_rotated_and_directional_fd():
    g = torch.Generator().manual_seed(42)
    n = torch.randn(32, 3, generator=g, dtype=D)
    n = n / torch.linalg.vector_norm(n, dim=1, keepdim=True)
    q = n * torch.linspace(.097, .103, 32, dtype=D)[:, None]
    a = hertz_pair_response(q, *PARAM)
    b = hertz_pair_response(q, *PARAM, backend='ad')
    torch.testing.assert_close(a[2], b[2], atol=1e-9, rtol=1e-12)
    v = torch.randn(q.shape, generator=g, dtype=D)
    h = 1e-8
    fd = (hertz_pair_response(q+h*v, *PARAM)[1]-hertz_pair_response(q-h*v, *PARAM)[1])/(2*h)
    torch.testing.assert_close((b[2]@v[..., None]).squeeze(-1), fd, atol=1e-5, rtol=1e-6)
    torch.testing.assert_close(b[2], b[2].transpose(-1, -2))
    opposite = hertz_pair_response(-q, *PARAM, backend='ad')
    torch.testing.assert_close(b[1], -opposite[1])


@pytest.mark.parametrize('backend', ['analytic', 'ad'])
def test_midpoint_free_flight_and_contact(backend):
    q = torch.tensor([.102, 0., 0.], dtype=D)
    v = torch.tensor([-.5, 0., 0.], dtype=D)
    x = hertz_midpoint_step(q, v, 1e-4, .05, *PARAM, backend=backend)
    torch.testing.assert_close(x.separation, q+1e-4*v)
    torch.testing.assert_close(x.velocity, v)
    q = torch.tensor([.1, 0., 0.], dtype=D)
    x = hertz_midpoint_step(q, v, 1e-4, .05, *PARAM, backend=backend)
    assert x.iterations > 0 and x.residual <= 1e-12
    assert float(x.velocity[0]) > float(v[0])


def test_no_ad_and_fail_closed(monkeypatch):
    import tensordem.hertz_pair_implicit as mod
    def forbidden(*args, **kwargs):
        raise AssertionError('AD called')
    monkeypatch.setattr(mod, 'jacrev', forbidden)
    q = torch.tensor([.1, 0., 0.], dtype=D)
    v = torch.tensor([-.5, 0., 0.], dtype=D)
    hertz_midpoint_step(q, v, 1e-4, .05, *PARAM)
    with pytest.raises(RuntimeError, match='did not converge'):
        hertz_midpoint_step(q, v, .002, .05, *PARAM, max_iterations=1, tolerance=1e-16)
    assert q[0] == .1 and v[0] == -.5
    with pytest.raises(ValueError, match='noncoincident'):
        hertz_pair_response(torch.zeros(3,dtype=D), *PARAM)


@pytest.mark.parametrize('backend', ['analytic', 'ad'])
def test_batched_oblique_pairs(backend):
    q = torch.tensor([[.099, 0., 0.], [0., .103, 0.]], dtype=D)
    v = torch.tensor([[-.2, .1, 0.], [.1, -.1, 0.]], dtype=D)
    dt = 1e-4
    out = hertz_midpoint_step(q, v, dt, .05, *PARAM, backend=backend)
    for i in range(2):
        single = hertz_midpoint_step(q[i], v[i], dt, .05, *PARAM, backend=backend)
        torch.testing.assert_close(out.separation[i], single.separation, atol=1e-12, rtol=1e-10)
        torch.testing.assert_close(out.velocity[i], single.velocity, atol=1e-8, rtol=1e-8)
    torch.testing.assert_close(torch.linalg.cross(out.separation, out.velocity),
                               torch.linalg.cross(q, v), atol=1e-10, rtol=1e-9)
