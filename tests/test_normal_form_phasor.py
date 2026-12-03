# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #

from dataclasses import replace
from types import MappingProxyType

import numpy as np
import pytest

from madng_tpsa import Descriptor, TpsaMap, TpsaVectorField, symplectic_unit_matrix
from xtrack.normal_form import DragtFinnFactorisation
from xtrack.normal_form.phasor import (
    phasor_matrices, _phasor_maps, phasor_pair_factors,
    phasor_descriptor, real_descriptor,
    map_to_phasor, map_to_real, generator_to_phasor, generator_to_real,
    field_to_phasor, field_to_real,
)


NAMES = ('x', 'px', 'y', 'py', 'zeta', 'pzeta')
PHASOR_NAMES = ('hx_plus', 'hx_minus', 'hy_plus', 'hy_minus', 'hs_plus', 'hs_minus')


@pytest.mark.parametrize('dim,method,rank', [
    (2, None, 2), (4, None, 4), (4, '4d', 4), (5, '5d', 4),
    (6, '56d', 4), (6, None, 6), (6, '6d', 6),
])
def test_phasor_matrices_and_map_round_trip(dim, method, rank):
    names = NAMES[:4] + ('pzeta',) if dim == 5 else NAMES[:dim]
    d = Descriptor(var_names=names, order=3, param_names=('k',), param_order=2)
    z = d.vars()
    k = d.param('k')
    C, Cinv = phasor_matrices(dim, method=method)
    np.testing.assert_allclose(Cinv @ C, np.eye(dim), atol=1e-14)
    np.testing.assert_allclose(C @ Cinv, np.eye(dim), atol=1e-14)
    np.testing.assert_array_equal(C[rank:, :], np.eye(dim)[rank:, :])
    cm, cim = _phasor_maps(d, method=method)
    np.testing.assert_allclose(cm.evaluate_jacobian(), C, atol=1e-14)
    np.testing.assert_allclose(cim.evaluate_jacobian(), Cinv, atol=1e-14)
    assert (cm << cim).is_close(TpsaMap(d))
    assert (cim << cm).is_close(TpsaMap(d))
    assert phasor_pair_factors(dim, method=method) == (
        (-2j,) * (rank//2) + (1.,) * ((dim-rank)//2)
    )
    if dim % 2 == 0:
        S = symplectic_unit_matrix(dim)
        expected = np.diag(np.repeat(phasor_pair_factors(dim, method=method), 2)) @ S
        np.testing.assert_allclose(Cinv @ S @ Cinv.T, expected, atol=1e-14)

    m = TpsaMap([z[0] + 0.1*k + z[1]**2, z[1] - k*z[0]**2, *z[2:]])
    mc = map_to_phasor(m, method=method)
    assert mc.is_complex
    dc = phasor_descriptor(d, method=method)
    assert mc.descriptor is dc and dc is not d
    assert dc.ptr == d.ptr
    assert mc.hx_plus is mc.flat[0]
    assert dc.var_names == PHASOR_NAMES[:rank] + names[rank:]
    assert dc.param_names == d.param_names and dc.max_orders == d.max_orders
    assert dc.order == d.order and dc.param_order == d.param_order
    assert real_descriptor(dc, method=method) is d
    assert mc.truncation_order == m.truncation_order
    rename = dict(zip(d.var_names, dc.var_names, strict=True))
    assert mc.is_close((cim << (m << cm)).change_descriptor(dc, var_name_map=rename))
    with pytest.raises(ValueError, match='variable'):
        m.compose(mc)
    with pytest.raises(ValueError, match='incompatible descriptors'):
        z[0] + dc.var('hx_plus')
    recovered = map_to_real(mc, method=method)
    assert not recovered.is_complex
    assert recovered.is_close(m)
    if rank < dim:
        assert mc.flat[-1].is_close(dc.vars()[-1])


def test_phasor_sign_and_scalar_field_covariance():
    d = Descriptor(var_names=('x', 'px'), order=4, param_names=('k',), param_order=2)
    q, p = d.vars()
    k = d.param('k')
    f = (1+k)*q**3/3
    fc = generator_to_phasor(f)
    dc = fc.descriptor
    hp, hm = dc.vars()
    kc = dc.param('k')
    assert fc.is_close((1+kc)*(hp+hm)**3/24)
    v = TpsaVectorField.from_generator(f)
    vc = field_to_phasor(v)
    expected = 0.25j*(1+kc)*(hp+hm)**2
    assert vc.flat[0].is_close(expected)
    assert vc.flat[1].is_close(-expected)
    assert vc.is_close(TpsaVectorField.from_generator(fc, pair_factors=(-2j,)))
    assert vc.to_generator(pair_factors=(-2j,)).is_close(fc)
    assert generator_to_real(fc).is_close(f)
    assert field_to_real(vc).is_close(v)
    assert map_to_phasor(TpsaMap(d).exp_fgrad(v)).is_close(TpsaMap(dc).exp_fgrad(vc))


@pytest.mark.parametrize('dim,method', [(2, None), (4, '4d'), (6, '6d')])
@pytest.mark.parametrize('grading', ['total', 'phase_space'])
def test_dragt_phasor_round_trip(dim, method, grading):
    d = Descriptor(var_names=NAMES[:dim], order=4, param_names=('k',), param_order=2)
    z = d.vars()
    q, p = z[:2]
    k = d.param('k')
    rotation = []
    angles = (0.71 + 0.12*k, 1.21, 0.19)[:dim//2]
    for x, px, angle in zip(z[::2], z[1::2], angles, strict=True):
        c, s = np.cos(angle), np.sin(angle)
        rotation.extend((c*x+s*px, -s*x+c*px))
    rot = TpsaMap(rotation)
    shift = TpsaMap(d, x=q+0.02+0.03*k, px=p-0.01*k)
    # Noncommuting kicks, with a top-order scalar term k**2*q**3 of order 5.
    kick3 = TpsaMap(d, px=p+(0.21+0.1*k+0.04*k*k)*q*q)
    kick4 = TpsaMap(d, x=q+0.15*p**3)
    m = shift << (rot << (kick4 << kick3))
    real = DragtFinnFactorisation.from_map(m, method=method, grading=grading)
    # Retain an explicit nonzero diagnostic and residual to test provenance
    # independently of the size of numerical projection/reconstruction errors.
    diagnostic = MappingProxyType({**real.projection_errors, 3: 1e-14})
    residual = TpsaMap([1e-14*q*q, d.zero(), *[d.zero() for _ in z[2:]]])
    real = replace(real, projection_errors=diagnostic, residual=residual)
    comp = real.to_phasor()
    assert real.basis == 'real'
    assert comp.basis == 'phasor'
    assert comp.method == method and comp.grading == grading
    assert comp.projection_errors is diagnostic
    assert comp.projection_errors_basis == real.projection_errors_basis == 'real'
    assert comp.to_phasor() is comp and real.to_real() is real
    assert comp.pair_factors == (-2j,) * (dim//2)
    assert real.pair_factors == (1.,) * (dim//2)
    assert comp.residual.is_close(map_to_phasor(residual, method=method), atol=1e-20)
    assert comp.reconstruct().is_close(map_to_phasor(m, method=method))
    assert comp.linear_map.is_close(map_to_phasor(real.linear_map, method=method))
    assert comp.translation.is_close(map_to_phasor(real.translation, method=method))
    dc = comp.linear_map.descriptor
    assert dc is phasor_descriptor(d, method=method)
    if grading == 'phase_space':
        expected = []
        h = dc.vars()
        kc = dc.param('k')
        angles_c = (0.71 + 0.12*kc, 1.21, 0.19)[:dim//2]
        for hp, hm, angle in zip(h[::2], h[1::2], angles_c, strict=True):
            c, s = np.cos(angle), np.sin(angle)
            expected.extend(((c-1j*s)*hp, (c+1j*s)*hm))
        assert comp.linear_map.is_close(TpsaMap(expected))
        gd = comp.generators[3].descriptor
        assert gd.order == 5 and gd.param_order == d.param_order
        assert comp.generators[3].get((3,) + (0,)*(dim-1) + (2,)) == pytest.approx(0.04/24)
    for j, fc in comp.generators.items():
        assert fc.descriptor is phasor_descriptor(real.generators[j].descriptor, method=method)
        assert comp.fields[j].descriptor is dc
        field = TpsaVectorField.from_generator(fc, pair_factors=comp.pair_factors)
        assert comp.fields[j].is_close(field.change_descriptor(dc, truncate=True))
    back = comp.to_real()
    assert back.basis == 'real'
    assert back.projection_errors is diagnostic
    assert not back.linear_map.is_complex and not back.translation.is_complex
    assert back.reconstruct().is_close(m)
    assert back.residual.is_close(residual, atol=1e-20)
    for j in real.generators:
        assert not back.fields[j].is_complex
        assert back.generators[j].is_close(real.generators[j])
        assert back.fields[j].is_close(real.fields[j])


def test_56d_mixed_poisson_factors_and_longitudinal_completion():
    d = Descriptor(var_names=NAMES, order=4, param_names=('k',), param_order=2)
    x, px, y, py, zeta, pzeta = d.vars()
    k = d.param('k')
    theta = 0.7 + 0.12*pzeta + 0.05*k
    c, s = np.cos(theta), np.sin(theta)
    rot = TpsaMap([c*x+s*px, -s*x+c*px, y, py,
                   zeta+0.12*(x*x+px*px)/2, pzeta])
    strength = 0.2+0.3*pzeta+0.1*k
    kick = TpsaMap(d, px=px+strength*x*x, zeta=zeta-0.1*x**3)
    shift = TpsaMap(d, zeta=zeta+0.1+0.4*pzeta)
    m = shift << (rot << kick)
    real = DragtFinnFactorisation.from_map(m, method='56d', grading='phase_space')
    comp = real.to_phasor()
    assert comp.pair_factors == (-2j, -2j, 1.)
    dc = comp.linear_map.descriptor
    hp, hm, _, _, zc, pc = dc.vars()
    kc = dc.param('k')
    theta_c = 0.7 + 0.12*pc + 0.05*kc
    cc, sc = np.cos(theta_c), np.sin(theta_c)
    assert comp.linear_map.flat[0].is_close((cc-1j*sc)*hp)
    assert comp.linear_map.flat[1].is_close((cc+1j*sc)*hm)
    assert comp.linear_map.flat[4].is_close(zc+0.06*hp*hm)
    assert comp.translation.flat[4].is_close(zc+0.1+0.4*pc)
    assert comp.fields[3].flat[4].is_close(-0.1*(hp+hm)**3/8)
    assert comp.fields[3].flat[5].norm() < 1e-12
    field = TpsaVectorField.from_generator(comp.generators[3], pair_factors=comp.pair_factors)
    assert field.change_descriptor(dc, truncate=True).is_close(comp.fields[3])
    assert comp.reconstruct().is_close(map_to_phasor(m, method='56d'))
    assert comp.reconstruct().flat[5].is_close(pc)
    assert comp.to_real().reconstruct().is_close(m)


def test_inverse_rejects_nonreal_coefficients_and_restricted_caps():
    d = Descriptor(var_names=('x', 'px'), order=3)
    dc = phasor_descriptor(d)
    x, px = dc.vars()
    with pytest.raises(ValueError, match='non-real'):
        generator_to_real(x)  # A single h+ does not represent a real polynomial.
    with pytest.raises(ValueError, match='non-real'):
        map_to_real(TpsaMap([x, 2*px]))
    with pytest.raises(ValueError, match='non-real'):
        field_to_real(TpsaVectorField([x, 2*px]))
    restricted = Descriptor(var_names=d.var_names, order=3, max_orders=(2, 3))
    with pytest.raises(ValueError, match='restricted oscillatory'):
        _phasor_maps(restricted)
    with pytest.raises(ValueError, match='requires 6 variables'):
        _phasor_maps(d, method='6d')


def test_conversion_preserves_lower_scalar_and_map_truncation_order():
    d = Descriptor(var_names=('x', 'px'), order=5)
    x, px = d.vars()
    f = (x*x+px**3).truncate(3)
    fc = generator_to_phasor(f)
    assert fc.truncation_order == 3
    assert generator_to_real(fc).truncation_order == 3
    assert generator_to_real(fc).is_close(f)
    m = TpsaMap([x, px+x*x]).truncate(2)
    mc = map_to_phasor(m)
    assert mc.truncation_order == 2
    back = map_to_real(mc)
    assert back.truncation_order == 2 and back.is_close(m)


def test_custom_coordinate_names_are_restored():
    d = Descriptor(var_names=('q', 'p'), order=4, param_names=('k',), param_order=2)
    q, p = d.vars()
    k = d.param('k')
    f = (1+k)*q**3/3
    v = TpsaVectorField.from_generator(f)
    m = TpsaMap(d).exp_fgrad(v)
    fc = generator_to_phasor(f)
    mc = map_to_phasor(m)
    assert mc.descriptor.var_names == ('hx_plus', 'hx_minus')
    assert map_to_real(mc, real_names=d.var_names).is_close(m)
    assert generator_to_real(fc, real_names=d.var_names).is_close(f)
    assert field_to_real(field_to_phasor(v), real_names=d.var_names).is_close(v)
    fact = DragtFinnFactorisation.from_map(m)
    back = fact.to_phasor().to_real()
    assert back.linear_map.descriptor is d
    assert back.reconstruct().is_close(m)
    assert back.generators[3].descriptor is fact.generators[3].descriptor


def test_descriptor_label_validation():
    d = Descriptor(var_names=('x', 'px'), order=3)
    dc = phasor_descriptor(d)
    with pytest.raises(ValueError, match='reserved phasor'):
        phasor_descriptor(dc)
    with pytest.raises(ValueError, match='Expected phasor'):
        real_descriptor(d)
    with pytest.raises(ValueError, match='real_names'):
        real_descriptor(dc, real_names=('q',))
    collision = Descriptor(var_names=('x', 'px'), order=3, param_names=('hx_plus',))
    with pytest.raises(ValueError, match='both variable and parameter'):
        phasor_descriptor(collision)
