# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #

import numpy as np
import pytest

from madng_tpsa import Descriptor, TpsaMap, TpsaVectorField
from xtrack.normal_form import DragtFinnFactorisation, LinearNormalForm, NonlinearNormalForm
from xtrack.normal_form.linear import rescale_map
from xtrack.normal_form.phasor import map_to_phasor


def _lie_map(generator, descriptor):
    field = TpsaVectorField.from_generator(generator).change_descriptor(descriptor, truncate=True)
    return TpsaMap(descriptor).exp_fgrad(field)


def _rotation(q, p, theta):
    c, s = np.cos(theta), np.sin(theta)
    return c*q+s*p, -s*q+c*p


def test_scaled_action_tunes_and_parametric_rdts():
    d = Descriptor(var_names=('x', 'px'), order=5, param_names=('k',), param_order=2)
    gd = Descriptor(var_names=d.var_names, order=6, param_names=d.param_names, param_order=2)
    q, p = gd.vars()
    k = gd.param('k')
    j = (q*q+p*p)/2
    g = (0.2+0.03*k+0.01*k*k)*q**3
    h = (0.7+0.15*k+0.04*k*k)*j*j + 0.1*j**3
    theta = 0.71+0.12*d.param('k')+0.03*d.param('k')**2
    rotation = TpsaMap(_rotation(*d.vars(), theta))
    normal = rotation << _lie_map(h, d)
    m = _lie_map(g, d) << (normal << _lie_map(-g, d))
    scales = {'x': 0.25, 'px': 0.25, 'k': 0.5}
    scaled = rescale_map(m, scales)
    fact = DragtFinnFactorisation.from_map(scaled, grading='phase_space', argument_scales=scales)
    nf = NonlinearNormalForm.from_factorisation(fact)
    assert fact.argument_scales == scales
    assert fact.to_phasor().argument_scales == {'hx_plus': 0.25, 'hx_minus': 0.25, 'k': 0.5}
    assert fact.to_phasor().to_real().argument_scales == scales
    assert nf.coordinate_scale == 0.25
    assert nf.parameter_scales == {'k': 0.5}
    assert fact.reconstruct().is_close(scaled)
    assert fact.reconstruct(physical=True).is_close(m)
    assert nf.reconstruct(physical=True).is_close(map_to_phasor(m), atol=1e-10)

    ad = nf.action_descriptor
    assert ad.var_names == ('Jx',)
    assert ad.param_names == ('k',)
    j, = ad.vars()
    k = ad.param('k')
    expected_h = (0.7+0.15*k+0.04*k*k)*j*j+0.1*j**3
    expected_q = (0.71+0.12*k+0.03*k*k)/(2*np.pi)-expected_h.derivative('Jx')/(2*np.pi)
    assert nf.action_hamiltonian.is_close(expected_h, atol=1e-9)
    qx = nf.tunes['qx']
    assert qx.is_close(expected_q, atol=1e-9)
    assert qx.derivative('Jx', 'k').const_part == pytest.approx(-0.15/np.pi)
    assert qx.derivative(('Jx', 2)).const_part == pytest.approx(-0.3/np.pi)
    assert nf.rdts[(3, 0)].is_close((0.2+0.03*k+0.01*k*k)/8, atol=1e-9)
    assert nf.rdts[(2, 1)].is_close(3*(0.2+0.03*k+0.01*k*k)/8, atol=1e-9)
    assert nf.rdts[(3, 0)].derivative(('k', 2)).const_part == pytest.approx(0.02/8)
    assert not nf.resonant_terms


def test_linear_normal_form_propagates_scales():
    d = Descriptor(var_names=('x', 'px', 'y', 'py'), order=3,
                   param_names=('k',), param_order=1)
    x, px, y, py = d.vars()
    m = TpsaMap([*_rotation(x, px, 0.71+0.12*d.param('k')),
                 *_rotation(y, py, 1.21)])
    linear = LinearNormalForm.from_map(m, method='4d', symplectify=False,
                                       coordinate_scale=0.25, parameter_scales={'k': 0.5})
    fact = linear.factorisation()
    nf = linear.nonlinear_normal_form()
    assert linear.coordinate_scale == fact.coordinate_scale == nf.coordinate_scale == 0.25
    assert fact.argument_scales == linear.argument_scales
    assert linear.parameter_scales == nf.parameter_scales == {'k': 0.5}
    assert nf.tunes['qx'].derivative('k').const_part == pytest.approx(0.12/(2*np.pi))
    assert nf.reconstruct(physical=True).is_close(map_to_phasor(linear.R, method='4d'))


def test_56d_physical_spectator_scales():
    names = ('x', 'px', 'y', 'py', 'zeta', 'pzeta')
    d = Descriptor(var_names=names, order=4, param_names=('k',), param_order=1)
    gd = Descriptor(var_names=names, order=5, param_names=('k',), param_order=1)
    x, px, y, py, zeta, pzeta = d.vars()
    q, p, _, _, _, delta = gd.vars()
    k = gd.param('k')
    theta = 0.71+0.12*pzeta+0.05*d.param('k')
    rotation = TpsaMap([*_rotation(x, px, theta), *_rotation(y, py, 1.21),
                        zeta+0.06*(x*x+px*px)+0.4*pzeta, pzeta])
    g = (0.2+0.03*k+0.05*delta)*q**3
    h = 0.7*(1+0.1*delta)*((q*q+p*p)/2)**2
    m = _lie_map(g, d) << ((rotation << _lie_map(h, d)) << _lie_map(-g, d))
    scales = dict.fromkeys(names[:4], 0.25) | {'zeta': 0.125, 'pzeta': 0.5, 'k': 0.5}
    fact = DragtFinnFactorisation.from_map(rescale_map(m, scales), method='56d',
                                           grading='phase_space', argument_scales=scales)
    nf = NonlinearNormalForm.from_factorisation(fact)
    ad = nf.action_descriptor
    assert ad.var_names == ('Jx', 'Jy', 'pzeta')
    j, _, delta = ad.vars()
    k = ad.param('k')
    expected = (0.71+0.12*delta+0.05*k)/(2*np.pi)-0.7*(1+0.1*delta)*j/np.pi
    assert nf.tunes['qx'].is_close(expected, atol=1e-9)
    assert nf.transverse_rdts[(3, 0, 0, 0)].is_close((0.2+0.03*k+0.05*delta)/8, atol=1e-9)
    assert nf.reconstruct(physical=True).is_close(map_to_phasor(m, method='56d'), atol=1e-9)


def test_6d_transverse_rdts_and_synchro_betatron_terms():
    names = ('x', 'px', 'y', 'py', 'zeta', 'pzeta')
    d = Descriptor(var_names=names, order=3, param_names=('k',), param_order=1)
    gd = Descriptor(var_names=names, order=4, param_names=('k',), param_order=1)
    q, p, _, _, s, ps = gd.vars()
    k = gd.param('k')
    g = (0.2+0.04*k)*q**3+0.1*q*q*s
    h = 0.3*((q*q+p*p)/2)*((s*s+ps*ps)/2)
    z = d.vars()
    rotation = TpsaMap([v for i, angle in enumerate((0.71, 1.21, 0.19))
                        for v in _rotation(*z[2*i:2*i+2], angle)])
    m = _lie_map(g, d) << ((rotation << _lie_map(h, d)) << _lie_map(-g, d))
    nf = NonlinearNormalForm.from_factorisation(
        DragtFinnFactorisation.from_map(m, method='6d', grading='phase_space'))
    assert nf.action_descriptor.var_names == ('Jx', 'Jy', 'Js')
    assert nf.tunes['qx'].derivative('Js').const_part == pytest.approx(-0.3/(2*np.pi))
    assert nf.tunes['qs'].derivative('Jx').const_part == pytest.approx(-0.3/(2*np.pi))
    assert nf.rdts[(2, 0, 0, 0, 1, 0)].const_part == pytest.approx(0.1/8)
    assert nf.transverse_rdts[(3, 0, 0, 0)].is_close(nf.rdts[(3, 0, 0, 0, 0, 0)])
    assert (2, 0, 0, 0) not in nf.transverse_rdts


def test_resonant_normal_form_exposes_terms_but_not_action_only_tunes():
    d = Descriptor(var_names=('x', 'px'), order=3)
    x, px = d.vars()
    m = TpsaMap(_rotation(x, px, 2*np.pi/3)) << TpsaMap(d, px=px+0.2*x*x)
    nf = NonlinearNormalForm.from_factorisation(
        DragtFinnFactorisation.from_map(m, grading='phase_space'))
    assert nf.resonant_terms[(3, 0)].norm() > 0.
    assert (3, 0) not in nf.rdts
    assert nf.linear_tunes['qx'].const_part == pytest.approx(1/3)
    with pytest.raises(ValueError, match='Resonant normal form'):
        _ = nf.tunes


def test_invalid_scale_metadata():
    d = Descriptor(var_names=('x', 'px'), order=2)
    with pytest.raises(ValueError, match='same scale'):
        DragtFinnFactorisation.from_map(TpsaMap(d), argument_scales={'x': 0.25})
    with pytest.raises(ValueError, match='positive'):
        DragtFinnFactorisation.from_map(TpsaMap(d), argument_scales={'x': 0.})
