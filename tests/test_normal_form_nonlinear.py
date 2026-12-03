# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #

import numpy as np
import pytest

from madng_tpsa import Descriptor, TpsaMap, TpsaVectorField
from xtrack.normal_form import DragtFinnFactorisation, LinearNormalForm, NonlinearNormalForm
from xtrack.normal_form.nonlinear_normal_form import solve_homological_equation
from xtrack.normal_form.phasor import generator_to_phasor, map_to_phasor, map_to_real


NAMES = ('x', 'px', 'y', 'py', 'zeta', 'pzeta')


def _lie_map(generator, descriptor):
    field = TpsaVectorField.from_generator(generator).change_descriptor(descriptor, truncate=True)
    return TpsaMap(descriptor).exp_fgrad(field)


@pytest.mark.parametrize('angle,retained', [(0.71, False), (2*np.pi/3, True),
                                           (2*np.pi/3+1e-12, True)])
def test_homological_equation_with_parametric_divisor(angle, retained):
    d = Descriptor(var_names=('hx_plus', 'hx_minus'), order=5,
                   param_names=('k',), param_order=2)
    hp, hm = d.vars()
    k = d.param('k')
    theta = angle + 0.17*k
    c, s = np.cos(theta), np.sin(theta)
    lp, lm = c-1j*s, c+1j*s
    cubic = (1+0.2*k+0.1*k*k)*(hp**3+hm**3)
    action = 0.2*(hp*hm)**2
    f = cubic + action
    g, normal = solve_homological_equation(f, (lp, lm))
    rotation = TpsaMap([lp*hp, lm*hm])
    assert (f + g - rotation.pullback(g)).is_close(normal, atol=1e-11, rtol=0.)
    if retained:
        assert normal.is_close(f)
        assert g.norm() == 0.
    else:
        assert normal.is_close(action)
        assert g.get((3, 0, 0)) == pytest.approx(1/(np.exp(-3j*angle)-1))
        assert abs(g.get((3, 0, 1))) > 1e-3


@pytest.mark.parametrize('dim,method', [(2, None), (4, '4d'), (6, '6d')])
def test_recover_known_normal_form(dim, method):
    d = Descriptor(var_names=NAMES[:dim], order=4, param_names=('k',), param_order=2)
    gd = Descriptor(var_names=d.var_names, order=5, param_names=d.param_names, param_order=2)
    z = d.vars()
    q, p, *other = gd.vars()
    k = gd.param('k')
    angles = (0.71 + 0.12*d.param('k'), 1.21, 0.19)[:dim//2]
    rotation = []
    for x, px, angle in zip(z[::2], z[1::2], angles, strict=True):
        c, s = np.cos(angle), np.sin(angle)
        rotation.extend((c*x+s*px, -s*x+c*px))
    linear = TpsaMap(rotation)
    g3 = (0.2+0.03*k+0.01*k*k)*q**3
    k4 = 0.07*(q*q+p*p)**2*(1+0.1*k)
    if other:
        g3 += 0.05*q*other[-2]**2
        k4 += 0.03*(q*q+p*p)*(other[-2]**2+other[-1]**2)
    transform = _lie_map(g3, d)
    inverse = _lie_map(-g3, d)
    normal = linear << _lie_map(k4, d)
    m = transform << (normal << inverse)
    fact = DragtFinnFactorisation.from_map(m, method=method, grading='phase_space')
    nf = NonlinearNormalForm.from_factorisation(fact)
    assert nf.basis == 'phasor'
    assert nf.normal_generators[3].norm() < 1e-11
    assert nf.transformation_generators[3].is_close(generator_to_phasor(g3, method=method))
    assert nf.normal_generators[4].is_close(generator_to_phasor(k4, method=method))
    assert nf.transformation_generators[4].norm() < 1e-10
    assert nf.transformation_generators[5].norm() < 1e-10
    assert nf.normal_map.is_close(map_to_phasor(normal, method=method))
    assert nf.transformation.is_close(map_to_phasor(transform, method=method))
    assert (nf.transformation << nf.inverse_transformation).is_close(TpsaMap(nf.normal_map.descriptor))
    assert map_to_real(nf.reconstruct(), method=method).is_close(m)
    assert NonlinearNormalForm.from_factorisation(fact.to_phasor()).normal_map.is_close(nf.normal_map)


def test_cubic_kick_induces_quartic_normal_term():
    d = Descriptor(var_names=NAMES[:2], order=4)
    q, p = d.vars()
    theta = 0.71
    linear = TpsaMap([np.cos(theta)*q+np.sin(theta)*p, -np.sin(theta)*q+np.cos(theta)*p])
    m = linear << TpsaMap(d, px=p+0.2*q*q)
    fact = DragtFinnFactorisation.from_map(m, grading='phase_space')
    nf = NonlinearNormalForm.from_factorisation(fact)
    assert fact.generators[4].norm() < 1e-12
    assert nf.normal_generators[3].norm() < 1e-12
    assert abs(nf.normal_generators[4].get((2, 2))) > 1e-4
    hp, hm = nf.normal_generators[4].descriptor.vars()
    assert nf.normal_generators[4].is_close(nf.normal_generators[4].get((2, 2))*(hp*hm)**2)
    assert nf.reconstruct().is_close(map_to_phasor(m))


def test_exact_third_order_resonance():
    d = Descriptor(var_names=NAMES[:2], order=3)
    q, p = d.vars()
    theta = 2*np.pi/3
    linear = TpsaMap([np.cos(theta)*q+np.sin(theta)*p, -np.sin(theta)*q+np.cos(theta)*p])
    m = linear << TpsaMap(d, px=p+0.2*q*q)
    fact = DragtFinnFactorisation.from_map(m, grading='phase_space')
    nf = NonlinearNormalForm.from_factorisation(fact)
    f = fact.to_phasor().generators[3]
    k = nf.normal_generators[3]
    hp, hm = k.descriptor.vars()
    assert k.is_close(f.get((3, 0))*hp**3+f.get((0, 3))*hm**3)
    assert k.norm() > 0.
    assert nf.reconstruct().is_close(map_to_phasor(m))


def test_56d_normal_form_and_longitudinal_completion():
    d = Descriptor(var_names=NAMES, order=4, param_names=('k',), param_order=2)
    gd = Descriptor(var_names=NAMES, order=5, param_names=('k',), param_order=2)
    x, px, y, py, zeta, pzeta = d.vars()
    theta = 0.71+0.12*pzeta+0.05*d.param('k')
    c, s = np.cos(theta), np.sin(theta)
    cy, sy = np.cos(1.21), np.sin(1.21)
    linear = TpsaMap([c*x+s*px, -s*x+c*px, cy*y+sy*py, -sy*y+cy*py,
                      zeta+0.06*(x*x+px*px)+0.4*pzeta+0.1, pzeta])
    q, p, _, _, _, delta = gd.vars()
    g3 = (0.2+0.05*delta+0.03*gd.param('k'))*q**3
    k4 = 0.07*(1+0.1*delta)*(q*q+p*p)**2
    transform = _lie_map(g3, d)
    # A constant longitudinal slip commutes with the transformation; keep
    # it outside the synthetic conjugation to avoid feed-down in composition.
    slip = TpsaMap(d, zeta=zeta+0.1)
    linear[4] = linear.flat[4] - 0.1
    normal = linear << _lie_map(k4, d)
    m = slip << (transform << (normal << _lie_map(-g3, d)))
    fact = DragtFinnFactorisation.from_map(m, method='56d', grading='phase_space')
    nf = NonlinearNormalForm.from_factorisation(fact)
    assert nf.normal_generators[4].is_close(generator_to_phasor(k4, method='56d'))
    assert nf.transformation_generators[3].is_close(generator_to_phasor(g3, method='56d'))
    assert nf.normal_map.is_close(map_to_phasor(slip << normal, method='56d'))
    assert map_to_real(nf.reconstruct(), method='56d').is_close(m)
    assert (nf.transformation.flat[4] - nf.normal_map.descriptor.var('zeta')).norm() > 1e-4
    assert nf.normal_map.flat[5].is_close(nf.normal_map.descriptor.var('pzeta'))


def test_nonrotational_family_and_total_grading_rejected():
    d = Descriptor(var_names=NAMES[:2], order=3, param_names=('k',), param_order=1)
    q, p = d.vars()
    k = d.param('k')
    m = TpsaMap([q+k*p, p])
    fact = DragtFinnFactorisation.from_map(m, grading='phase_space')
    with pytest.raises(ValueError, match='Non-diagonal rotation'):
        NonlinearNormalForm.from_factorisation(fact)
    with pytest.raises(ValueError, match='phase_space'):
        NonlinearNormalForm.from_factorisation(DragtFinnFactorisation.from_map(TpsaMap(d)))
    with pytest.raises(ValueError, match='Non-centred'):
        shifted = TpsaMap(d, x=q+0.1)
        NonlinearNormalForm.from_factorisation(
            DragtFinnFactorisation.from_map(shifted, grading='phase_space'))


def test_linear_normal_form_integration():
    d = Descriptor(var_names=NAMES[:4], order=3)
    x, px, y, py = d.vars()
    theta, phi = 0.71, 1.21
    m = TpsaMap([np.cos(theta)*x+np.sin(theta)*px, -np.sin(theta)*x+np.cos(theta)*px,
                 np.cos(phi)*y+np.sin(phi)*py, -np.sin(phi)*y+np.cos(phi)*py])
    m = m << TpsaMap(d, px=px+0.1*x*x)
    linear = LinearNormalForm.from_map(m, method='4d', symplectify=False)
    nf = linear.nonlinear_normal_form()
    assert map_to_real(nf.reconstruct(), method='4d').is_close(linear.scaled_normalised_map)
