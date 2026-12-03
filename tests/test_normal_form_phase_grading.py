# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #

import numpy as np
import pytest

from madng_tpsa import Descriptor, TpsaMap
from xtrack.normal_form import DragtFinnFactorisation, LinearNormalForm


NAMES = ('x', 'px', 'y', 'py', 'zeta', 'pzeta')


def _rotation(d, angles):
    result = []
    z = d.vars()
    for q, p, angle in zip(z[::2], z[1::2], angles, strict=True):
        c, s = np.cos(angle), np.sin(angle)
        result.extend((c*q + s*p, -s*q + c*p))
    return TpsaMap(result)


@pytest.mark.parametrize('dim', [2, 4, 6])
def test_parametric_rotation_and_top_order_generator(dim):
    d = Descriptor(var_names=NAMES[:dim], order=6, param_names=('k',), param_order=4)
    x, px = d.vars()[:2]
    k = d.param('k')
    strength = 0.21 + 0.15*k - 0.07*k**2 + 0.03*k**4
    rot = _rotation(d, (0.71 + 0.12*k + 0.05*k**2, 1.21, 0.19)[:dim//2])
    shift = TpsaMap(d, x=x + 0.02 + 0.1*k + 0.04*k**2,
                    px=px - 0.03*k)
    sext = TpsaMap(d, px=px + strength*x*x)
    m = shift << (rot << sext)
    fact = DragtFinnFactorisation.from_map(m, grading='phase_space')
    assert fact.grading == 'phase_space'
    assert fact.translation.is_close(shift)
    assert fact.linear_map.is_close(rot)
    assert fact.offset[0] == pytest.approx(0.02)
    assert not fact.offset.flags.writeable

    gd = fact.generators[3].descriptor
    q = gd.var('x')
    kg = gd.param('k')
    # k^4*x^3 is degree 7: it is absent from an order-6 scalar but
    # recoverable from the represented k^4*x^2 momentum kick.
    expected = (0.21 + 0.15*kg - 0.07*kg**2 + 0.03*kg**4)*q**3/3
    assert fact.generators[3].is_close(expected)
    assert fact.generators[3].get((3,) + (0,)*(dim-1) + (4,)) == pytest.approx(0.01)
    assert all(f.norm() < 1e-10 for j, f in fact.generators.items() if j > 3)
    assert fact.reconstruct().is_close(m)

    total = DragtFinnFactorisation.from_map(m, grading='total')
    assert total.reconstruct().is_close(m)
    assert not total.linear_map.is_close(fact.linear_map)


@pytest.mark.parametrize('dim', [4, 6])
def test_parametric_noncommuting_sextupole_octupole(dim):
    d = Descriptor(var_names=NAMES[:dim], order=5, param_names=('k',), param_order=2)
    x, px, y, py = d.vars()[:4]
    k = d.param('k')
    a, b = 0.2 + k, -0.3 + 0.1*k
    sext = TpsaMap(d, px=px + a/2*(x*x-y*y), py=py-a*x*y)
    octu = TpsaMap(d, px=px + b/6*(x**3-3*x*y*y),
                  py=py + b/6*(y**3-3*x*x*y))
    r1 = _rotation(d, (0.37 + 0.05*k, 0.63 - 0.02*k, 0.11)[:dim//2])
    r2 = _rotation(d, (0.52, 0.92, 0.07)[:dim//2])
    m = r2 << (octu << (r1 << sext))
    phase = DragtFinnFactorisation.from_map(m, grading='phase_space')
    gd = phase.generators[3].descriptor
    q, _, v, _ = gd.vars()[:4]
    kg = gd.param('k')
    expected3 = (0.2 + kg)/6*(q**3 - 3*q*v*v)
    # Build the conjugated octupole on the extended descriptor, to retain
    # the Hamiltonian's highest combined-degree coefficients.
    r1g = _rotation(gd, (0.37 + 0.05*kg, 0.63 - 0.02*kg, 0.11)[:dim//2])
    expected4 = r1g.pullback((-0.3 + 0.1*kg)/24*(q**4 - 6*q*q*v*v + v**4))
    assert phase.generators[3].is_close(expected3)
    assert phase.generators[4].is_close(expected4)
    assert all(f.norm() < 1e-10 for j, f in phase.generators.items() if j > 4)
    assert phase.linear_map.is_close(r2 << r1)
    assert phase.reconstruct().is_close(m)
    assert DragtFinnFactorisation.from_map(m).reconstruct().is_close(m)


def test_56d_transverse_grading_with_canonical_completion():
    d = Descriptor(var_names=NAMES, order=4, param_names=('k',), param_order=2)
    x, px, y, py, zeta, pzeta = d.vars()
    k = d.param('k')
    theta = 0.7 + 0.12*pzeta + 0.05*k + 0.02*pzeta*k
    phi = 1.1 - 0.08*pzeta
    rot = _rotation(d, (theta, phi, 0.))
    # For R=exp(theta*S), the canonical zeta completion is +theta' J.
    rot[4] = zeta + (0.12 + 0.02*k)*(x*x+px*px)/2 - 0.08*(y*y+py*py)/2
    t = 0.02 + 0.03*pzeta + 0.04*pzeta*k + 0.05*k**2
    slip = 0.1 + 0.4*pzeta + 0.03*pzeta**2 + 0.04*k*pzeta
    translation = TpsaMap(d, x=x+t, zeta=zeta+slip+(0.03+0.04*k)*px)

    # f3=(0.2+0.3*pzeta+0.1*k)*x^3/3; its zeta field has degree 3,
    # not 2. f4 includes a degree-5 Hamiltonian term recovered from a
    # degree-4 map, including a degree-4 longitudinal field.
    a = 0.2 + 0.3*pzeta + 0.1*k
    b = -0.15 + 0.07*pzeta
    kick3 = TpsaMap(d, px=px+a*x*x, zeta=zeta-0.3*x**3/3)
    kick4 = TpsaMap(d, x=x-b*px**3, zeta=zeta-0.07*px**4/4)
    kick5 = TpsaMap(d, py=py + 0.04*y**4)
    m = translation << (rot << (kick5 << (kick4 << kick3)))
    fact = DragtFinnFactorisation.from_map(m, grading='phase_space', method='56d')
    gd = fact.generators[3].descriptor
    q, p, v, _, _, delta = gd.vars()
    kg = gd.param('k')
    assert fact.generators[3].is_close((0.2+0.3*delta+0.1*kg)*q**3/3)
    assert fact.generators[4].is_close((-0.15+0.07*delta)*p**4/4)
    assert fact.generators[5].is_close(0.04*v**5/5)
    assert fact.fields[5].flat[4].norm() < 1e-10
    assert fact.fields[3].flat[4].is_close(-0.3*x**3/3)
    assert fact.fields[4].flat[4].is_close(-0.07*px**4/4)
    assert fact.translation.is_close(translation)
    assert fact.linear_map.is_close(rot)
    assert fact.reconstruct().is_close(m)
    assert DragtFinnFactorisation.from_map(m, grading='total').reconstruct().is_close(m)


def test_56d_rejects_missing_longitudinal_completion():
    d = Descriptor(var_names=NAMES, order=4)
    pzeta = d.var('pzeta')
    bad = _rotation(d, (0.7 + 0.12*pzeta, 1.1, 0.))
    with pytest.raises(ValueError, match='Non-symplectic affine family'):
        DragtFinnFactorisation.from_map(bad, grading='phase_space', method='56d')


def test_phase_grading_rejects_nonsymplectic_parametric_linear_family():
    d = Descriptor(var_names=('x', 'px'), order=4, param_names=('k',), param_order=2)
    x, px = d.vars()
    m = TpsaMap([x*(1+d.param('k')), px])
    with pytest.raises(ValueError, match='Non-symplectic affine family'):
        DragtFinnFactorisation.from_map(m, grading='phase_space')


@pytest.mark.parametrize('method', ['4d', '6d', '56d'])
def test_linear_normal_form_defaults_to_phase_grading(method):
    dim = 4 if method == '4d' else 6
    d = Descriptor(var_names=NAMES[:dim], order=4, param_names=('k',), param_order=2)
    k = d.param('k')
    angles = (0.71+0.12*k, 1.21, 0.19 if method == '6d' else 0.)[:dim//2]
    m = _rotation(d, angles)
    linear = LinearNormalForm.from_map(m, method=method, symplectify=False)
    fact = linear.factorisation()
    assert fact.grading == 'phase_space'
    assert fact.method == method
    assert fact.linear_map.is_close(linear.scaled_normalised_map)
    assert all(f.norm() < 1e-10 for f in fact.generators.values())
    assert fact.reconstruct().is_close(linear.scaled_normalised_map)
    legacy = linear.factorisation(grading='total')
    assert legacy.reconstruct().is_close(linear.scaled_normalised_map)


def test_partially_normalised_family_is_not_discarded():
    d = Descriptor(var_names=NAMES[:4], order=4, param_names=('k',), param_order=2)
    x, px, y, py = d.vars()
    k = d.param('k')
    c, s = np.cos(0.71), np.sin(0.71)
    cy, sy = np.cos(1.21), np.sin(1.21)
    # Conjugate a fixed rotation by diag(exp(k), exp(-k)). The nominal
    # rotation is already normalised, but the parametric family is not.
    m = TpsaMap([c*x + s*(2*k).exp()*px, -s*(-2*k).exp()*x + c*px,
                 cy*y + sy*py, -sy*y + cy*py])
    linear = LinearNormalForm.from_map(m, method='4d', symplectify=False,
                                       max_parameter_degree=0, parameter_scales=None,
                                       coordinate_scale=1.)
    fact = linear.factorisation()
    assert linear.max_parameter_degree == 0
    assert fact.linear_map.is_close(linear.scaled_normalised_map)
    actual = fact.linear_map.jacobian()
    assert actual.truncate(0).is_close(linear.R_matrix.truncate(0))
    assert (actual - linear.R_matrix).norm() > 1e-3
    assert all(f.norm() < 1e-10 for f in fact.generators.values())
    assert fact.reconstruct().is_close(linear.scaled_normalised_map)
