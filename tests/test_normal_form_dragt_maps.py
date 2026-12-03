# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #

import numpy as np
import pytest

from madng_tpsa import Descriptor, TpsaMap
from xtrack.normal_form import DragtFinnFactorisation


def _rotation(d, angles):
    components = []
    variables = d.vars()
    for q, p, angle in zip(variables[::2], variables[1::2], angles, strict=True):
        c, s = np.cos(angle), np.sin(angle)
        components.extend((c*q + s*p, -s*q + c*p))
    return TpsaMap(components)


@pytest.mark.parametrize('dim', [2, 4, 6])
def test_henon_factorisation(dim):
    d = Descriptor(var_names=('x', 'px', 'y', 'py', 'zeta', 'pzeta')[:dim], order=6)
    v = list(d.vars())
    x, px = v[:2]
    a = 0.15
    f3 = a*x**3/3
    v[1] = px + a*x*x
    if dim >= 4:
        y, py = v[2:4]
        f3 -= a*x*y*y
        v[1] -= a*y*y
        v[3] = py - 2*a*x*y
    if dim == 6:
        z, pz = v[4:6]
        f3 += a*x*z*z/2
        v[1] += a*z*z/2
        v[5] = pz + a*x*z
    rot = _rotation(d, (0.71, 1.21, 0.19)[:dim//2])
    m = rot << TpsaMap(v)
    fact = DragtFinnFactorisation.from_map(m)
    gd = fact.generators[3].descriptor
    assert fact.generators[3].is_close(f3.change_descriptor(gd))
    assert all(f.norm() < 1e-11 for j, f in fact.generators.items() if j > 3)
    assert (fact.reconstruct() - m).norm() < 1e-10
    assert (fact.linear_map - rot).norm() < 1e-12

    # Repeated rotation/kick products contain genuinely higher-order terms.
    mt = m << (m << m)
    fact = DragtFinnFactorisation.from_map(mt)
    assert any(f.norm() > 1e-8 for j, f in fact.generators.items() if j >= 4)
    assert (fact.reconstruct() - mt).norm() < 1e-9


@pytest.mark.parametrize('dim', [4, 6])
@pytest.mark.parametrize('with_knob', [False, True])
def test_sextupole_octupole_separated_by_rotation(dim, with_knob):
    d = Descriptor(var_names=('x', 'px', 'y', 'py', 'zeta', 'pzeta')[:dim],
                   order=6, param_names=('k',) if with_knob else (), param_order=2)
    x, px, y, py = d.vars()[:4]
    k2, k3 = 0.21, -0.37
    k = d.param('k') if with_knob else 0.
    k2 = k2 + k
    f3 = k2/6*(x**3 - 3*x*y*y)
    f4 = k3/24*(x**4 - 6*x*x*y*y + y**4)
    # Build thin kicks independently of exp_fgrad, with the native sign.
    sext = TpsaMap(d, px=px + k2/2*(x*x-y*y), py=py-k2*x*y)
    octu = TpsaMap(d, px=px + k3/6*(x**3-3*x*y*y),
                  py=py + k3/6*(y**3-3*x*x*y))
    r1 = _rotation(d, (0.37, 0.63, 0.11)[:dim//2])
    r2 = _rotation(d, (0.52, 0.92, 0.07)[:dim//2])
    m = r2 << (octu << (r1 << sext))
    fact = DragtFinnFactorisation.from_map(m)
    gd = fact.generators[3].descriptor
    assert fact.generators[3].is_close(f3.homogeneous(3).change_descriptor(gd))
    # The octupole is conjugated by the intervening rotation. A knob-
    # dependent sextupole contributes another total-degree-four generator.
    expected4 = r1.pullback(f4)
    if with_knob:
        expected4 += f3.homogeneous(4)
    assert fact.generators[4].is_close(expected4.change_descriptor(gd))
    assert (fact.reconstruct() - m).norm() < 1e-9
