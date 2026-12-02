# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #

import numpy as np
import pytest

from madng_tpsa import Descriptor, TpsaMap, TpsaVectorField
from xtrack.normal_form import DragtFinnFactorisation, LinearNormalForm


def test_dragt_top_order_and_noncommuting_factors():
    d = Descriptor(var_names=('x', 'px'), order=4)
    x, px = d.vars()
    gd = Descriptor(var_names=d.var_names, order=5)
    q, p = gd.vars()
    f3, f4, f5 = q**3 / 3, p**4 / 4, q**5 / 5
    fields = [TpsaVectorField.from_generator(f).change_descriptor(d, truncate=True)
              for f in (f3, f4, f5)]
    # Noncommuting f3 and f4 distinguish the coordinate-map product order.
    m = TpsaMap([px, -x])
    for field in reversed(fields):
        m = m.exp_fgrad(field)
    result = DragtFinnFactorisation.from_map(m)
    for j, f in enumerate((f3, f4, f5), 3):
        assert (result.generators[j] - f).norm() < 1e-11
    assert (result.reconstruct() - m).norm() < 1e-11
    assert result.generators[5].descriptor.order == 5


def test_dragt_parametric_total_degree():
    d = Descriptor(var_names=('x', 'px'), order=4, param_names=('k',), param_order=2)
    gd = Descriptor(var_names=d.var_names, order=5, param_names=d.param_names, param_order=2)
    q, p = gd.vars()
    k = gd.param('k')
    # A knob-dependent quadratic Hamiltonian is degree 3 in the combined grading.
    f3 = k * (q*q + p*p) / 2
    f5 = k*k * q**3 / 3
    field3 = TpsaVectorField.from_generator(f3).change_descriptor(d, truncate=True)
    field5 = TpsaVectorField.from_generator(f5).change_descriptor(d, truncate=True)
    m = TpsaMap(d).exp_fgrad(field5).exp_fgrad(field3)
    result = DragtFinnFactorisation.from_map(m)
    assert (result.generators[3] - f3).norm() < 1e-11
    assert (result.generators[5] - f5).norm() < 1e-11
    assert (result.reconstruct() - m).norm() < 1e-11


def test_dragt_56d_longitudinal_completion():
    names = ('x', 'px', 'y', 'py', 'zeta', 'pzeta')
    d = Descriptor(var_names=names, order=3)
    x, px, y, py, zeta, pzeta = d.vars()
    f3 = pzeta * x*x + pzeta**3 / 3
    field = TpsaVectorField.from_generator(f3)
    m = TpsaMap(d).exp_fgrad(field)
    # Nonzero constant time-of-flight and linear momentum compaction.
    m = TpsaMap(d, zeta=zeta + 0.4 * pzeta + 0.1) << m
    result = DragtFinnFactorisation.from_map(m)
    assert (result.reconstruct() - m).norm() < 1e-11
    assert (result.generators[3] - f3.change_descriptor(result.generators[3].descriptor)).norm() < 1e-11
    assert result.offset[4] == pytest.approx(0.1)
    assert (result.reconstruct().pzeta - pzeta).norm() < 1e-11


def test_dragt_rejects_non_hamiltonian_field():
    d = Descriptor(var_names=('x', 'px'), order=3)
    x, px = d.vars()
    m = TpsaMap([x + x*x, px])
    with pytest.raises(ValueError, match='Non-Hamiltonian'):
        DragtFinnFactorisation.from_map(m)


def test_dragt_linear_normal_form_integration():
    d = Descriptor(var_names=('x', 'px', 'y', 'py'), order=3)
    x, px, y, py = d.vars()
    theta, phi = 0.7, 1.2
    m = TpsaMap([np.cos(theta)*x + np.sin(theta)*px,
                 -np.sin(theta)*x + np.cos(theta)*px,
                 np.cos(phi)*y + np.sin(phi)*py,
                 -np.sin(phi)*y + np.cos(phi)*py])
    linear = LinearNormalForm.from_map(m, method='4d', symplectify=False)
    result = linear.factorisation()
    assert (result.reconstruct() - linear.scaled_normalised_map).norm() < 1e-10
