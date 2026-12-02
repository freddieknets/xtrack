# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #

import numpy as np
import pytest
import xdeps as xd
import xtrack as xt
from madng_tpsa import Descriptor, TpsaMap, TpsaTensor
from xtrack.normal_form import LinearNormalForm, ParametricTwissTable, get_one_turn_map
from xtrack.normal_form.longitudinal import MapLongitudinalIndices
from xtrack.normal_form.one_turn_map import get_fixed_point_residual_coefficients
from xtrack.normal_form.parametric_twiss_table import differentiate_delta
from xtrack.tpsa import COORDS
from xtrack.tpsa._knobs import KnobParameters


def _ring(method):
    """Asymmetric FODO, nonzero corrector, nonrelativistic reference.

    Quadrupole knob changes the tunes and beta functions; dipole knob
    changes the orbit. An RF cavity supplies longitudinal focusing in 6D.
    No LHC input files or external MAD-NG executable are needed.
    """
    env = xt.Environment()
    env['kqf'] = 0.28
    env['kqd'] = -0.26
    env['kick'] = 2.e-5
    components = []
    for i in range(4):
        components += [
            env.new(f'qf{i}', xt.Quadrupole, length=.5, k1='kqf'),
            env.new(f'd{i}a', xt.Drift, length=1.),
            env.new(f'qd{i}', xt.Quadrupole, length=.5, k1='kqd'),
            env.new(f'd{i}b', xt.Drift, length=1.),
        ]
        if i == 0:
            components.append(env.new('hk', xt.Multipole, knl=['kick']))
    if method == '6d':
        components.append(env.new('rf', xt.Cavity, voltage=1.e6,
                                  frequency=20.e6, lag=0.))
    line = env.new_line(components=components)
    line.particle_ref = xt.Particles(p0c=1.e9, mass0=xt.PROTON_MASS_EV)
    line.config.XTRACK_MULTIPOLE_NO_SYNRAD = True
    line.build_tracker()
    return line


def _knobs(line):
    desc = Descriptor(var_names=COORDS, order=3,
                      param_names=['kqf', 'kick'], param_order=1)
    knobs = KnobParameters(line, ['kqf', 'kick'], desc)
    knobs.apply()
    return desc, knobs


def _coordinates(particle):
    return np.array([float(np.asarray(getattr(particle, k)).reshape(-1)[0]) for k in COORDS])


def _fd(line, knob, h, function):
    nominal = float(line[knob])
    try:
        line[knob] = nominal+h
        high = np.asarray(function())
        line[knob] = nominal-h
        low = np.asarray(function())
        return (high-low)/(2*h)
    finally:
        line[knob] = nominal


def _assert_first_derivative(series, knob, reference, *, atol=1e-7, rtol=2e-4):
    actual = series.derivative(knob).const_part
    np.testing.assert_allclose(actual, reference, rtol=rtol, atol=atol)
    assert abs(reference) > 10*atol  # non-vacuous parameter response


@pytest.mark.parametrize('method', ['4d', '5d', '56d', '6d'])
@pytest.mark.parametrize('retrack', [False, True])
def test_one_turn_map_and_parametric_closed_orbit(method, retrack):
    line = _ring(method)
    native_method = '6d' if method == '6d' else '4d'
    co = line.find_closed_orbit(method=native_method)
    c0 = _coordinates(co)
    lidx = MapLongitudinalIndices.from_method(method)
    rank = lidx.rank
    particle = co.copy()
    line.track(particle)
    nominal = _coordinates(particle)

    # Compare an actual one-turn parameter response at *fixed* initial orbit.
    def fixed_initial_orbit():
        particle = co.copy()
        line.track(particle)
        return _coordinates(particle)

    response = _fd(line, 'kick', 1.e-7, fixed_initial_orbit)
    orbit_response = _fd(line, 'kick', 1.e-7,
                         lambda: _coordinates(line.find_closed_orbit(method=native_method)))
    desc, knobs = _knobs(line)
    try:
        result = get_one_turn_map(line, method=method, descriptor=desc,
                                  co_ref=co, co_tracking_iterations=1,
                                  retrack_around_parametric_co=retrack)
        np.testing.assert_allclose(result.tracked_map.const_part, nominal, atol=2.e-10, rtol=0.)
        np.testing.assert_allclose(result.orbit_6d.const_part, c0, atol=2.e-10, rtol=0.)
        _assert_first_derivative(result.tracked_map.x, 'kick', response[0])
        _assert_first_derivative(result.map.x, 'kick', response[0])
        _assert_first_derivative(result.orbit.x, 'kick', orbit_response[0])
        for mono, residual in get_fixed_point_residual_coefficients(result.centred_map, lidx).items():
            # At first order in the dipole knob, the full closed-orbit
            # residual must vanish, also when a retrack was requested.
            k = result.centred_map.descriptor.var_names + result.centred_map.descriptor.param_names
            if sum(mono) == 1 and mono[k.index('kick')]:
                np.testing.assert_allclose(residual, np.zeros(rank), atol=2.e-6, rtol=0.)
        assert np.max(np.abs(result.centring_residual[:rank])) < 2.e-9
        reconstructed = result.inverse_translation << (result.map << result.translation)
        np.testing.assert_allclose(reconstructed.evaluate_jacobian()[:rank, :rank],
                                   result.centred_map.evaluate_jacobian()[:rank, :rank],
                                   rtol=1.e-9, atol=1.e-9)
    finally:
        knobs.teardown()


def test_linear_normal_form_analytic_rotation_without_tracking():
    d = Descriptor(var_names=COORDS, order=3, param_names=['k'], param_order=1)
    k = d.param('k')
    coords = d.vars()
    q0 = np.array([.21, .31, .07])
    slopes = np.array([.02, -.03, .01])
    components = []
    for i, (q, slope) in enumerate(zip(q0, slopes)):
        angle = 2*np.pi*(q+slope*k)
        c, s = np.cos(angle), np.sin(angle)
        a, b = coords[2*i:2*i+2]
        components.extend([c*a+s*b, -s*a+c*b])
    m = TpsaMap(components)
    normal = LinearNormalForm.from_map(m, method='6d', symplectify=False,
                                        parameter_scales=None)
    assert normal.tracked_map is None
    np.testing.assert_allclose(normal.fractional_tunes.const_part, q0, atol=1.e-12)
    np.testing.assert_allclose(normal.tunes.partial_derivative('k').const_part, slopes, atol=1.e-10)
    np.testing.assert_allclose(normal.tunes_at_reference(q0+[62, 60, 0]).const_part,
                               q0+[62, 60, 0], atol=1.e-12)
    a, r = normal.A_matrix, normal.R_matrix
    for mono in [(0,)*7, (0, 0, 0, 0, 0, 0, 1)]:
        residual = (normal.Ainv_matrix @ normal.A_matrix).const_part if not any(mono) else (
            normal.Ainv_matrix @ normal.A_matrix).partial_derivative('k').const_part
        np.testing.assert_allclose(residual, np.eye(6) if not any(mono) else np.zeros((6, 6)),
                                   atol=1.e-10)
    actual = (normal.A << normal.R << normal.Ainv).evaluate_jacobian()
    np.testing.assert_allclose(actual, m.evaluate_jacobian(), atol=1.e-10)
    family = m.jacobian().substitute(0.)
    np.testing.assert_allclose((a @ r @ normal.Ainv_matrix).partial_derivative('k').const_part,
                               family.partial_derivative('k').const_part, atol=1.e-10)
    assert a.shape == r.shape == (6, 6)


@pytest.mark.parametrize('method', ['4d', '5d', '56d', '6d'])
def test_parametric_twiss_against_regular_twiss(method, monkeypatch):
    line = _ring(method)
    native_method = '6d' if method == '6d' else '4d'
    def numerical_twiss():
        return line.twiss(method=native_method, chrom=False, with_progress=False)
    reference = numerical_twiss()
    co = line.find_closed_orbit(method=native_method)
    point = 'qd1'
    d_beta = _fd(line, 'kqf', 1.e-6, lambda: numerical_twiss()['betx', point])
    d_tune = _fd(line, 'kqf', 1.e-6, lambda: numerical_twiss().qx)
    d_orbit = _fd(line, 'kick', 1.e-7, lambda: numerical_twiss()['x', point])
    if method != '6d':
        h = 1.e-5
        high = line.twiss(method='4d', delta0=h, chrom=False, with_progress=False)
        low = line.twiss(method='4d', delta0=-h, chrom=False, with_progress=False)
        dqx = (high.qx-low.qx)/(2*h)
        dx = (high['x', point]-low['x', point])/(2*h)
    desc, knobs = _knobs(line)
    try:
        normal = LinearNormalForm.from_line(line, method=method, descriptor=desc,
                                           co_ref=co, co_tracking_iterations=1,
                                           symplectify=False)
        # Global quantities must not trigger line.track().
        def forbidden(*args, **kwargs):
            raise AssertionError('Scalar tune access unexpectedly tracked')
        with monkeypatch.context() as mp:
            mp.setattr(type(line), 'track', forbidden)
            q = normal.fractional_tunes
            _assert_first_derivative(q[0], 'kqf', d_tune)
            np.testing.assert_allclose(q[0].const_part, reference.qx % 1., atol=2.e-6)
            if method != '6d':
                np.testing.assert_allclose(normal.dqx.const_part, dqx, atol=2.e-4, rtol=2.e-4)
        # Tiny buffer exercises multi-batch transport; sparse and dense
        # results must have identical phase winding, including at the end.
        tw = normal.twiss(with_progress=False, monitor_bytes=4096)
        subset = normal.twiss(at=[point], with_progress=False, monitor_bytes=4096)
        assert isinstance(tw, xd.Table)
        assert isinstance(tw, ParametricTwissTable)
        assert tw.W_matrix.shape[:1] == (len(tw),)
        assert tw.orbit.shape == (len(tw), 6)
        assert tw.qx.const_part == pytest.approx(reference.qx, abs=2.e-6)
        assert tw.qy.const_part == pytest.approx(reference.qy, abs=2.e-6)
        if method == '6d':
            assert tw.qs.const_part == pytest.approx(reference.qs, abs=2.e-6)
        # Selecting rows before calculating a lazy phase column must not
        # reset the phase origin, or calculate the optics at unselected rows.
        row = tw.rows[[point]]
        assert row.name[0] == point
        assert row.qx.const_part == pytest.approx(tw.qx.const_part)
        assert row['mux', point].const_part == pytest.approx(tw['mux', point].const_part)
        assert subset['mux', point].const_part == pytest.approx(tw['mux', point].const_part)
        assert subset['betx', point].const_part == pytest.approx(tw['betx', point].const_part)
        full_descriptor = normal.twiss(at=[point], with_progress=False, compact=False)
        np.testing.assert_allclose(full_descriptor['betx', point].derivative('kqf').const_part,
                                   subset['betx', point].derivative('kqf').const_part,
                                   atol=1.e-10, rtol=1.e-10)
        assert isinstance(tw.tensor('betx'), TpsaTensor)
        view = tw.rows[[point]].cols['s betx bety mux']
        assert isinstance(view, ParametricTwissTable)
        np.testing.assert_allclose(view.constant_part().betx, [reference['betx', point]], rtol=3.e-5)
        for column in ('x', 'px', 'y', 'py', 'betx', 'bety', 'alfx', 'alfy', 'mux', 'muy'):
            np.testing.assert_allclose(tw.tensor(column).const_part,
                                       reference.rows[tw.name][column], rtol=3.e-5, atol=2.e-7)
        _assert_first_derivative(tw['betx', point], 'kqf', d_beta, atol=1.e-5)
        _assert_first_derivative(tw['x', point], 'kick', d_orbit)
        _assert_first_derivative(tw.qx, 'kqf', d_tune)
        if method != '6d':
            np.testing.assert_allclose(tw['dx', point].const_part, dx, rtol=3.e-4, atol=2.e-6)
            np.testing.assert_allclose(tw.dqx.const_part, dqx, rtol=3.e-4, atol=2.e-4)
        # A coupled optical matrix uses row-first ordering and the diagonal
        # mode contributions coincide with the standard scalar Twiss columns.
        assert tw.beta_matrix.shape == (len(tw), tw.rank//2, tw.rank//2)
        np.testing.assert_allclose(tw.tensor('beta_matrix').const_part[:, 0, 0],
                                   tw.tensor('betx').const_part, atol=1.e-12)
    finally:
        knobs.teardown()


def test_delta_derivatives_at_nonzero_reference_momentum():
    d = Descriptor(var_names=COORDS, order=4)
    p = d.var('pzeta', .08)
    beta0 = .73
    f = p*p + 2*p
    # Use the exact inverse energy-momentum relation as an independent
    # finite-difference reference, deliberately far from beta0=1.
    delta0 = np.sqrt(1+2*.08+beta0**2*.08**2)-1
    def value(delta):
        pzeta = (2*delta+delta*delta)/(np.sqrt(1+beta0**2*(2*delta+delta*delta))+1)
        return pzeta*pzeta+2*pzeta
    h = 1.e-4
    first = (value(delta0+h)-value(delta0-h))/(2*h)
    second = (value(delta0+h)-2*value(delta0)+value(delta0-h))/h**2
    np.testing.assert_allclose(differentiate_delta(f, p, beta0).const_part, first, rtol=1.e-7)
    np.testing.assert_allclose(differentiate_delta(f, p, beta0, 2).const_part, second, rtol=2.e-6)
