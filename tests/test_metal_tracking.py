# SPDX-License-Identifier: Apache-2.0
import os

import numpy as np
import pytest
import xobjects as xo
import xtrack as xt
from xobjects.test_helpers import allow_kernel_compilation

pytestmark = pytest.mark.skipif(not hasattr(xo, 'ContextMetal'),
                                reason='Requires the Xobjects Metal prototype')


class _StrictCpu(xo.ContextCpu):
    # Request a rounding step after each operation, also on arm64.
    def build_kernels(self, *args, **kwargs):
        kwargs['extra_compile_args'] = tuple(kwargs.get('extra_compile_args', ())) + (
            '-fno-fast-math', '-ffp-contract=off')
        return super().build_kernels(*args, **kwargs)


def _line(ctx):
    line = xt.Line(elements=[
        xt.Drift(length=0.8),
        xt.Marker(),
        xt.LimitRect(min_x=-0.003, max_x=0.003),
        xt.SimpleThinQuadrupole(knl=[0., 0.015]),
        xt.Multipole(knl=[1e-5, -0.02, 0.3, -0.1], ksl=[-1e-6, 0., 0.1]),
        xt.Drift(length=0.5, model='exact'),
        xt.LimitEllipse(a=0.0025, b=0.003),
    ])
    line.build_tracker(_context=ctx, compile=False, use_prebuilt_kernels=False)
    return line


def _check_match(p, q):
    assert p._num_active_particles == q._num_active_particles
    assert p._num_lost_particles == q._num_lost_particles
    for name in ('time_s', 'time_s_error', 't_sim', 'reference_turns'):
        assert getattr(p, name) == getattr(q, name)
    # Unallocated slots share the same sentinel id. Retain their storage order.
    idx = np.argsort(p.particle_id, kind='stable')
    jdx = np.argsort(q.particle_id, kind='stable')
    for _, name in p.per_particle_vars:
        a = np.asarray(getattr(p, name))[idx]
        b = np.asarray(getattr(q, name))[jdx]
        np.testing.assert_array_equal(a.view('u1'), b.view('u1'), err_msg=name)


@allow_kernel_compilation
def test_metal_adapter_against_normal_tracker():
    # Always exercise the fused kernel, optionally also check native Metal.
    path = os.environ.get('XOBJECTS_VF64_PATH')
    ctx = xo.ContextMetal(omp_num_threads=2, gpu_fraction=0.35 if path else 0,
                          vf64_path=path, allow_cpu_fallback=False)
    cpu = _StrictCpu(omp_num_threads=2)
    ref = _line(cpu)
    line = _line(ctx)
    n = 1031
    rng = np.random.default_rng(42)
    p = xt.Particles(_context=cpu, p0c=7e12, _capacity=n + 7,
                     x=rng.normal(0., .002, n), px=rng.normal(0., .0004, n),
                     y=rng.normal(0., .001, n), py=rng.normal(0., .0003, n),
                     delta=rng.normal(0., .01, n))
    p._rng_s1[:] = np.arange(p._capacity, dtype=np.uint32) + 1
    p.x[1] = 2.
    p.cumulative_radiated_energy[:n] = 123.
    q = p.copy(_context=ctx)
    for turns in (3, 1):
        ref.track(p, num_turns=turns)
        line.track(q, num_turns=turns)
        assert ctx.last_execution['kernel'] == '_xtrack_metal_turns'
        if path:
            assert ctx.last_execution['verified']
        assert 0 < q._num_active_particles < n
        assert np.all(q.state[:q._num_active_particles] > 0)
        assert set(q.state[:n]) == {-1, 0, 1}
        _check_match(p, q)
        # Re-read strengths on the second call, including after losses.
        for ll in (ref, line):
            ll[3].knl[1] = -0.022


@allow_kernel_compilation
def test_metal_adapter_fallback():
    ctx = xo.ContextMetal(omp_num_threads=0, gpu_fraction=0,
                          allow_cpu_fallback=False)
    line = xt.Line(elements=[xt.Drift(length=1.), xt.LimitRect(shift_x=1e-3)])
    line.build_tracker(_context=ctx, compile=False, use_prebuilt_kernels=False)
    p = xt.Particles(_context=ctx, p0c=7e12, x=[0.1], px=[0.01])
    for kwargs in ({'ele_stop': 1}, {'backtrack': True},
                   {'turn_by_turn_monitor': True}, {}):
        with pytest.raises(NotImplementedError):
            line.track(p, **kwargs)
        assert ctx.last_execution['reason']
        assert p.at_turn[0] == 0
        assert p.x[0] == 0.1
    ctx.allow_cpu_fallback = True
    line.track(p)
    assert 'transformations' in ctx.last_execution['reason']
    assert p.at_turn[0] == 1
    assert p.x[0] == 0.1 + 0.01
