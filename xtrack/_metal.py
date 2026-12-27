# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #
# SPDX-License-Identifier: Apache-2.0
"""Experimental whole-turn adapter for the optional Xobjects Metal context.

The map processes one particle across the entire lattice. Its CPU and Metal
variants share the same body. Keep operation order in sync with track_drift.h,
simplethinquadrupole.h, track_magnet_kick.h, and the aperture headers.
"""
import numpy as np
import xobjects as xo
import xtrack as xt


_FLOAT_WRITE = ('x', 'px', 'y', 'py', 's', 'zeta', 'cumulative_radiated_energy')
_FLOAT_READ = ('delta', 'rvv', 'rpp', 'chi')
_INT_WRITE = ('state', 'at_element', 'at_turn')
_CONFIG = {'XTRACK_MULTIPOLE_NO_SYNRAD', 'XFIELDS_BB3D_NO_BEAMSTR',
           'XFIELDS_BB3D_NO_BHABHA', 'XTRACK_GLOBAL_XY_LIMIT',
           'XTRACK_USE_EXACT_DRIFTS', 'XT_OMP_CHUNKS_PER_THREAD'}
_TRANSFORMS = ('shift_x', 'shift_y', 'shift_s', 'rot_s_rad', 'rot_x_rad',
               'rot_y_rad', 'rot_s_rad_no_frame')


def _encode(tracker, turns):
    # Re-read strengths on each call, including after updates from expressions.
    config = tracker.config
    limit = config.get('XTRACK_GLOBAL_XY_LIMIT')
    if limit is False:
        limit = None
    force_exact = config.get('XTRACK_USE_EXACT_DRIFTS', False) is not False
    ops = [turns, tracker.num_elements, int(limit is not None)]
    values = [0. if limit is None else float(limit)]
    for el in tracker._tracker_data_base.elements:
        kind = type(el)
        if kind not in (xt.Marker, xt.Drift, xt.SimpleThinQuadrupole,
                        xt.Multipole, xt.LimitRect, xt.LimitEllipse):
            raise NotImplementedError(f'Unsupported element {kind.__name__}')
        if any(getattr(el, attr, 0.) != 0. for attr in _TRANSFORMS):
            raise NotImplementedError('Element transformations')
        pos = len(values)
        order = 0
        if kind is xt.Marker:
            op = 0
        elif kind is xt.Drift:
            if el.model not in ('adaptive', 'expanded', 'exact'):
                raise NotImplementedError(f'Drift model {el.model}')
            op = 2 if force_exact or el.model == 'exact' else 1
            values.append(el.length)
        elif kind is xt.SimpleThinQuadrupole:
            op = 3
            values.append(el.knl[1])
        elif kind is xt.LimitRect:
            op = 4
            values.extend((el.min_x, el.max_x, el.min_y, el.max_y))
        elif kind is xt.LimitEllipse:
            op = 5
            values.extend((el.a_squ, el.b_squ, el.a_b_squ))
        elif kind is xt.Multipole:
            order = int(el.order)
            knl, ksl = el.knl, el.ksl
            if (el.isthick or el.length or el.hxl or el.radiation_flag
                    or el.delta_taper or np.any(el.knl_rel) or np.any(el.ksl_rel)
                    or order < 0 or order >= min(len(knl), len(ksl))):
                raise NotImplementedError('Unsupported Multipole settings')
            op = 6 if np.any(knl[:order+1]) or np.any(ksl[:order+1]) else 0
            inv = float(el.inv_factorial_order)
            for j in range(order, -1, -1):
                values.extend((knl[j], ksl[j], inv))
                inv *= j
        ops.extend((op, pos, order))
    return np.asarray(ops, dtype=np.int64), np.asarray(values, dtype=np.float64)


_BODY = r"""
    xo_real xx = x[i], yy = y[i], u = px[i], v = py[i];
    xo_real ss = s[i], zz = zeta[i], energy = cumulative_radiated_energy[i];
    xo_int st = state[i], ae = at_element[i], at = at_turn[i];
    const xo_real inv_rvv = XO_DIV(XO_ONE, rvv[i]);
    const xo_real d = XO_ADD(XO_ONE, delta[i]);
    const xo_real q = chi[i], rp = rpp[i];
    const xo_real lim = values[0];
    for (xo_int t = 0; t < ops[0] && st > 0; ++t) {
        for (xo_int j = 0; j < ops[1]; ++j) {
            const xo_int op = ops[3 + 3*j];
            xo_int k = ops[4 + 3*j];
            if (op == 1 || op == 2) {
                const xo_real len = values[k];
                xo_real xp, yp, dz;
                if (op == 1) {
                    xp = XO_MUL(u, rp);
                    yp = XO_MUL(v, rp);
                    const xo_real r2 = XO_ADD(XO_MUL(xp, xp), XO_MUL(yp, yp));
                    dz = XO_SUB(XO_ONE, XO_MUL(inv_rvv, XO_ADD(
                                XO_ONE, XO_DIV(r2, XO_TWO))));
                    zz = XO_ADD(zz, XO_MUL(len, dz));
                } else {
                    const xo_real pz2 = XO_SUB(XO_SUB(XO_MUL(d, d),
                                               XO_MUL(u, u)), XO_MUL(v, v));
                    const xo_real inv = XO_DIV(XO_ONE, XO_SQRT(pz2));
                    xp = XO_MUL(u, inv);
                    yp = XO_MUL(v, inv);
                    dz = XO_SUB(XO_ONE, XO_MUL(XO_MUL(inv_rvv, d), inv));
                    zz = XO_ADD(zz, XO_MUL(dz, len));
                }
                xx = XO_ADD(xx, XO_MUL(xp, len));
                yy = XO_ADD(yy, XO_MUL(yp, len));
                ss = XO_ADD(ss, len);
                if (ops[2] && !(XO_LE(XO_NEG(lim), xx) && XO_LE(xx, lim)
                             && XO_LE(XO_NEG(lim), yy) && XO_LE(yy, lim))) st = -1;
            } else if (op == 3) {
                u = XO_ADD(u, XO_MUL(XO_MUL(XO_NEG(q), values[k]), xx));
                v = XO_ADD(v, XO_MUL(XO_MUL(q, values[k]), yy));
            } else if (op == 4) {
                if (!(XO_LE(values[k], xx) && XO_LE(xx, values[k+1])
                   && XO_LE(values[k+2], yy) && XO_LE(yy, values[k+3]))) st = 0;
            } else if (op == 5) {
                const xo_real a = XO_MUL(XO_MUL(xx, xx), values[k+1]);
                const xo_real b = XO_MUL(XO_MUL(yy, yy), values[k]);
                if (!XO_LE(XO_ADD(a, b), values[k+2])) st = 0;
            } else if (op == 6) {
                xo_real re = XO_MUL(XO_MUL(q, values[k]), values[k+2]);
                xo_real im = XO_MUL(XO_MUL(q, values[k+1]), values[k+2]);
                for (xo_int h = ops[5 + 3*j]; h > 0; --h) {
                    const xo_real zr = XO_SUB(XO_MUL(re, xx), XO_MUL(im, yy));
                    const xo_real zi = XO_ADD(XO_MUL(re, yy), XO_MUL(im, xx));
                    k += 3;
                    re = XO_ADD(XO_MUL(XO_MUL(q, values[k]), values[k+2]), zr);
                    im = XO_ADD(XO_MUL(XO_MUL(q, values[k+1]), values[k+2]), zi);
                }
                u = XO_ADD(u, XO_NEG(re));
                v = XO_ADD(v, im);
            }
            if (st <= 0) break;
            ++ae;
        }
        if (st > 0) {
            ++at;
            ae = 0;
            ss = XO_ZERO;
            energy = XO_ZERO;
            zz = XO_ADD(zz, XO_ZERO);
        }
    }
    x[i] = xx; y[i] = yy; px[i] = u; py[i] = v;
    s[i] = ss; zeta[i] = zz; cumulative_radiated_energy[i] = energy;
    state[i] = st; at_element[i] = ae; at_turn[i] = at;
"""


def _compact(particles, n):
    # Match LocalParticle_exchange, including the per-particle RNG words.
    state = particles.state[:n]
    live = np.count_nonzero(state > 0)
    if live == n:
        return
    left = np.flatnonzero(state[:live] <= 0)
    right = live + np.flatnonzero(state[live:] > 0)[::-1]
    for _, name in particles.per_particle_vars:
        field = np.asarray(getattr(particles, name))
        field[left], field[right] = field[right], field[left]
    particles._num_active_particles = live
    particles._num_lost_particles += n - live


def try_track(tracker, particles, *, turns, full_turns, monitor, track_flags):
    ctx = tracker._context
    try:
        if not full_turns or not tracker.reset_s_at_end_turn:
            raise NotImplementedError('Only complete turns with s reset')
        if monitor or track_flags:
            raise NotImplementedError('Monitor or non-default track flags')
        if (tracker.extra_headers or set(tracker.config) - _CONFIG
                or not tracker.config.get('XTRACK_MULTIPOLE_NO_SYNRAD')
                or tracker.line._needs_rng or tracker.iscollective
                or tracker.line.enable_time_dependent_vars):
            raise NotImplementedError('Unsupported tracker configuration')
        if (type(particles) is not xt.Particles or particles._context is not ctx
                or particles.lost_particles_are_hidden):
            raise NotImplementedError('Particle type, context, or hidden losses')
        n = int(particles._num_active_particles)
        if np.any(particles.state[:n] <= 0) or np.any(particles.state[n:] > 0):
            raise NotImplementedError('Particles need reorganisation')
        ops, values = _encode(tracker, turns)
    except NotImplementedError as exc:
        ctx.record_cpu_fallback(str(exc))
        return False

    name = '_xtrack_metal_turns'
    if name not in ctx.kernels:
        args = [xo.Arg(xo.Float64, name=k, pointer=True, const=k in _FLOAT_READ)
                for k in _FLOAT_WRITE + _FLOAT_READ]
        args += [xo.Arg(xo.Int64, name=k, pointer=True) for k in _INT_WRITE]
        args += [xo.Arg(xo.Int64, name='ops', pointer=True, const=True),
                 xo.Arg(xo.Float64, name='values', pointer=True, const=True)]
        ctx.add_metal_kernel(name, args=args, body=_BODY, shared=('ops', 'values'))
    arrays = {k: np.asarray(getattr(particles, k))[:n]
              for k in _FLOAT_WRITE + _FLOAT_READ + _INT_WRITE}
    ctx.kernels[name](**arrays, ops=ops, values=values)
    _compact(particles, n)
    return True
