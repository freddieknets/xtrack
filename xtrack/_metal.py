# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #
# SPDX-License-Identifier: Apache-2.0
"""Metal transport and dispatch. Element physics lives in elements_src/."""
from pathlib import Path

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


# Exact classes only. The field order also defines the generated C getters.
_FIELDS = {
    xt.Marker: (),
    xt.Drift: ('length',),
    xt.SimpleThinQuadrupole: ('knl',),
    xt.LimitRect: ('min_x', 'max_x', 'min_y', 'max_y'),
    xt.LimitEllipse: ('a_squ', 'b_squ', 'a_b_squ'),
    xt.Multipole: ('inv_factorial_order', 'knl', 'ksl'),
}
_IDS = {cls: i for i, cls in enumerate(_FIELDS)}


def _validate(el):
    kind = type(el)
    if kind not in _FIELDS:
        raise NotImplementedError(f'Unsupported element {kind.__name__}')
    if any(getattr(el, attr, 0.) != 0. for attr in _TRANSFORMS):
        raise NotImplementedError('Element transformations')
    if kind is xt.Drift and el._model not in (0, 1, 2):
        raise NotImplementedError(f'Drift model {el._model}')
    if kind is xt.Multipole and (
            el.isthick or el.length or el.hxl or el.radiation_flag
            or el.delta_taper or np.any(el.knl_rel) or np.any(el.ksl_rel)
            or not 0 <= el.order < min(len(el.knl), len(el.ksl))):
        raise NotImplementedError('Unsupported Multipole settings')


def check_line(ctx, line):
    # Fail before moving the elements or freezing the line, even with lazy JIT.
    if ctx.allow_cpu_fallback:
        return
    problems = []
    for name, el in zip(line.element_names, line._elements):
        try:
            _validate(el)
        except NotImplementedError as exc:
            problems.append(f'{name} ({type(el).__name__}): {exc}')
    if problems:
        raise NotImplementedError('ContextMetal cannot track ' + ', '.join(problems))


class _MetalLayout:
    """Cache offsets in the frozen tracker buffer, never the field values."""

    def __init__(self, tracker):
        ops = [0, tracker.num_elements, 0]
        offsets, models, transforms = [], [], []
        self.multipoles = []
        for j, el in enumerate(tracker._tracker_data_base.elements):
            _validate(el)
            kind = type(el)
            if el._buffer is not tracker._buffer:
                raise NotImplementedError('Elements outside the tracker buffer')
            obj = el._xobject
            ops.extend((_IDS[kind], 1 + len(offsets), 0))
            if kind is xt.Multipole:
                self.multipoles.append(j)
                continue
            for name in _FIELDS[kind]:
                if name == 'knl':
                    offsets.extend(obj.knl._get_offset(k) for k in range(2))
                else:
                    offsets.append(obj._get_offset(name))
            if kind is xt.Drift:
                models.append(obj._get_offset('model'))
            transforms.extend(obj._get_offset(field) for field in _TRANSFORMS
                              if hasattr(obj, field))

        self.template = np.array(ops, dtype=np.int64)
        self.drift_slots = np.flatnonzero(self.template[3::3] == _IDS[xt.Drift]) * 3 + 5
        self.fields = np.array(offsets, dtype=np.intp) // 8
        self.models = np.array(models, dtype=np.intp) // 8
        self.transforms = np.array(transforms, dtype=np.intp) // 8

    def read(self, tracker, turns):
        limit = tracker.config.get('XTRACK_GLOBAL_XY_LIMIT')
        if limit is False:
            limit = None
        force_exact = tracker.config.get('XTRACK_USE_EXACT_DRIFTS', False) is not False
        ops = self.template.copy()
        ops[0], ops[2] = turns, int(limit is not None)
        # The buffer can grow between calls. Its tail need not be 8-byte aligned.
        raw = tracker._buffer.buffer
        data = np.frombuffer(raw, dtype=np.float64, count=raw.nbytes // 8)
        if np.any(data[self.transforms]):
            raise NotImplementedError('Element transformations')
        models = data.view(np.int64)[self.models]
        if np.any((models < 0) | (models > 2)):
            raise NotImplementedError('Unsupported drift model')
        ops[self.drift_slots] = 2 if force_exact else models
        values = np.empty(1 + len(self.fields), dtype=np.float64)
        values[0] = 0. if limit is None else float(limit)
        values[1:] = data[self.fields]

        # Variable-length fields and order may change between calls.
        if self.multipoles:
            extra = []
            for j in self.multipoles:
                el = tracker._tracker_data_base.elements[j]
                _validate(el)
                order = int(el.order)
                knl, ksl = el.knl[:order+1], el.ksl[:order+1]
                if not (np.any(knl) or np.any(ksl)):
                    ops[3 + 3*j] = _IDS[xt.Marker]
                    continue
                ops[4 + 3*j] = len(values) + len(extra)
                ops[5 + 3*j] = order
                extra.append(el.inv_factorial_order)
                extra.extend(knl)
                extra.extend(ksl)
            values = np.concatenate((values, np.asarray(extra, dtype=np.float64)))
        return ops, values


def _encode(tracker, turns):
    if not hasattr(tracker, '_metal_layout'):
        tracker._metal_layout = _MetalLayout(tracker)
    return tracker._metal_layout.read(tracker, turns)


def _preamble():
    # Compile the very same *_track_local_particle routines as the CPU tracker.
    source = [
        '#define XTRACK_METAL_MAP',
        '#include "xtrack/headers/track.h"',
        'typedef struct { XO_GLOBAL const xt_real* data; xo_int extra; } XtMetalElement;',
        '#define DriftData_get_model(el) ((el).extra)',
        f'#define XT_METAL_DRIFT {_IDS[xt.Drift]}',
    ]
    cases = []
    headers = []
    for cls, fields in _FIELDS.items():
        name = cls.__name__
        headers.append(f'#include "xtrack/beam_elements/elements_src/{name.lower()}.h"')
        source.append(f'typedef XtMetalElement {name}Data;')
        cases.append(f'case {_IDS[cls]}: {name}_track_local_particle(el, p); break;')
        if cls is xt.Multipole:
            # Variable-length layout in _MetalLayout.read: inv_factorial,
            # then order + 1 normal and order + 1 skew coefficients.
            source.extend([
                '#define MultipoleData_get_order(el) ((el).extra)',
                '#define MultipoleData_get_inv_factorial_order(el) ((el).data[0])',
                '#define MultipoleData_getp1_knl(el, j) ((el).data + 1 + (j))',
                '#define MultipoleData_getp1_ksl(el, j) ((el).data + 2 + (el).extra + (j))',
            ])
            continue
        for index, field in enumerate(fields):
            getter = f'{name}Data_get_{field}'
            if field == 'knl':
                source.append(f'#define {getter}(el, j) ((el).data[{index} + (j)])')
            else:
                source.append(f'#define {getter}(el) ((el).data[{index}])')
    source.extend(headers)
    source.append('#define XT_METAL_CASES ' + ' '.join(cases))
    source.append('#include "xtrack/headers/metal/track_line.h"')
    return '\n'.join(source) + '\n'


def compile_kernel(ctx):
    name = '_xtrack_metal_turns'
    if name in ctx.kernels:
        return ctx.kernels[name]
    args = [xo.Arg(xo.Float64, name=k, pointer=True, const=k in _FLOAT_READ)
            for k in _FLOAT_WRITE + _FLOAT_READ]
    args += [xo.Arg(xo.Int64, name=k, pointer=True) for k in _INT_WRITE]
    args += [xo.Arg(xo.Int64, name='ops', pointer=True, const=True),
             xo.Arg(xo.Float64, name='values', pointer=True, const=True)]
    # Metal works on thread-local coordinates for a whole turn sequence.
    # CPU uses the same LocalParticle API over a block of NumPy arrays.
    fields = _FLOAT_WRITE + _FLOAT_READ + _INT_WRITE
    loads = '\n'.join(f'{"xo_int" if k in _INT_WRITE else "xo_real"} local_{k} = {k}[i];'
                      for k in fields)
    stores = '\n'.join(f'{k}[i] = local_{k};' for k in _FLOAT_WRITE + _INT_WRITE)
    local = ', '.join(f'&local_{k}' for k in fields)
    return ctx.add_metal_kernel(
        name, args=args, shared=('ops', 'values'), cpu_block_size=256,
        preamble=_preamble(), include_dirs=[Path(__file__).resolve().parents[1]],
        body=f"""
        #ifdef XO_CONTEXT_METAL
            {loads}
            LocalParticle part = {{0, 1, 0, 0, {local}}};
        #else
            LocalParticle part = {{i, xo_end, i, 0, {', '.join(fields)}}};
        #endif
            xt_track_block(&part, ops, values);
        #ifdef XO_CONTEXT_METAL
            {stores}
        #endif
        """)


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

    kernel = compile_kernel(ctx)
    arrays = {k: np.asarray(getattr(particles, k))[:n]
              for k in _FLOAT_WRITE + _FLOAT_READ + _INT_WRITE}
    kernel(**arrays, ops=ops, values=values)
    _compact(particles, n)
    return True
