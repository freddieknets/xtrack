# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #

from __future__ import annotations

from itertools import product
import re

import numpy as np
import xdeps as xd
from madng_tpsa import Descriptor, Tpsa, TpsaTensor, lib

from ..tpsa import COORDS
from ..progress_indicator import progress


def _tensor(values):
    """Object arrays are the table storage, tensors are the algebra interface."""
    return TpsaTensor(list(values.flat), shape=values.shape)


def _array(value):
    if isinstance(value, TpsaTensor):
        out = np.empty(value.shape, dtype=object)
        for i, t in enumerate(value.flat):
            out.flat[i] = t
        return out
    return value


def _constant_part(value):
    if isinstance(value, Tpsa):
        return value.const_part
    if isinstance(value, TpsaTensor):
        return value.const_part
    if isinstance(value, np.ndarray) and value.dtype == object and value.size:
        if isinstance(value.flat[0], Tpsa):
            return np.fromiter((t.const_part for t in value.flat),
                               dtype=float, count=value.size).reshape(value.shape)
    return value


def _phase(a, b):
    """Local analytic lift of arg(a + i*b), in radians."""
    a0, b0 = float(a.const_part), float(b.const_part)
    scale = np.hypot(a0, b0)
    if not np.isfinite(scale) or scale == 0.:
        raise ValueError('Vanishing mode projection')
    c, s = a0 / scale, b0 / scale
    phase = np.arctan((b*c - a*s) / (a*c + b*s))
    phase.const_part = np.arctan2(b0, a0)
    return phase


def fractional_tunes(rotation):
    """One-turn rotation eigenphases, nominal values in [0, 1)."""
    tunes = []
    for i in range(0, rotation.shape[0], 2):
        q = _phase(rotation[i, i], rotation[i, i+1]) / (2*np.pi)
        q.const_part = q.const_part % 1.
        tunes.append(q)
    return TpsaTensor(tunes)


def differentiate_delta(value, pzeta, beta0, order=1):
    """Physical delta derivative at fixed external knobs, in a coasting family."""
    if not isinstance(order, (int, np.integer)) or order < 0:
        raise ValueError('order must be a non-negative integer')
    d = pzeta.descriptor
    if 'pzeta' not in d.var_names + d.param_names:
        raise ValueError('No independent momentum argument')
    b2 = beta0**2
    rvv = np.sqrt(1 + 2*pzeta + b2*pzeta**2) / (1 + b2*pzeta)
    result = value
    for _ in range(order):
        derivative = (result.partial_derivative('pzeta')
                      if isinstance(result, TpsaTensor) else result.derivative('pzeta'))
        result = derivative * rvv
    return result


def optics_descriptor(descriptor, rank):
    """An algebra for optics, not phase-space maps.

    Keep the conserved momentum as a variable if it was one, and keep the
    external knobs as parameters. MAD-NG requires a variable descriptor;
    otherwise use one inert variable of maximum order one. No returned
    optical series depends on that variable.
    """
    names = descriptor.var_names + descriptor.param_names
    limits = dict(zip(names, descriptor.max_orders, strict=True))
    var_names = ('pzeta',) if rank == 4 and 'pzeta' in descriptor.var_names else ('_optics',)
    if var_names[0] in descriptor.param_names:
        raise ValueError('Reserved optics descriptor name conflicts with a knob; use compact=False')
    var_caps = (limits['pzeta'],) if var_names == ('pzeta',) else (1,)
    param_caps = tuple(limits[name] for name in descriptor.param_names)
    order = min(descriptor.order, sum(var_caps)+min(descriptor.param_order, sum(param_caps)))
    return Descriptor(var_names=var_names, order=order,
                      param_names=descriptor.param_names,
                      param_order=descriptor.param_order,
                      max_orders=var_caps+param_caps)


def _project_tunes(tunes, descriptor):
    if tunes.descriptor is descriptor:
        return tunes.copy()
    src_names = tunes.descriptor.var_names + tunes.descriptor.param_names
    dst_names = descriptor.var_names + descriptor.param_names
    output = []
    for tune in tunes.flat:
        value = descriptor.zero()
        for mono, coeff in tune.monomial_coeffs(tol=0.).items():
            if any(power and name not in dst_names for name, power in zip(src_names, mono)):
                raise ValueError('Expected a tune family without oscillatory amplitudes')
            target = tuple(mono[src_names.index(name)] if name in src_names else 0
                           for name in dst_names)
            if not descriptor.is_valid_monomial(target):
                raise ValueError(f'Cannot represent tune monomial {target}')
            value.set(target, coeff)
        output.append(value)
    return TpsaTensor(output)


def _family_monomials(src, dst, rank, keep_momentum):
    """Plan the extraction once; never enumerate nonlinear amplitude terms.

    Return (output coordinate, source monomial, Jacobian column or -1,
    destination monomial). Include the physical six-coordinate orbit even
    for reduced longitudinal modes. Only W is reduced to oscillatory rank.
    """
    active = ([5] if rank == 4 and keep_momentum else []) + list(range(6, src.monomial_length))
    src_names = src.var_names + src.param_names
    dst_names = dst.var_names + dst.param_names
    index_map = [src_names.index(name) if name in src_names else None for name in dst_names]
    max_orders = src.max_orders
    # Generate only bounded total-degree parameter monomials, including the
    # conserved momentum when applicable. Descriptor validity is authoritative.
    def enumerate_powers(j, remaining, mono):
        if j == len(active):
            yield tuple(mono)
            return
        k = active[j]
        for power in range(min(max_orders[k], remaining) + 1):
            mono[k] = power
            yield from enumerate_powers(j+1, remaining-power, mono)
        mono[k] = 0

    families = []
    for base in enumerate_powers(0, src.order, [0]*src.monomial_length):
        target = tuple(base[j] if j is not None else 0 for j in index_map)
        if src.is_valid_monomial(base):
            families.append((base, -1, target))
        for j in range(rank):
            mono = list(base)
            mono[j] = 1
            if src.is_valid_monomial(mono):
                families.append((tuple(mono), j, target))
    return [(i, mono, j, target) for i in range(6)
            for mono, j, target in families if j == -1 or i < rank]


def _read_family(values, plan, target_indices, descriptor, rank):
    orbit = [descriptor.zero() for _ in COORDS]
    w = np.empty((rank, rank), dtype=object)
    for i in range(rank):
        for j in range(rank):
            w[i, j] = descriptor.zero()
    for slot in np.flatnonzero(values):
        i, _, j, target = plan[slot]
        index = target_indices[slot]
        if index < 0:
            raise ValueError(f"Destination descriptor cannot represent monomial {target}")
        series = orbit[i] if j == -1 else w[i, j]
        lib.mad_tpsa_seti(series.ptr, int(index), 0., float(values[slot]))
    return orbit, w


def transport_families(line, particle, names, save_indices, lidx, descriptor,
                       *, momentum_as_parameter=False, with_progress=True,
                       monitor_bytes=64*1024**2):
    """One native track per bounded batch, recording orbit and linear jets.

    Intermediate nominal phase information is retained even when the caller
    requests sparse rows. Sparse requests use a tiny projection-only monitor
    between requested locations. The final state is not a monitor entrance.
    """
    if monitor_bytes <= 0:
        raise ValueError('monitor_bytes must be positive')
    rank = lidx.rank
    src = particle.descriptor
    keep = lidx.method in ('5d', '56d') or momentum_as_parameter
    plan = _family_monomials(src, descriptor, rank, keep)
    request = {name: [mono for i, mono, _, _ in plan if i == ic]
               for ic, name in enumerate(COORDS)}
    zero = (0,)*descriptor.monomial_length
    lookup = {(i, j, target): slot for slot, (i, _, j, target) in enumerate(plan)}
    slots = np.array([[lookup[i, i, zero], lookup[i, i+1, zero]]
                      for i in range(0, rank, 2)])
    nominal_request = {COORDS[i]: [plan[slot][1] for slot in pair]
                       for i, pair in zip(range(0, rank, 2), slots)}
    native_indices = src.monomial_index([mono for _, mono, _, _ in plan])
    targets = list(dict.fromkeys(target for _, _, _, target in plan))
    valid = [target for target in targets if descriptor.is_valid_monomial(target)]
    target_map = dict(zip(valid, descriptor.monomial_index(valid), strict=True))
    target_indices = np.array([target_map.get(target, -1) for _, _, _, target in plan])

    def read_particle():
        components = particle.components
        return np.fromiter((lib.mad_tpsa_geti(components[i].ptr, int(k))
                            for (i, _, _, _), k in zip(plan, native_indices, strict=True)),
                           dtype=float, count=len(plan))

    n = len(names)-1
    saved = set(save_indices)
    families, phases, betas = {}, {}, {}
    nominal = np.zeros(rank//2)
    previous = None

    def accumulate(projection):
        nonlocal previous, nominal
        if np.any(~np.isfinite(projection)) or np.any(np.abs(projection) == 0.):
            raise ValueError('Vanishing or non-finite mode projection')
        if previous is not None:
            nominal += np.angle(projection * previous.conj())
        previous = projection

    def save(i, values, beta0):
        families[i] = _read_family(values, plan, target_indices, descriptor, rank)
        phases[i] = nominal.copy()
        betas[i] = float(beta0)

    sparse = len(saved) * 4 < len(names)
    # Budget only the dominant coefficient buffer; the monitor also stores
    # a small numerical-coordinate buffer. A single row is the minimum.
    per_row = 8*((rank if sparse else len(plan)) + 9)
    batch = max(1, monitor_bytes//per_row)
    boundaries = set(range(0, n, batch)) | {n}
    if sparse:
        boundaries |= saved
    boundaries = sorted(boundaries)
    batches = list(zip(boundaries[:-1], boundaries[1:]))
    iterator = (progress(batches, desc='Transporting linear optics', total=len(batches))
                if with_progress else batches)
    for start, stop in iterator:
        # For a sparse observation, the live map at a batch boundary is the
        # same entrance map the monitor is about to record.
        entrance_values = read_particle() if sparse and start in saved else None
        entrance_beta = float(particle.beta0)
        line.track(particle, ele_start=start, ele_stop=stop,
                   multi_element_monitor_at=names[start:stop],
                   monitor_monomials=nominal_request if sparse else request)
        monitor = line.tracker.record_multi_element_last_track
        coefficients = np.asarray(monitor.coefficients)[0]
        # Monitor slots are ordered by input request; the names were passed in
        # lattice order. Avoid a Python call per coordinate or coefficient.
        if list(monitor.obs_names) != names[start:stop]:
            raise RuntimeError('Unexpected monitor location order')
        if sparse:
            p = coefficients.reshape(-1, rank//2, 2)
        else:
            p = coefficients[:, slots]
        projections = p[..., 0] + 1j*p[..., 1]
        beta0 = None if sparse else np.asarray(monitor.get('beta0'))[0, 0]
        for local, projection in enumerate(projections):
            i = start + local
            accumulate(projection)
            if i in saved:
                if sparse:
                    assert local == 0 and entrance_values is not None
                    save(i, entrance_values, entrance_beta)
                else:
                    save(i, coefficients[local], beta0[local])
        # The next batch replaces the monitor; do not hold its buffers.
        del coefficients, monitor, p, projections, beta0
        line.tracker.record_multi_element_last_track = None
    final_values = read_particle()
    p = final_values[slots]
    accumulate(p[:, 0] + 1j*p[:, 1])
    if n in saved:
        save(n, final_values, particle.beta0)
    return families, phases, betas


class ParametricTwissTable(xd.Table):
    """A row-first optical table with TPSAs in object-array columns.

    ``tensor(name)`` exposes a TPSA tensor for algebra. Row and column
    selections follow xdeps.Table; scalar TPSAs are shared, just as when
    indexing a TpsaTensor. Optical columns are computed on demand and cached.
    Treat the table as a snapshot; do not mutate its constituent TPSAs in
    place after derived columns have been calculated. Global quantities are
    metadata, not rows, and survive row and column selections.
    """

    @classmethod
    def from_families(cls, names, s, families, phases, betas, *, at_indices,
                      method, tunes, pzeta0):
        ii = list(at_indices)
        w0 = families[0][1]
        rank = w0.shape[0]
        reference = [_phase(w0[j, j], w0[j, j+1]) for j in range(0, rank, 2)]
        orbit = np.empty((len(ii), 6), dtype=object)
        w = np.empty((len(ii), rank, rank), dtype=object)
        for row, i in enumerate(ii):
            orbit[row], w[row] = families[i]
        tunes = _project_tunes(tunes, w0[0, 0].descriptor)
        full = tunes.copy()
        end = phases[max(phases)]/(2*np.pi)
        full.const_part = full.const_part + np.rint(end-full.const_part)
        data = dict(name=np.asarray([names[i] for i in ii]), s=np.asarray(s)[ii],
                    orbit=orbit, W_matrix=w, beta0=np.array([betas[i] for i in ii]),
                    _nominal_phase=np.array([phases[i] for i in ii])/(2*np.pi))
        for j, name in enumerate(COORDS):
            data[name] = orbit[:, j]
        columns = list(data)
        data.update(method=method, rank=rank, descriptor=w0[0, 0].descriptor,
                    pzeta0=float(pzeta0), tunes=full, fractional_tunes=tunes,
                    qx=full[0], qy=full[1],
                    qs=abs(full[2]) if rank == 6 else 0.,
                    _phase_reference=tuple(reference), _reference_beta0=betas[0])
        return cls(data, col_names=columns)

    @property
    def has_momentum_family(self):
        return self.rank == 4 and 'pzeta' in (self.descriptor.var_names + self.descriptor.param_names)

    def tensor(self, name):
        value = self[name]
        return value if isinstance(value, TpsaTensor) else _tensor(value)

    def constant_part(self, columns=None):
        """Numerical table; materialise requested optical columns, if any."""
        table = self if columns is None else self.cols[columns]
        data = {key: _constant_part(value) for key, value in table._data.items()
                if key in table._col_names or not key.startswith("_")}
        data.pop("descriptor", None)
        return xd.Table(data, col_names=table._col_names.copy(), index=table._index)

    def select(self, at):
        return self.rows[at]

    def _global_derivative(self, order):
        if not self.has_momentum_family:
            raise ValueError('Chromaticity requires a coasting momentum family')
        d = self.descriptor
        p = d.param('pzeta') if 'pzeta' in d.param_names else d.var('pzeta')
        return differentiate_delta(self.tunes, p+self.pzeta0, self._reference_beta0, order)

    def chromaticity_order(self, order):
        return self._global_derivative(order)

    def _derivative(self, name, order=1):
        if not self.has_momentum_family:
            raise ValueError('Momentum derivative requires a coasting momentum family')
        values = self[name]
        out = np.empty(values.shape, dtype=object)
        for i in range(len(self)):
            # Use local physical momentum. In a valid coasting map it is
            # c0[5] + the independent momentum argument, at every location.
            p = self.pzeta[i]
            for j in np.ndindex(values.shape[1:]):
                key = (i,) + j
                out[key] = differentiate_delta(values[key], p, self.beta0[i], order)
        return out

    def _optical(self, kind, plane, mode):
        w = self.W_matrix
        x, p, u, v = 2*plane, 2*plane+1, 2*mode, 2*mode+1
        out = np.empty(len(self), dtype=object)
        for i in range(len(self)):
            a, b, c, d = w[i, x, u], w[i, x, v], w[i, p, u], w[i, p, v]
            if kind == 'bet':
                out[i] = a*a+b*b
            elif kind == 'alf':
                out[i] = -(a*c+b*d)
            else:
                out[i] = c*c+d*d
        return out

    def _phase_column(self, mode):
        w = self.W_matrix
        out = np.empty(len(self), dtype=object)
        j = 2*mode
        ref = self._phase_reference[mode]
        for i in range(len(self)):
            angle = (_phase(w[i, j, j], w[i, j, j+1])-ref)/(2*np.pi)
            angle.const_part = self._nominal_phase[i, mode]
            out[i] = angle
        return out

    def _dispersion_column(self, coordinate, order=1):
        if self.has_momentum_family:
            return self._derivative(COORDS[coordinate], order)
        if self.rank != 6 or order != 1:
            raise ValueError('Requested dispersion requires an independent momentum family')
        w = self.W_matrix
        out = np.empty(len(self), dtype=object)
        for i in range(len(self)):
            a, b, c, d = w[i, 4, 4], w[i, 4, 5], w[i, 5, 4], w[i, 5, 5]
            det = a*d-b*c
            if abs(det.const_part) < 1e-14:
                raise ValueError(f'Singular longitudinal projection at {self.name[i]!r}')
            p = self.pzeta[i]
            b2 = self.beta0[i]**2
            rvv = np.sqrt(1+2*p+b2*p*p)/(1+b2*p)
            out[i] = rvv*(w[i, coordinate, 5]*a-w[i, coordinate, 4]*b)/det
        return out

    def dispersion_order(self, order):
        return _tensor(np.column_stack([self._dispersion_column(i, order) for i in range(4)]))

    def beam_covariance(self, emittances):
        if len(emittances) != self.rank//2:
            raise ValueError('One geometric canonical emittance per mode is required')
        w = self.W_matrix
        result = np.empty(w.shape, dtype=object)
        for i, j, k in np.ndindex(w.shape):
            result[i, j, k] = sum(e*(w[i, j, 2*m]*w[i, k, 2*m]
                                      +w[i, j, 2*m+1]*w[i, k, 2*m+1])
                                  for m, e in enumerate(emittances))
        return _tensor(result)

    def _derive(self, key):
        """Return (value, is_column). No computation for unknown names."""
        modes = self.rank//2
        optical = re.fullmatch(r'(bet|alf|gam)([xys])([123])?', key)
        if optical:
            kind, plane, mode = optical.groups()
            i = 'xys'.index(plane)
            j = i if mode is None else int(mode)-1
            if max(i, j) >= modes:
                raise KeyError(key)
            matrix = {'bet': 'beta_matrix', 'alf': 'alpha_matrix', 'gam': 'gamma_matrix'}[kind]
            if matrix in self._data:
                return self._data[matrix][:, i, j], True
            alias = kind+plane+str(j+1) if mode is None else kind+plane
            if i == j and alias in self._data:
                return self._data[alias], True
            return self._optical(kind, i, j), True
        if key in ('beta_matrix', 'alpha_matrix', 'gamma_matrix'):
            out = np.empty((len(self), modes, modes), dtype=object)
            for i, j in np.ndindex(modes, modes):
                prefix = {'alpha_matrix': 'alf', 'beta_matrix': 'bet',
                          'gamma_matrix': 'gam'}[key]
                out[:, i, j] = self[prefix+'xys'[i]+str(j+1)]
            return out, True
        if key in ('mux', 'muy', 'muzeta'):
            j = ('mux', 'muy', 'muzeta').index(key)
            if j >= modes:
                # Match numerical 4D Twiss's zero longitudinal phase.
                out = np.empty(len(self), dtype=object)
                for i in range(len(self)):
                    out[i] = self.descriptor.zero()
                return out, True
            if 'phase_advance' in self._data:
                return self._data['phase_advance'][:, j], True
            return self._phase_column(j), True
        if key == 'phase_advance':
            return np.column_stack([self[k] for k in ('mux', 'muy', 'muzeta')[:modes]]), True
        if key in ('phase_matrix', 'A_matrix'):
            w = self.W_matrix
            rot = np.empty(w.shape, dtype=object)
            for i in range(len(self)):
                for j, k in np.ndindex((self.rank, self.rank)):
                    rot[i, j, k] = self.descriptor.zero()
                for m in range(modes):
                    j = 2*m
                    angle = 2*np.pi*self.phase_advance[i, m]
                    c, s = np.cos(angle), np.sin(angle)
                    rot[i, j, j], rot[i, j, j+1] = c, s
                    rot[i, j+1, j], rot[i, j+1, j+1] = -s, c
            if key == 'phase_matrix':
                return rot, True
            out = np.empty(w.shape, dtype=object)
            for i in range(len(self)):
                for j in range(0, self.rank, 2):
                    c, s = rot[i, j, j], rot[i, j, j+1]
                    for k in range(self.rank):
                        a, b = w[i, k, j], w[i, k, j+1]
                        out[i, k, j], out[i, k, j+1] = a*c+b*s, -a*s+b*c
            return out, True
        if key in ('delta', 'ptau'):
            out = np.empty(len(self), dtype=object)
            for i, p in enumerate(self.pzeta):
                b = self.beta0[i]
                # Rationalised sqrt(1 + 2*p + b**2*p**2) - 1.
                a = p*(2+b*b*p)
                out[i] = b*p if key == 'ptau' else a/(np.sqrt(1+a)+1)
            return out, True
        if key in ('chromaticity', 'chromaticity2', 'dqx', 'dqy', 'ddqx', 'ddqy'):
            order = 2 if key == 'chromaticity2' or key.startswith('dd') else 1
            if key.startswith('chromaticity'):
                return self._global_derivative(order), False
            return self['chromaticity' if order == 1 else 'chromaticity2'][int(key.endswith('y'))], False
        if key in ('dispersion', 'dispersion2'):
            prefix = 'dd' if key.endswith('2') else 'd'
            return np.column_stack([self[prefix+c] for c in COORDS[:4]]), True
        if key in [prefix+c for prefix in ('d', 'dd') for c in COORDS[:4]]:
            order = 2 if key.startswith('dd') else 1
            return self._dispersion_column(COORDS.index(key[order:]), order), True
        if key == 'dzeta':
            return self._derivative('zeta'), True
        if key in ('dmux', 'dmuy', 'dbetx', 'dbety', 'dalfx', 'dalfy'):
            return self._derivative(key[1:]), True
        if key.startswith('chromatic_') and key[10:] in ('beta_matrix', 'alpha_matrix', 'gamma_matrix'):
            return self._derivative(key[10:]), True
        match = re.fullmatch(r'([abw])([xy])_chrom(_squared)?', key)
        if match:
            kind, plane, squared = match.groups()
            if kind == 'b':
                return _array(self.tensor('dbet'+plane)/self.tensor('bet'+plane)), True
            if kind == 'a':
                return _array(self.tensor('dalf'+plane)-self.tensor('alf'+plane)*self.tensor('b'+plane+'_chrom')), True
            if squared:
                return _array(self.tensor('a'+plane+'_chrom')**2+self.tensor('b'+plane+'_chrom')**2), True
            value = self.tensor('w'+plane+'_chrom_squared')
            return _array(TpsaTensor([np.sqrt(t) for t in value.flat], shape=value.shape)), True
        raise KeyError(key)

    def _materialise(self, key):
        if key in self._data:
            return
        if 'rank' not in self._data:
            raise KeyError(key)
        value, column = self._derive(key)
        self._data[key] = value
        if column:
            self._col_names.append(key)

    def _select(self, rows, cols):
        # xdeps.show() uses _select rather than _select_cols.
        if cols is not None and not isinstance(cols, slice):
            for key in (cols.split() if isinstance(cols, str) else cols):
                try:
                    self._materialise(key)
                except KeyError:
                    pass
        return super()._select(rows, cols)

    def __getitem__(self, args):
        key = args[0] if isinstance(args, tuple) and args else args
        if isinstance(key, str) and key not in self._data:
            try:
                self._materialise(key)
            except KeyError:
                pass  # allow xdeps expression syntax for ordinary columns
        return super().__getitem__(args)

    def __getattr__(self, key):
        # xdeps.Table.__init__ and pickle may ask for internal attributes
        # before _data exists. Never recurse into _derive in that case.
        try:
            data = object.__getattribute__(self, '_data')
        except AttributeError:
            raise AttributeError(key) from None
        if key in data:
            return data[key]
        if key.startswith('_'):
            raise AttributeError(key)
        try:
            self._materialise(key)
        except KeyError:
            raise AttributeError(key) from None
        return data[key]
