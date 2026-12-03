# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #

from __future__ import annotations

from typing import Literal, TYPE_CHECKING

import numpy as np

from madng_tpsa import ComplexTpsa, Descriptor, TpsaMap, TpsaVectorField

from .longitudinal import MapLongitudinalIndices

if TYPE_CHECKING:
    from madng_tpsa import Tpsa
    from .longitudinal import Method


Basis = Literal['real', 'phasor']
PHASOR_NAMES = ('hx_plus', 'hx_minus', 'hy_plus', 'hy_minus', 'hs_plus', 'hs_minus')
_REAL_NAMES = ('x', 'px', 'y', 'py', 'zeta', 'pzeta')


def _oscillatory_rank(num_vars: int, method: Method | None) -> int:
    if method is None:
        if num_vars not in (2, 4, 5, 6):
            raise ValueError('Phasor conversion requires 2, 4, 5 or 6 variables.')
        return num_vars - num_vars % 2
    lidx = MapLongitudinalIndices.from_method(method)
    if lidx.map_size != num_vars:
        raise ValueError(f'{method} requires {lidx.map_size} variables; got {num_vars}.')
    return lidx.rank


def phasor_matrices(num_vars: int, *, method: Method | None = None):
    """Return (C, Cinv), with real coordinates z = C h and h = Cinv z.

    Forest/MAD-NG phasors are h+ = q + i*p, h- = q - i*p, with no
    sqrt(2) normalisation. Only oscillatory pairs are transformed; in 5D
    and 56D the remaining longitudinal variables are unchanged. Without
    a method, six variables are interpreted as fully oscillatory (6D).
    """
    rank = _oscillatory_rank(num_vars, method)
    C = np.eye(num_vars, dtype=complex)
    Cinv = np.eye(num_vars, dtype=complex)
    for i in range(0, rank, 2):
        C[i:i+2, i:i+2] = [[0.5, 0.5], [-0.5j, 0.5j]]
        Cinv[i:i+2, i:i+2] = [[1., 1j], [1., -1j]]
    return C, Cinv


def phasor_pair_factors(num_vars: int, *, method: Method | None = None):
    """Poisson pair factors in the phasor basis, for madng-tpsa operations.

    Each oscillatory pair has {h+, h-} = -2i; the coasting longitudinal
    pair has {zeta, pzeta} = 1. An unpaired 5D momentum is not included.
    """
    rank = _oscillatory_rank(num_vars, method)
    return (-2j,) * (rank // 2) + (1.,) * ((num_vars - rank) // 2)


def _mix_pairs(components, rank, *, to_phasor):
    """Apply C or Cinv in O(rank) scalar operations, leaving other slots unchanged."""
    result = list(components)
    for i in range(0, rank, 2):
        a, b = result[i:i+2]
        if to_phasor:
            ib = b * 1j
            result[i:i+2] = [a + ib, a - ib]
        else:
            result[i:i+2] = [(a + b) * 0.5, (b - a) * 0.5j]
    return result


def _relabel_descriptor(descriptor, names):
    # The monomial structure is unchanged. Share the native descriptor while
    # using a distinct, interned Python descriptor with the new labels.
    return Descriptor.from_ptr(descriptor.ptr, var_names=names,
                               param_names=descriptor.param_names)


def phasor_descriptor(descriptor: Descriptor, *, method: Method | None = None) -> Descriptor:
    """Return the descriptor of the phasor basis (ordered x, y, s modes).

    Parameters, nonoscillatory variables, and all order limits are unchanged.
    The first oscillatory pair is named hx_plus/hx_minus even for a generic
    two-variable descriptor. The source must have no reserved phasor labels.
    """
    rank = _oscillatory_rank(descriptor.num_vars, method)
    if set(descriptor.var_names) & set(PHASOR_NAMES):
        raise ValueError('Expected real variable names, not reserved phasor labels.')
    names = PHASOR_NAMES[:rank] + descriptor.var_names[rank:]
    return _relabel_descriptor(descriptor, names)


def real_descriptor(descriptor: Descriptor, *, method: Method | None = None,
                    real_names: tuple[str, ...] | None = None) -> Descriptor:
    """Return the real descriptor associated with a phasor descriptor.

    By default restore Xtrack's canonical coordinate names. For an original
    descriptor with custom coordinate labels, pass its full var_names tuple
    as real_names. The untransformed coordinates cannot be renamed.
    """
    rank = _oscillatory_rank(descriptor.num_vars, method)
    if descriptor.var_names[:rank] != PHASOR_NAMES[:rank]:
        raise ValueError('Expected phasor variable names in canonical mode order.')
    tail = descriptor.var_names[rank:]
    if real_names is None:
        names = _REAL_NAMES[:rank] + tail
    else:
        names = tuple(real_names)
        if len(names) != descriptor.num_vars or names[rank:] != tail:
            raise ValueError('real_names must preserve the untransformed coordinates.')
    if set(names) & set(PHASOR_NAMES):
        raise ValueError('Real variable names cannot use reserved phasor labels.')
    return _relabel_descriptor(descriptor, names)


def _relabel(series, descriptor):
    names = dict(zip(series.descriptor.var_names, descriptor.var_names, strict=True))
    return series.change_descriptor(descriptor, var_name_map=names)


def _phasor_maps(descriptor: Descriptor, *, method: Method | None = None):
    """Internal substitution maps (C, Cinv), with a single set of labels.

    These are not public maps between differently labelled bases: TpsaMap
    currently has one descriptor for both its inputs and outputs. The actual
    basis-conversion functions relabel explicitly at their boundaries.
    Individual oscillatory exponent caps must allow the full descriptor
    order, otherwise mixing q and p can discard terms.
    """
    rank = _oscillatory_rank(descriptor.num_vars, method)
    if descriptor.order < 1:
        raise ValueError('Phasor maps require positive descriptor order.')
    if any(cap < descriptor.order for cap in descriptor.max_orders[:rank]):
        raise ValueError('Phasor conversion does not support restricted oscillatory exponent caps.')
    return (TpsaMap(_mix_pairs(descriptor.vars(), rank, to_phasor=False)),
            TpsaMap(_mix_pairs(descriptor.vars(), rank, to_phasor=True)))


def _real_component(component, *, atol, rtol):
    """Remove imaginary round-off only after coefficient-wise validation."""
    if not isinstance(component, ComplexTpsa):
        return component.copy()
    real = component.real().truncate(component.truncation_order)
    if not component.is_close(real, atol=atol, rtol=rtol):
        raise ValueError('Inverse phasor transformation has non-real or non-finite coefficients.')
    return real


def _transform_vector(vector, *, method, to_phasor):
    C, Cinv = _phasor_maps(vector.descriptor, method=method)
    rank = _oscillatory_rank(vector.num_vars, method)
    # Both maps and vector fields transform by output multiplication and
    # input substitution. Use just one native composition, not two.
    substitution = C if to_phasor else Cinv
    result = _mix_pairs(vector.compose(substitution).flat, rank, to_phasor=to_phasor)
    order = vector.truncation_order
    return [component.truncate(order) if component.truncation_order > order else component
            for component in result]


def map_to_phasor(m: TpsaMap, *, method: Method | None = None) -> TpsaMap:
    """Return Cinv o m o C on a separately labelled phasor descriptor."""
    target = phasor_descriptor(m.descriptor, method=method)
    result = TpsaMap(_transform_vector(m, method=method, to_phasor=True))
    return _relabel(result, target)


def map_to_real(m: TpsaMap, *, method: Method | None = None,
                real_names: tuple[str, ...] | None = None,
                atol: float = 1e-12, rtol: float = 1e-10) -> TpsaMap:
    """Return C o m o Cinv on a real descriptor; reject non-real coefficients.

    Pass real_names to restore nonstandard original coordinate labels.
    """
    target = real_descriptor(m.descriptor, method=method, real_names=real_names)
    components = _transform_vector(m, method=method, to_phasor=False)
    result = TpsaMap([_real_component(f, atol=atol, rtol=rtol) for f in components])
    return _relabel(result, target)


def generator_to_phasor(generator: Tpsa | ComplexTpsa, *,
                        method: Method | None = None) -> ComplexTpsa:
    """Return f o C on a phasor descriptor, with no Poisson scaling factor."""
    target = phasor_descriptor(generator.descriptor, method=method)
    C, _ = _phasor_maps(generator.descriptor, method=method)
    result = C.pullback(generator).truncate(generator.truncation_order)
    return _relabel(result, target)


def generator_to_real(generator: Tpsa | ComplexTpsa, *, method: Method | None = None,
                      real_names: tuple[str, ...] | None = None,
                      atol: float = 1e-12, rtol: float = 1e-10) -> Tpsa:
    """Return f o Cinv on a real descriptor; reject non-real coefficients."""
    target = real_descriptor(generator.descriptor, method=method, real_names=real_names)
    _, Cinv = _phasor_maps(generator.descriptor, method=method)
    result = Cinv.pullback(generator).truncate(generator.truncation_order)
    return _relabel(_real_component(result, atol=atol, rtol=rtol), target)


def field_to_phasor(field: TpsaVectorField, *, method: Method | None = None) -> TpsaVectorField:
    """Return Cinv (V o C), on a separately labelled phasor descriptor."""
    target = phasor_descriptor(field.descriptor, method=method)
    result = TpsaVectorField(_transform_vector(field, method=method, to_phasor=True))
    return _relabel(result, target)


def field_to_real(field: TpsaVectorField, *, method: Method | None = None,
                  real_names: tuple[str, ...] | None = None,
                  atol: float = 1e-12, rtol: float = 1e-10) -> TpsaVectorField:
    """Return C (V o Cinv) on a real descriptor; reject non-real coefficients."""
    target = real_descriptor(field.descriptor, method=method, real_names=real_names)
    components = _transform_vector(field, method=method, to_phasor=False)
    result = TpsaVectorField([_real_component(f, atol=atol, rtol=rtol) for f in components])
    return _relabel(result, target)
