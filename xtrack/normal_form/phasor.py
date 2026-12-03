# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #

from __future__ import annotations

from typing import Literal, TYPE_CHECKING

import numpy as np

from madng_tpsa import ComplexTpsa, TpsaMap, TpsaVectorField

from .longitudinal import MapLongitudinalIndices

if TYPE_CHECKING:
    from madng_tpsa import Descriptor, Tpsa
    from .longitudinal import Method


Basis = Literal['real', 'phasor']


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


def phasor_maps(descriptor: Descriptor, *, method: Method | None = None):
    """Return TPSA maps (C, Cinv) on the supplied descriptor.

    The descriptor and its labels are deliberately retained: paired names
    denote (h+, h-) when interpreting the phasor representation. Parameters
    are identity substitutions. Individual exponent caps on oscillatory
    variables must allow the full descriptor order: otherwise mixing q and
    p can discard terms, making the change of basis irreversible.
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
    C, Cinv = phasor_maps(vector.descriptor, method=method)
    rank = _oscillatory_rank(vector.num_vars, method)
    # Both maps and vector fields transform by output multiplication and
    # input substitution. Use just one native composition, not two.
    substitution = C if to_phasor else Cinv
    result = _mix_pairs(vector.compose(substitution).flat, rank, to_phasor=to_phasor)
    order = vector.truncation_order
    return [component.truncate(order) if component.truncation_order > order else component
            for component in result]


def map_to_phasor(m: TpsaMap, *, method: Method | None = None) -> TpsaMap:
    """Return Cinv o m o C, with the original descriptor and order."""
    return TpsaMap(_transform_vector(m, method=method, to_phasor=True))


def map_to_real(m: TpsaMap, *, method: Method | None = None,
                atol: float = 1e-12, rtol: float = 1e-10) -> TpsaMap:
    """Return C o m o Cinv as a real map; reject non-real coefficients."""
    components = _transform_vector(m, method=method, to_phasor=False)
    return TpsaMap([_real_component(f, atol=atol, rtol=rtol) for f in components])


def generator_to_phasor(generator: Tpsa | ComplexTpsa, *,
                        method: Method | None = None) -> ComplexTpsa:
    """Return the scalar pullback f o C, with no Poisson scaling factor."""
    C, _ = phasor_maps(generator.descriptor, method=method)
    return C.pullback(generator).truncate(generator.truncation_order)


def generator_to_real(generator: Tpsa | ComplexTpsa, *, method: Method | None = None,
                      atol: float = 1e-12, rtol: float = 1e-10) -> Tpsa:
    """Return f o Cinv as a real scalar; reject non-real coefficients."""
    _, Cinv = phasor_maps(generator.descriptor, method=method)
    result = Cinv.pullback(generator).truncate(generator.truncation_order)
    return _real_component(result, atol=atol, rtol=rtol)


def field_to_phasor(field: TpsaVectorField, *, method: Method | None = None) -> TpsaVectorField:
    """Return Cinv (V o C), the vector field in phasor coordinates."""
    return TpsaVectorField(_transform_vector(field, method=method, to_phasor=True))


def field_to_real(field: TpsaVectorField, *, method: Method | None = None,
                  atol: float = 1e-12, rtol: float = 1e-10) -> TpsaVectorField:
    """Return C (V o Cinv) as a real field; reject non-real coefficients."""
    components = _transform_vector(field, method=method, to_phasor=False)
    return TpsaVectorField([_real_component(f, atol=atol, rtol=rtol) for f in components])
