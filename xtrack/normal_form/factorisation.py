# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np

from madng_tpsa import Descriptor, TpsaMap, TpsaVectorField, symplectic_unit_matrix

if TYPE_CHECKING:
    from collections.abc import Mapping
    from madng_tpsa import Tpsa, ComplexTpsa


def _check_residual(residual, reference, *, atol, rtol, label):
    error = residual.norm()
    scale = reference.norm()
    if not np.isfinite(error) or not np.isfinite(scale) or error > atol + rtol * scale:
        raise ValueError(f'{label}: coefficient norm {error:.6e} (reference {scale:.6e})')
    return error


@dataclass(frozen=True, slots=True, eq=False)
class DragtFinnFactorisation:
    """Total-degree Dragt--Finn factorisation of a canonical coordinate map.

    If E_j = I.exp_fgrad(fields[j]), the ordinary coordinate-map convention is

        M = T_offset << linear_map << E_(N+1) << ... << E_3,

    through the input map order N. The generator index j is the combined
    variable/parameter degree; its vector field has degree j-1. The scalar
    convention is the native TpsaVectorField.from_generator convention.

    The stored fields use the input descriptor. Scalar generators use an
    order-N+1 descriptor, with the original parameter-order limits. A knob-
    dependent linear optical term can occur in a higher total-degree factor.
    The nominal affine part is extracted from the actual input map.
    """

    linear_map: TpsaMap
    offset: np.ndarray
    generators: Mapping[int, Tpsa | ComplexTpsa]
    fields: Mapping[int, TpsaVectorField]
    residual: TpsaMap
    projection_errors: Mapping[int, float]

    @classmethod
    def from_map(cls, m: TpsaMap, *, atol: float = 1e-12, rtol: float = 1e-9):
        """Factor a map in a real canonical coordinate basis (2D, 4D, or 6D).

        56D maps are supported as full six-dimensional canonical maps. A
        reduced 5D map must first be represented as 4D with conserved momentum
        as a parameter, or supplied as its full canonical 56D map.

        Coefficient tolerances refer to the coordinates of the supplied map.
        For accelerator maps, prefer the scaled linear-normal-form map.
        """
        if not np.isfinite(atol) or not np.isfinite(rtol) or atol < 0 or rtol < 0:
            raise ValueError('Factorisation tolerances must be finite and non-negative.')
        d = m.descriptor
        if m.num_vars not in (2, 4, 6):
            raise ValueError('Dragt factorisation requires canonical pairs; use 4D or 56D for 5D.')
        if m.is_complex:
            raise ValueError('Use real canonical coordinates before Dragt factorisation.')
        order = m.truncation_order
        if order != d.order:
            raise ValueError('The initial implementation requires full-descriptor map order.')
        if any(cap < order for cap in d.max_orders[:d.num_vars]):
            raise ValueError('Restricted phase-space exponent caps are not supported.')
        if not np.isfinite(m.norm()):
            raise ValueError('Map has non-finite coefficients.')

        identity = TpsaMap(d)
        offset = m.const_part.copy()
        centred = m.copy()
        centred.const_part = 0.
        linear_map = centred.homogeneous(1)

        # The nominal matrix must be symplectic even when the remaining map is
        # exactly the identity. Parameter-linear translations are also retained.
        jac = linear_map.evaluate_jacobian()
        s = symplectic_unit_matrix(d.num_vars)
        defect = np.linalg.norm(jac.T @ s @ jac - s, ord=np.inf)
        if not np.isfinite(defect) or defect > atol + rtol * np.linalg.norm(s, ord=np.inf):
            raise ValueError(f'Non-symplectic nominal linear map: {defect:.6e}')

        remainder = linear_map.inverse() << centred
        _check_residual((remainder - identity).truncate(1), identity.truncate(1),
                        atol=atol, rtol=rtol, label='Affine removal')

        # Only the scalar Hamiltonians need one more order. In particular, do
        # not retrack or carry an order-N+1 map through every Lie exponential.
        gd = Descriptor(var_names=d.var_names, order=order + 1,
                        param_names=d.param_names, param_order=d.param_order,
                        max_orders=(order + 1,) * d.num_vars + d.max_orders[d.num_vars:])
        generators = {}
        fields = {}
        errors = {}
        for n in range(2, order + 1):
            j = n + 1
            raw = TpsaVectorField((remainder - identity).homogeneous(n).components)
            if raw.norm() == 0.:
                generators[j] = gd.zero()
                fields[j] = raw
                errors[j] = 0.
                continue

            # fld2vec requires space for the degree-raised scalar. change_descriptor
            # preserves the individual allocation order; adding zero allocates
            # full order in the current wrapper, including in its native inputs.
            lifted = raw.change_descriptor(gd) + 0.
            generator = lifted.to_generator(validate=False)
            rebuilt = TpsaVectorField.from_generator(generator)
            errors[j] = _check_residual(rebuilt - lifted, lifted, atol=atol, rtol=rtol,
                                        label=f'Non-Hamiltonian field at map degree {n}')
            # Use the Hamiltonian projection, not the possibly non-Hamiltonian
            # input field, in all the Lie exponentials.
            field = rebuilt.change_descriptor(d, truncate=False)
            generators[j] = generator
            fields[j] = field
            # exp_fgrad acts on the coordinate functions: right composition.
            remainder = remainder.exp_fgrad(-field)
            _check_residual((remainder - identity).homogeneous(n), raw,
                            atol=atol, rtol=rtol, label=f'Factor removal at map degree {n}')

        residual = remainder - identity
        for n in range(order + 1):
            _check_residual(residual.homogeneous(n), centred.homogeneous(n),
                            atol=atol, rtol=rtol, label=f'Final residual at map degree {n}')
        offset.setflags(write=False)
        return cls(linear_map, offset, MappingProxyType(generators), MappingProxyType(fields),
                   residual, MappingProxyType(errors))

    def reconstruct(self) -> TpsaMap:
        """Rebuild the original coordinate map through its input order."""
        result = self.linear_map.copy()
        for field in reversed(tuple(self.fields.values())):
            if field.norm() != 0.:
                result = result.exp_fgrad(field)
        # With no nonlinear factors the linear map may have allocation order 1.
        result = result + 0.
        result.const_part = self.offset
        return result
