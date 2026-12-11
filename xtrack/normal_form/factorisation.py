# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #

from __future__ import annotations

from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Literal, TYPE_CHECKING

import numpy as np

from madng_tpsa import TpsaMap, TpsaVectorField, symplectic_unit_matrix

from .longitudinal import MapLongitudinalIndices
from .phasor import (
    Basis, field_to_phasor, field_to_real, generator_to_phasor, generator_to_real,
    map_to_phasor, map_to_real, phasor_pair_factors,
)

if TYPE_CHECKING:
    from collections.abc import Mapping
    from madng_tpsa import Tpsa, ComplexTpsa
    from .longitudinal import Method
    from .linear_normal_form import LinearNormalForm


Grading = Literal['total', 'phase_space']


def _check_residual(residual, reference, *, atol, rtol, label):
    error = residual.norm()
    scale = reference.norm()
    if not np.isfinite(error) or not np.isfinite(scale) or error > atol + rtol * scale:
        raise ValueError(f'{label}: coefficient norm {error:.6e} (reference {scale:.6e})')
    return error


def _coasting_grade(m, n):
    """Select the field of a Hamiltonian of transverse degree n+1.

    The zeta component has degree n+1, not n, because differentiating
    the Hamiltonian with respect to pzeta does not lower transverse degree.
    The conserved momentum component of the vector field is zero.
    """
    d = m.descriptor
    wrt = d.var_names[:4]
    longitudinal = (m.flat[4].homogeneous(n + 1, wrt=wrt)
                    if n < m.truncation_order else d.zero())
    return TpsaMap([*(f.homogeneous(n, wrt=wrt) for f in m.flat[:4]),
                    longitudinal, d.zero()])


def _split_coasting_affine(m, identity):
    """Remove a canonical translation, slip and the transverse linear family.

    For u=(x,px,y,py), p=pzeta, let t(p,k)=F_perp(0,p,k) and
    s(p,k)=F_zeta(0,zeta,p,k)-zeta. The canonical translation is

        T(u,zeta,p) = (u+t, zeta+s-u^T S t', p),   t'=dt/dp.

    Its inverse is applied analytically to the output of m, so a nonzero
    nominal offset never needs to be inverted by the native map inverse.
    Once centred, the transverse-linear family includes the quadratic zeta
    completion. Extract it from the actual map rather than reconstructing
    it from a possibly only partially normalised rotation matrix.
    """
    d = m.descriptor
    wrt = d.var_names[:4]
    t = m[:4].homogeneous(0, wrt=wrt)
    slip = (m.flat[4] - identity.flat[4]).homogeneous(0, wrt=wrt)
    tprime = t.partial_derivative(d.var_names[5])
    S = symplectic_unit_matrix(4)
    u = identity[:4]
    translated = m[:4] - t
    translation = TpsaMap([*(u + t).flat,
                           identity.flat[4] + slip - (u @ S @ tprime),
                           identity.flat[5]])
    centred = TpsaMap([*translated.flat,
                       m.flat[4] - slip + (translated @ S @ tprime),
                       m.flat[5]])
    linear_map = _coasting_grade(centred, 1)
    linear_map[4] = linear_map.flat[4] + identity.flat[4]
    linear_map[5] = identity.flat[5].copy()
    return translation, centred, linear_map


@dataclass(frozen=True, slots=True, eq=False)
class DragtFinnFactorisation:
    """Dragt--Finn factors in real canonical or complex phasor coordinates.

    If E_j = I.exp_fgrad(fields[j]), the ordinary coordinate-map convention is

        M = translation << linear_map << E_(N+1) << ... << E_3,

    through the input map's combined Taylor order N. The scalar convention
    is the native TpsaVectorField.from_generator convention.

    With grading='total', the generator index j is the combined variable/
    parameter degree. The affine factor consists of the numerical offset
    and the combined-degree-one part of the map (the legacy convention).

    With grading='phase_space', the index j is the canonical-variable
    degree, regardless of external parameter degree. The translation and
    linear_map retain the full parameter dependence. For method='56d', j
    counts only transverse variables; pzeta remains canonical but is treated
    as a coefficient for grading, and both affine maps retain their zeta
    completion. The translation also contains the amplitude-independent slip.

    In either grading, fields have the input order and scalar generators
    use an order-N+1 descriptor with the original parameter-order limits.
    Changing grading does not increase the information in the input TPSA.

    from_map() computes the factorisation in real coordinates. to_phasor()
    and to_real() transform all factors (including the residual) without
    refactorising. The projection_errors always measure the coefficient
    norms of the original real-basis Hamiltonian projections, not errors
    recomputed in the current basis. See projection_errors_basis.
    """

    linear_map: TpsaMap
    translation: TpsaMap
    generators: Mapping[int, Tpsa | ComplexTpsa]
    fields: Mapping[int, TpsaVectorField]
    residual: TpsaMap
    projection_errors: Mapping[int, float]
    grading: Grading = 'total'
    method: Method | None = None
    linear_normal_form: LinearNormalForm | None = None
    basis: Basis = 'real'
    _real_var_names: tuple[str, ...] | None = field(default=None, repr=False)
    argument_scales: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self):
        d = self.linear_map.descriptor
        names = d.var_names + d.param_names
        if set(self.argument_scales) - set(names):
            raise ValueError('Unknown TPSA argument in factorisation scales.')
        scales = {name: float(self.argument_scales.get(name, 1.)) for name in names}
        if any(not np.isfinite(s) or s <= 0. for s in scales.values()):
            raise ValueError('Argument scales must be finite and positive.')
        rank = 4 if self.method == '56d' else d.num_vars
        a = scales[names[0]]
        if any(scales[name] != a for name in names[:rank]):
            raise ValueError('All oscillatory coordinates must have the same scale.')
        if rank < d.num_vars and not np.isclose(
            scales[names[4]] * scales[names[5]], a*a, rtol=1e-12, atol=0.,
        ):
            raise ValueError('Coasting longitudinal scales must have product a**2.')
        object.__setattr__(self, 'argument_scales', MappingProxyType(scales))

    @property
    def coordinate_scales(self) -> dict[str, float]:
        return {name: self.argument_scales[name] for name in self.linear_map.descriptor.var_names}

    @property
    def coordinate_scale(self) -> float:
        """Common oscillatory-coordinate scale (also in the phasor basis)."""
        return self.argument_scales[self.linear_map.descriptor.var_names[0]]

    @property
    def parameter_scales(self) -> dict[str, float]:
        return {name: self.argument_scales[name] for name in self.linear_map.descriptor.param_names}

    def _scales_in_descriptor(self, descriptor):
        coordinates = dict(zip(descriptor.var_names, self.coordinate_scales.values(), strict=True))
        return coordinates | self.parameter_scales

    @property
    def projection_errors_basis(self) -> Literal['real']:
        """Coordinate basis in which the original projection errors were measured."""
        return 'real'

    @property
    def pair_factors(self) -> tuple[complex | float, ...]:
        """Poisson pair factors for scalar operations in the current basis."""
        num_vars = self.linear_map.num_vars
        if self.basis == 'real':
            return (1.,) * (num_vars // 2)
        return phasor_pair_factors(num_vars, method=self.method)

    @property
    def offset(self) -> np.ndarray:
        """Nominal offset in the current basis (use translation for full dependence)."""
        offset = self.translation.const_part
        offset.setflags(write=False)
        return offset

    @classmethod
    def from_map(
        cls,
        m: TpsaMap,
        *,
        linear_normal_form: LinearNormalForm | None = None,
        grading: Grading = 'total',
        method: Method | None = None,
        atol: float = 1e-12,
        rtol: float = 1e-9,
        argument_scales: Mapping[str, float] | None = None
    ):
        """Factor a map in a real canonical coordinate basis (2D, 4D, or 6D).

        The default grading preserves the MAD-NG convention. Select
        grading='phase_space' to retain the complete affine family. Set
        method='56d' explicitly for transverse grading of a coasting map.
        A six-variable map without a method is treated as fully canonical 6D.

        Reduced 5D maps must first be represented as 4D with conserved momentum
        as a parameter, or supplied as their full canonical 56D map.
        Coefficient tolerances refer to the supplied (preferably scaled) map.
        argument_scales describes an already scaled input; it does not scale
        the map. Missing arguments have unit scale. Physical arguments equal
        scale times internal arguments; oscillatory scales must be common.
        """
        if grading not in ('total', 'phase_space'):
            raise ValueError(f'Unknown Dragt factorisation grading: {grading!r}')
        if not np.isfinite(atol) or not np.isfinite(rtol) or atol < 0 or rtol < 0:
            raise ValueError('Factorisation tolerances must be finite and non-negative.')
        d = m.descriptor
        if m.num_vars not in (2, 4, 6):
            raise ValueError('Dragt factorisation requires canonical pairs; use 4D or 56D for 5D.')
        if method is not None:
            MapLongitudinalIndices.from_method(method).check_map(m, tol=atol + rtol)
        if m.is_complex:
            raise ValueError('Use real canonical coordinates before Dragt factorisation.')
        order = m.truncation_order
        if order != d.order or order < 1:
            raise ValueError('Factorisation requires a positive full-descriptor map order.')
        if any(cap < order for cap in d.max_orders[:d.num_vars]):
            raise ValueError('Restricted phase-space exponent caps are not supported.')
        if not np.isfinite(m.norm()):
            raise ValueError('Map has non-finite coefficients.')

        identity = TpsaMap(d)
        coasting = grading == 'phase_space' and method == '56d'
        wrt = 'all' if grading == 'total' else 'vars'
        if coasting:
            translation, centred, linear_map = _split_coasting_affine(m, identity)
        elif grading == 'phase_space':
            offset = m.homogeneous(0, wrt=wrt)
            translation = identity + offset
            centred = m - offset
            linear_map = centred.homogeneous(1, wrt=wrt)
        else:
            translation = identity.copy()
            translation.const_part = m.const_part
            centred = m.copy()
            centred.const_part = 0.
            linear_map = centred.homogeneous(1)

        jac = linear_map.evaluate_jacobian()
        s = symplectic_unit_matrix(d.num_vars)
        defect = np.linalg.norm(jac.T @ s @ jac - s, ord=np.inf)
        if not np.isfinite(defect) or defect > atol + rtol * np.linalg.norm(s, ord=np.inf):
            raise ValueError(f'Non-symplectic nominal linear map: {defect:.6e}')
        if grading == 'phase_space':
            # A map through total order N determines its symplectic defect
            # only through N-1. Include the longitudinal completion in 56D.
            jac = linear_map.jacobian()
            defect = (jac.T @ s @ jac - s).truncate(order - 1)
            for n in range(order):
                _check_residual(defect.homogeneous(n), identity, atol=atol, rtol=rtol,
                                label=f'Non-symplectic affine family at total degree {n}')

        remainder = linear_map.inverse() << centred
        delta = remainder - identity
        if coasting:
            low = _coasting_grade(delta, 0) + _coasting_grade(delta, 1)
            low[4] = low.flat[4] + delta.flat[4].homogeneous(0, wrt=d.var_names[:4])
            low[5] = delta.flat[5].copy()
        elif grading == 'phase_space':
            low = delta.homogeneous(0, wrt=wrt) + delta.homogeneous(1, wrt=wrt)
        else:
            low = delta.truncate(1)
        _check_residual(low, identity, atol=atol, rtol=rtol, label='Affine removal')

        generators = {}
        fields = {}
        errors = {}
        for n in range(2, order + 1):
            j = n + 1
            if coasting:
                selected = _coasting_grade(remainder, n)
            else:
                selected = remainder.homogeneous(n, wrt=wrt)
            raw = TpsaVectorField(selected.components)
            generator = raw.to_generator(extend_order=True, validate=False)
            generators[j] = generator
            if raw.norm() == 0.:
                fields[j] = raw
                errors[j] = 0.
                continue

            # Only the generator recovery needs the extended descriptor.
            # The Hamiltonian projection and all Lie maps are of order N.
            field = TpsaVectorField.from_generator(generator).change_descriptor(d)
            errors[j] = _check_residual(field - raw, raw, atol=atol, rtol=rtol,
                                        label=f'Non-Hamiltonian field at map degree {n}')
            fields[j] = field
            # exp_fgrad acts on the coordinate functions: right composition.
            remainder = remainder.exp_fgrad(-field)
            selected = (_coasting_grade(remainder, n) if coasting
                        else remainder.homogeneous(n, wrt=wrt))
            _check_residual(selected, raw, atol=atol, rtol=rtol,
                            label=f'Factor removal at map degree {n}')

        residual = remainder - identity
        # Check every represented coefficient, including coasting slip and
        # conserved momentum. The storage truncation is still total degree.
        for n in range(order + 1):
            _check_residual(residual.homogeneous(n), centred.homogeneous(n),
                            atol=atol, rtol=rtol, label=f'Final residual at total degree {n}')
        return cls(linear_map, translation, MappingProxyType(generators), MappingProxyType(fields),
                   residual, MappingProxyType(errors), grading=grading, method=method,
                   linear_normal_form=linear_normal_form,
                   argument_scales={} if argument_scales is None else argument_scales)

    def to_phasor(self) -> DragtFinnFactorisation:
        """Express all factors in Forest/MAD-NG phasor coordinates.

        Preserve the grading, order limits (including the extended scalar
        order), method and original real-basis projection diagnostics. All
        factors use phasor labels; retain the original real names for the
        inverse conversion, including nonstandard canonical names. The
        affine family is transformed as-is: it is diagonal on oscillatory
        pairs only if it was already rotational in the real basis.
        Return self when already in the requested basis.
        """
        if self.basis == 'phasor':
            return self
        method = self.method
        linear_map = map_to_phasor(self.linear_map, method=method)
        return replace(
            self,
            linear_map=linear_map,
            argument_scales=self._scales_in_descriptor(linear_map.descriptor),
            translation=map_to_phasor(self.translation, method=method),
            generators=MappingProxyType({
                j: generator_to_phasor(f, method=method) for j, f in self.generators.items()
            }),
            fields=MappingProxyType({
                j: field_to_phasor(v, method=method) for j, v in self.fields.items()
            }),
            residual=map_to_phasor(self.residual, method=method),
            basis='phasor',
            _real_var_names=self.linear_map.descriptor.var_names,
        )

    def to_real(self, *, atol: float = 1e-12, rtol: float = 1e-10) -> DragtFinnFactorisation:
        """Return real canonical factors, without refactorising.

        Check inverse-transformed coefficients before dropping imaginary
        round-off. Tolerances are coefficient-wise, relative to the real
        part. Raise ValueError if any factor does not represent a real
        polynomial in real coordinates. Return self if already real.
        """
        if self.basis == 'real':
            return self
        kwargs = dict(method=self.method, real_names=self._real_var_names, atol=atol, rtol=rtol)
        linear_map = map_to_real(self.linear_map, **kwargs)
        return replace(
            self,
            linear_map=linear_map,
            argument_scales=self._scales_in_descriptor(linear_map.descriptor),
            translation=map_to_real(self.translation, **kwargs),
            generators=MappingProxyType({
                j: generator_to_real(f, **kwargs) for j, f in self.generators.items()
            }),
            fields=MappingProxyType({
                j: field_to_real(v, **kwargs) for j, v in self.fields.items()
            }),
            residual=map_to_real(self.residual, **kwargs),
            basis='real',
            _real_var_names=None,
        )

    def reconstruct(self, *, physical: bool = False) -> TpsaMap:
        """Rebuild the map; physical=True undoes scaling, not linear normalisation."""
        result = self.linear_map.copy()
        for field in reversed(tuple(self.fields.values())):
            if field.norm() != 0.:
                result = result.exp_fgrad(field)
        result = self.translation << result
        if physical:
            from .linear import rescale_map

            result = rescale_map(result, self.argument_scales, inverse=True)
        return result
