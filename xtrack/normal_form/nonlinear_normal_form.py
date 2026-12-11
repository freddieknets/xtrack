# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal

import numpy as np

from madng_tpsa import TpsaMap, TpsaVectorField

from .linear_normal_form import LinearNormalForm
from .factorisation import DragtFinnFactorisation, _check_residual, _coasting_grade
from .phasor import PHASOR_NAMES
from . import observables

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from madng_tpsa import Descriptor, ComplexTpsa, Tpsa, TpsaMap

    from .longitudinal import Method
    from .factorisation import Grading
    from ..line import Line, LineParticleRef
    from ..particles import Particles


def solve_homological_equation(
    f: Tpsa | ComplexTpsa, eigenvalues: Sequence[Tpsa | ComplexTpsa], *,
    resonance_tol: float = 1e-10,
) -> tuple[ComplexTpsa, ComplexTpsa]:
    """Split a homogeneous Hamiltonian into transformation g and normal term k.

    For a diagonal rotation L, solve f + g - g o L = k, with g = 0 on
    retained harmonics and k = 0 elsewhere. Eigenvalues are ordered +, -
    for each oscillatory pair, are reciprocal within a pair, and can be
    TPSAs in the spectators (external parameters and, for 56D, pzeta).
    The generator and eigenvalues must use the same phasor descriptor.
    In 56D, pzeta is unchanged by the rotation and the generator must be
    independent of zeta.

    A harmonic is retained when its nominal divisor has magnitude at most
    resonance_tol, even if its divisor is nonzero at higher parameter
    orders. This avoids division by a non-unit in the TPSA algebra. The
    entire harmonic, not just its nominal coefficient, is retained.
    """
    if not np.isfinite(resonance_tol) or not 0 <= resonance_tol < 1:
        raise ValueError('resonance_tol must be finite and in [0, 1).')
    d = f.descriptor
    rank = len(eigenvalues)
    if (rank not in (2, 4, 6) or d.num_vars not in (rank, 6)
            or (d.num_vars != rank and rank != 4)
            or d.var_names[:rank] != PHASOR_NAMES[:rank]):
        raise ValueError('Expected oscillatory phasor pairs in canonical mode order.')
    if any(v.descriptor is not d for v in eigenvalues):
        raise ValueError('Eigenvalues must use the generator descriptor.')
    if d.num_vars > rank and f.derivative(rank + 1).norm() != 0.:
        raise ValueError('A coasting generator must be independent of zeta.')

    # The homological operator is diagonal in the harmonic, not in the
    # full monomial when the rotation depends on parameters. Group once;
    # all multiplication and division of series is then done by MAD-NG.
    groups = {}
    for mono, coefficient in f.monomial_coeffs(tol=0.).items():
        harmonic = tuple(mono[i] - mono[i+1] for i in range(0, rank, 2))
        groups.setdefault(harmonic, {})[mono] = coefficient

    g, k = d.complex_zero(), d.complex_zero()
    for harmonic, coefficients in groups.items():
        term = d.complex_zero()
        term.update(coefficients)
        if not any(harmonic):
            k += term
            continue
        multiplier = d.complex_zero() + 1.
        for i, h in enumerate(harmonic):
            if h:
                multiplier *= eigenvalues[2*i + int(h < 0)] ** abs(h)
        divisor = multiplier - 1.
        if not np.isfinite(divisor.const_part):
            raise ValueError(f'Non-finite homological divisor for harmonic {harmonic}.')
        if abs(divisor.const_part) <= resonance_tol:
            k += term
        else:
            g += term / divisor
    return g.truncate(f.truncation_order), k.truncate(f.truncation_order)


def _rotation_eigenvalues(factorisation, *, atol, rtol):
    """Validate the actual affine family, not only its nominal rotation."""
    linear = factorisation.linear_map
    d = linear.descriptor
    rank = 4 if factorisation.method == '56d' else d.num_vars
    z = d.vars()
    wrt = d.var_names[:rank]
    eigenvalues = []
    for i, component in enumerate(linear.flat[:rank]):
        value = component.derivative(i + 1).homogeneous(0, wrt=wrt)
        _check_residual(component - value*z[i], component, atol=atol, rtol=rtol,
                        label=f'Non-diagonal rotation in {wrt[i]}')
        eigenvalues.append(value)
    for a, b in zip(eigenvalues[::2], eigenvalues[1::2], strict=True):
        # The rotation coefficients are determined only through order N-1.
        defect = (a*b - 1.).truncate(linear.truncation_order - 1)
        _check_residual(defect, a, atol=atol, rtol=rtol, label='Non-reciprocal rotation')

    # An ordinary normal form requires a centred map. Pure longitudinal
    # slip in 56D is allowed: it commutes with every zeta-independent kick.
    translation = factorisation.translation
    identity = TpsaMap(d)
    offset = translation - identity
    if factorisation.method == '56d':
        offset[4] = offset.flat[4] - offset.flat[4].homogeneous(0, wrt=wrt)
    _check_residual(offset, identity, atol=atol, rtol=rtol,
                    label='Non-centred map (except for 56D longitudinal slip)')
    return eigenvalues


@dataclass(frozen=True, slots=True, eq=False)
class NonlinearNormalForm:
    """Non-linear normal form in the scaled phasor coordinates.

    Using ordinary coordinate-map composition, M = T << N << Tinv.
    The input is the reconstructed (Hamiltonian-projected) Dragt--Finn
    factorisation, not its original unprojected Taylor map. The maps T,
    Tinv and N are transformation, inverse_transformation and normal_map.
    Their descriptor has order N_map; scalar generators use order N_map+1.

    If E(f) denotes I.exp_fgrad(TpsaVectorField.from_generator(f, ...)),
    the transformation is E(g3) << E(g4) << ... and the normal map is
    translation << linear_map << ... << E(k4) << E(k3). Each new generator
    is extracted after the lower-order conjugations, so the stored k_j
    include the induced higher-order terms. They are Lie factors, not the
    coefficients of a single Hamiltonian logarithm in a resonant case.

    All maps and generators are in the phasor basis. When obtained from a
    LinearNormalForm, they use its internal numerical argument scales.
    """

    factorisation: DragtFinnFactorisation
    normal_map: TpsaMap
    transformation: TpsaMap
    inverse_transformation: TpsaMap
    normal_generators: Mapping[int, ComplexTpsa]
    transformation_generators: Mapping[int, ComplexTpsa]
    resonance_tol: float

    @classmethod
    def from_line(
        cls,
        line: Line,
        *,
        method: Method | None = None,
        momentum_as_parameter: bool = None,
        particle_ref: Particles | LineParticleRef | None = None,
        co_ref: Particles | None = None,
        co_tracking_iterations: int = 2,
        retrack_around_parametric_co: bool = True,
        symplectify: bool = True,
        symplectify_before: bool = False,
        max_parameter_degree: int | None = None,
        parameter_scales: Mapping[str, float] | Literal['auto'] | None = 'auto',
        coordinate_scale: float = 2.**-10,
        descriptor: Descriptor | None = None,
        verbose: bool = False,
        grading: Grading = 'phase_space',
        resonance_tol: float = 1e-10,
        atol: float = 1e-12,
        rtol: float = 1e-9,
    ):
        nf_linear = LinearNormalForm.from_line(
            line=line,
            method=method,
            momentum_as_parameter=momentum_as_parameter,
            particle_ref=particle_ref,
            co_ref=co_ref,
            co_tracking_iterations=co_tracking_iterations,
            retrack_around_parametric_co=retrack_around_parametric_co,
            symplectify=symplectify,
            symplectify_before=symplectify_before,
            max_parameter_degree=max_parameter_degree,
            parameter_scales=parameter_scales,
            coordinate_scale=coordinate_scale,
            descriptor=descriptor,
            verbose=verbose,
        )
        fact = nf_linear.factorisation(grading=grading, atol=atol, rtol=rtol)
        return cls.from_factorisation(fact, resonance_tol=resonance_tol, atol=atol, rtol=rtol)

    @property
    def linear_normal_form(self):
        return self.factorisation.linear_normal_form

    @property
    def basis(self):
        return 'phasor'

    @property
    def argument_scales(self):
        """Physical argument = scale * internal argument, in phasor labels."""
        return self.factorisation.argument_scales

    @property
    def coordinate_scales(self):
        return self.factorisation.coordinate_scales

    @property
    def coordinate_scale(self):
        return self.factorisation.coordinate_scale

    @property
    def parameter_scales(self):
        return self.factorisation.parameter_scales

    @property
    def action_descriptor(self):
        """Descriptor for physical actions and original spectator arguments."""
        return observables.action_descriptor(self)

    @property
    def action_hamiltonian(self):
        """Action-dependent part of the nonlinear Hamiltonian, in physical units.

        In a resonant normal form this is only an action projection.
        """
        return observables.action_hamiltonian(self)

    @property
    def linear_tunes(self):
        """Fractional linear tunes as TPSAs in unscaled spectators."""
        return observables.linear_tunes(self)

    @property
    def tunes(self):
        """Mapping qx, qy, qs -> physical action/parameter tune TPSAs.

        The constant parts are fractional tunes. A one-turn map cannot
        recover their integer parts. Raise for non-action resonant terms;
        action_hamiltonian remains available as a projection in that case.
        """
        return observables.tune_polynomials(self)

    @property
    def rdts(self):
        """Ordered transformation-generator coefficients in physical units.

        Keys are phasor exponent tuples, values are complex spectator TPSAs
        on action_descriptor (independent of J). These are not the BCH
        logarithm of the full transformation. Absent keys represent zero.
        """
        return observables.rdt_coefficients(self, self.transformation_generators)

    @property
    def resonant_terms(self):
        """Retained non-action normal-generator coefficients, in physical units."""
        return observables.rdt_coefficients(self, self.normal_generators, resonant=True)

    @property
    def transverse_rdts(self):
        """Four-index RDTs of this normal form at zero longitudinal action.

        In 6D select terms without longitudinal phasor powers. This is not
        equivalent to turning the RF off and normalising a separate 4D map.
        In 56D the pzeta dependence of the coefficients is preserved.
        """
        rank = 4 if self.factorisation.method == '56d' else self.normal_map.num_vars
        if rank < 4:
            raise ValueError('Transverse RDTs require two transverse modes.')
        return MappingProxyType({powers[:4]: value for powers, value in self.rdts.items()
                                 if not any(powers[4:])})

    @classmethod
    def from_factorisation(
        cls, factorisation: DragtFinnFactorisation, *, resonance_tol: float = 1e-10,
        atol: float = 1e-12, rtol: float = 1e-9,
    ) -> NonlinearNormalForm:
        """Normalise a centred factorisation with a complete rotational family.

        Use phase_space grading: external parameters (and coasting pzeta)
        are coefficients, and the complete parametric rotation is retained.
        Supports canonical 2D, 4D, 6D and full coasting 56D maps. Reduced
        5D maps should first be represented as 4D with pzeta as a parameter,
        or as 56D maps. No re-tracking or additional symplectification is
        performed here. Off-diagonal affine families are rejected.
        """
        if factorisation.grading != 'phase_space':
            raise ValueError("Non-linear normal form requires grading='phase_space'.")
        if not np.isfinite(resonance_tol) or not 0 <= resonance_tol < 1:
            raise ValueError('resonance_tol must be finite and in [0, 1).')
        if not np.isfinite(atol) or not np.isfinite(rtol) or min(atol, rtol) < 0:
            raise ValueError('Normal form tolerances must be finite and non-negative.')
        fact = factorisation.to_phasor()
        linear = fact.linear_map
        d = linear.descriptor
        identity = TpsaMap(d)
        eigenvalues = _rotation_eigenvalues(fact, atol=atol, rtol=rtol)
        coasting = fact.method == '56d'
        factors = fact.pair_factors

        def field(generator):
            return TpsaVectorField.from_generator(
                generator, pair_factors=factors,
            ).change_descriptor(d, truncate=True)

        # Work in the rotating frame: M = L << remainder (apart from the
        # commuting 56D slip). This avoids repeated inverses of L.
        remainder = identity.copy()
        for v in reversed(tuple(fact.fields.values())):
            if v.norm() != 0.:
                remainder = remainder.exp_fgrad(v)
        transform, inverse = identity.copy(), identity.copy()
        normal_generators, transform_generators, normal_fields = {}, {}, {}

        if fact.generators:
            gd = next(iter(fact.generators.values())).descriptor
            lifted_linear = linear.change_descriptor(gd, truncation_order=gd.order)
            eigenvalues = tuple(v.change_descriptor(gd, truncation_order=gd.order)
                                for v in eigenvalues)

        for j in sorted(fact.generators):
            n = j - 1
            # Peel the previously retained normal factors from the right,
            # in ascending order, before extracting the next Hamiltonian.
            tail = remainder
            for v in normal_fields.values():
                if v.norm() != 0.:
                    tail = tail.exp_fgrad(-v)
            selected = (_coasting_grade(tail, n) if coasting
                        else tail.homogeneous(n, wrt='vars'))
            raw = TpsaVectorField(selected.components)
            f = raw.to_generator(extend_order=True, pair_factors=factors, validate=False)
            _check_residual(field(f) - raw, raw, atol=atol, rtol=rtol,
                            label=f'Non-Hamiltonian normal form field at degree {n}')

            g, k = solve_homological_equation(f, eigenvalues, resonance_tol=resonance_tol)
            transform_generators[j], normal_generators[j] = g, k
            normal_fields[j] = field(k)
            if g.norm() == 0.:
                continue

            # For a symplectic coordinate map L,
            # L^-1 << E(-g) << L = E(-g o L). Use native scalar pullback
            # at the extended Hamiltonian order and native Lie-map operations.
            rotated = lifted_linear.pullback(g)
            _check_residual(f + g - rotated - k, f, atol=atol, rtol=rtol,
                            label=f'Homological equation at generator degree {j}')
            gv = field(g)
            remainder = identity.exp_fgrad(-field(rotated)) << remainder.exp_fgrad(gv)
            transform = transform.exp_fgrad(gv)
            inverse = identity.exp_fgrad(-gv) << inverse

        # Assemble N independently from the retained scalar factors, and
        # verify that this agrees with the recursively conjugated map.
        normal_remainder = identity.copy()
        for v in reversed(tuple(normal_fields.values())):
            if v.norm() != 0.:
                normal_remainder = normal_remainder.exp_fgrad(v)
        normal_map = fact.translation << (linear << normal_remainder)
        result = cls(fact, normal_map, transform, inverse,
                     MappingProxyType(normal_generators), MappingProxyType(transform_generators),
                     resonance_tol)
        source = fact.reconstruct()
        error = result.reconstruct() - source
        difference = remainder - normal_remainder
        for n in range(d.order + 1):
            _check_residual(difference.homogeneous(n), remainder.homogeneous(n),
                            atol=atol, rtol=rtol, label=f'Normal form residual at total degree {n}')
            _check_residual(error.homogeneous(n), source.homogeneous(n),
                            atol=atol, rtol=rtol, label=f'Reconstruction at total degree {n}')
        return result

    def reconstruct(self, *, physical: bool = False) -> TpsaMap:
        """Reconstruct in phasors; physical=True undoes the numerical scaling."""
        result = self.transformation << (self.normal_map << self.inverse_transformation)
        if physical:
            from .linear import rescale_map

            result = rescale_map(result, self.argument_scales, inverse=True)
        return result
