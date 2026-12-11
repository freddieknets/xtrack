# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #

from __future__ import annotations

import numpy as np
from typing import Literal, TYPE_CHECKING

from madng_tpsa import Descriptor, TpsaMap, TpsaTensor

from .longitudinal import MapLongitudinalIndices, _parse_lidx
from .one_turn_map import (
    get_one_turn_map, OneTurnMap, _create_map_from_initial_map, _resolve_particle_ref
)
from .symplectify import symplectify as make_symplectic
from .linear import linear_normalise, _jacobian_family, rescale_arguments
from .parametric_twiss import ParametricTwiss, extract_linear_family_6d
from .factorisation import DragtFinnFactorisation, Grading
from ..general import _print
from ..line import Line, LineParticleRef, _preserve_track_flags
from ..progress_indicator import progress

if TYPE_CHECKING:
    from collections.abc import Mapping
    from .longitudinal import Method
    from .linear import LinearNormalisation
    from ..particles import Particles


class LinearNormalForm:
    __slots__ = {
        '_longitudinal_indices',
        '_particle_ref',
        '_line',
        '_one_turn_map_result',
        '_symplectified_map',
        '_centred_map',
        '_linear_result',
    }
    _longitudinal_indices: MapLongitudinalIndices
    _particle_ref: Particles | None
    _line: Line | None
    _one_turn_map_result: OneTurnMap | None
    _centred_map: TpsaMap
    _symplectified_map: TpsaMap
    _linear_result: LinearNormalisation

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
        _lidx: MapLongitudinalIndices | None = None,
    ):
        _lidx = _parse_lidx(method, _lidx)
        particle_ref = _resolve_particle_ref(line, particle_ref)

        _print("Tracking one-turn map...", end='\n' if verbose else '   ', flush=True)
        one_turn_map = get_one_turn_map(
            line=line,
            particle_ref=particle_ref,
            co_ref=co_ref,
            co_tracking_iterations=co_tracking_iterations,
            retrack_around_parametric_co=retrack_around_parametric_co,
            momentum_as_parameter=momentum_as_parameter,
            descriptor=descriptor,
            verbose=verbose,
            _lidx=_lidx
        )
        _print("Done tracking one-turn map." if verbose else "done.", flush=True)

        descriptor = one_turn_map.centred_map.descriptor

        obj = cls.from_map(
            one_turn_map.centred_map,
            symplectify=symplectify,
            symplectify_before=symplectify_before,
            max_parameter_degree=max_parameter_degree,
            parameter_scales=parameter_scales,
            coordinate_scale=coordinate_scale,
            verbose=verbose,
            _lidx=_lidx,
        )
        obj._particle_ref = particle_ref
        obj._line = line
        obj._one_turn_map_result = one_turn_map
        return obj


    @classmethod
    def from_map(
        cls,
        one_turn_map: TpsaMap,
        *,
        method: Method | None = None,
        symplectify: bool = True,
        symplectify_before: bool = False,
        max_parameter_degree: int | None = None,
        parameter_scales: Mapping[str, float] | Literal['auto'] | None = 'auto',
        coordinate_scale: float = 2.**-10,
        verbose: bool = False,
        _lidx: MapLongitudinalIndices | None = None,
    ) -> LinearNormalForm:
        """Normalise a centred map.

        symplectify controls correction after normalisation. The optional
        symplectify_before applies a separate correction to the input map.
        """
        _lidx = _parse_lidx(method, _lidx)
        _lidx.check_map(one_turn_map)

        symp_map = one_turn_map
        if symplectify_before:
            _print("Symplectifying one-turn map...   ", end='\n' if verbose else '   ', flush=True)
            symp_map = make_symplectic(one_turn_map, _lidx=_lidx)
            _print("Done symplectifying one-turn map." if verbose else "done.", flush=True)

        _print("Computing linear normal form...   ", end='\n' if verbose else '   ', flush=True)
        linear = linear_normalise(
            symp_map,
            max_parameter_degree=max_parameter_degree,
            parameter_scales=parameter_scales,
            coordinate_scale=coordinate_scale,
            symplectify_after=symplectify,
            verbose=verbose,
            _lidx=_lidx,
        )
        _print("Done computing linear normal form." if verbose else "done.", flush=True)

        obj = cls()
        obj._longitudinal_indices = _lidx
        obj._particle_ref = None
        obj._line = None
        obj._one_turn_map_result = None
        obj._centred_map = one_turn_map
        obj._symplectified_map = linear.symplectified_map
        obj._linear_result = linear
        return obj

    @property
    def particle_ref(self) -> Particles:
        return self._particle_ref

    @property
    def descriptor(self) -> Descriptor:
        return self.tracked_map.descriptor

    @property
    def tracked_map(self) -> Particles:
        return self._one_turn_map_result.retracked_map or self._one_turn_map_result.tracked_map

    @property
    def method(self) -> Method:
        return self._longitudinal_indices.method

    @property
    def M(self) -> TpsaMap:
        return self._one_turn_map_result.map

    @property
    def X(self) -> TpsaMap:
        return self._one_turn_map_result.translation

    @property
    def Xinv(self) -> TpsaMap:
        return self._one_turn_map_result.inverse_translation

    @property
    def A(self) -> TpsaMap:
        return self._linear_result.normalising_map

    @property
    def Ainv(self) -> TpsaMap:
        return self._linear_result.inverse_normalising_map

    @property
    def R(self) -> TpsaMap:
        return self._linear_result.normalised_map

    @property
    def A_matrix(self) -> TpsaTensor:
        return self._linear_result.normalising_matrix

    @property
    def Ainv_matrix(self) -> TpsaTensor:
        return self._linear_result.inverse_normalising_matrix

    @property
    def R_matrix(self) -> TpsaTensor:
        return self._linear_result.normalised_matrix

    @property
    def closed_orbit(self):
        return self._one_turn_map_result.orbit

    @property
    def centred_map(self):
        return self._centred_map

    @property
    def symplectified_map(self):
        return self._symplectified_map

    @property
    def scaled_normalised_map(self) -> TpsaMap:
        """Full normalised map in the internal numerical coordinates."""
        return self._linear_result.scaled_normalised_map

    @property
    def argument_scales(self) -> dict[str, float]:
        """Original argument = scale * numerical argument."""
        return self._linear_result.argument_scales.copy()

    @property
    def coordinate_scales(self) -> dict[str, float]:
        scales = self.argument_scales
        return {name: scales[name] for name in self.scaled_normalised_map.descriptor.var_names}

    @property
    def coordinate_scale(self) -> float:
        """Common scale of the oscillatory normalised coordinates."""
        return self.argument_scales[self.scaled_normalised_map.descriptor.var_names[0]]

    @property
    def parameter_scales(self) -> dict[str, float]:
        scales = self.argument_scales
        return {name: scales[name] for name in self.scaled_normalised_map.descriptor.param_names}

    @property
    def max_parameter_degree(self) -> int:
        """Highest parameter degree solved by the linear normalisation."""
        return self._linear_result.max_parameter_degree

    def factorisation(self, *, grading: Grading = 'phase_space', atol=1e-12, rtol=1e-9):
        """Factor the full map in scaled, real normalised coordinates.

        By default retain the full parametric linear family, using transverse
        phase-space grading for 56D. With grading='total', use the previous
        combined-degree convention. The factorisation uses the actual map,
        not just R_matrix: if the linear normalisation was stopped early,
        unsolved parameter orders are retained in the linear factor.

        The returned generators and reconstructed map use the internal scales
        given by ``argument_scales``. No additional tracking is performed.
        """
        result = DragtFinnFactorisation.from_map(
            self.scaled_normalised_map,
            grading=grading,
            method=self.method,
            argument_scales=self.argument_scales,
            atol=atol,
            rtol=rtol,
            linear_normal_form=self
        )
        if grading == 'phase_space':
            # The normalising coordinates use a common scale for all oscillatory
            # variables; only the arguments of the rotation family need scaling.
            lidx = self._longitudinal_indices
            rk = lidx.rank
            degree = self.max_parameter_degree
            actual = _jacobian_family(result.linear_map, lidx)[:rk, :rk].truncate(degree)
            expected = rescale_arguments(self.R_matrix, self.argument_scales).truncate(degree)
            if not actual.is_close(expected, atol=atol + rtol, rtol=0.):
                raise ValueError('Extracted affine family disagrees with R_matrix through '
                                 f'solved parameter degree {degree}: '
                                 f'coefficient norm {(actual - expected).norm():.6e}')
        return result

    def nonlinear_normal_form(self, *, resonance_tol=1e-10, atol=1e-12, rtol=1e-9):
        """Compute the non-linear normal form in scaled phasor coordinates.

        Retain the full parametric rotation, and keep harmonics whose
        nominal homological divisor is within resonance_tol. The result
        reconstructs the projected factorisation of scaled_normalised_map.
        No further tracking is performed.
        """
        from .nonlinear_normal_form import NonlinearNormalForm

        return NonlinearNormalForm.from_factorisation(
            self.factorisation(grading='phase_space', atol=atol, rtol=rtol),
            resonance_tol=resonance_tol, atol=atol, rtol=rtol,
        )

    def twiss(
        self,
        *,
        line=None,
        at=None,
        with_progress=True
    ) -> ParametricTwiss:
        if line is None:
            line = self._line
        if line is None or self.tracked_map is None:
            raise ValueError("Twiss requires a tracked ParticlesTpsa reference")
        particle_ref = _resolve_particle_ref(line, self.particle_ref)

        lidx = self._longitudinal_indices
        rank = lidx.rank
        desc_6d = self.tracked_map.descriptor

        c0 = self._one_turn_map_result.reference_orbit
        initial_map = lidx.lift_to_6d(self.X << self.A, descriptor=desc_6d) + c0
        m = _create_map_from_initial_map(particle_ref, initial_map)

        tt = line.get_table()
        if line.tracker is None:
            line.build_tracker()

        names = list(line.element_names)
        end_name = tt.name[-1]
        if not names:
            raise ValueError("Cannot transport through an empty line.")
        if end_name in names:
            raise ValueError("Reserved endpoint name already in line.")
        names.append(end_name)

        if at is None:
            at = names
        elif isinstance(at, str):
            at = [at]
        else:
            at = list(at)
        if not at:
            raise ValueError("No observation points requested.")

        # Avoid repeated linear searches through the lattice.
        indices = {name: i for i, name in enumerate(names)}
        at_indices = sorted({indices[name] for name in at})
        at = [names[i] for i in at_indices]
        s = tt.rows[names].s

        # Always retain the initial and final linear families.
        save_indices = set(at_indices) | {0, len(names) - 1}

        momentum_as_parameter = self.method == '4d' and 'pzeta' in self.A.descriptor.param_names

        families = {}
        phases = []
        mode_indices = np.arange(0, rank, 2)
        nominal_phase = np.zeros(rank // 2)
        previous_projection = None
        with _preserve_track_flags(line):
            if self.method in ('4d', '5d', '56d'):
                line.tracker.track_flags.XS_FLAG_KILL_CAVITY_KICK = True
            if with_progress:
                _prog = progress(
                    names,
                    desc="Transporting map through lattice",
                    total=len(names)
                )
            else:
                _prog = names
            for i, name in enumerate(_prog):
                if i > 0:
                    line.track(m, ele_start=i-1, ele_stop=i)
                transported = m.to_map()

                # Only numerical information is required for
                # unwrapping the phase at intermediate locations.
                W0 = transported.evaluate_jacobian()
                projection = (
                    W0[mode_indices, mode_indices]
                    + 1j * W0[mode_indices, mode_indices + 1]
                )
                if np.any(np.abs(projection) == 0.):
                    raise ValueError(f"Mode projection vanishes at {name!r}.")
                if previous_projection is not None:
                    nominal_phase += np.angle(projection * previous_projection.conj())
                previous_projection = projection

                if i not in save_indices:
                    continue

                # Only extract the full parametric linear family
                # at requested locations and both endpoints.
                families[name] = extract_linear_family_6d(
                    transported,
                    lidx,
                    descriptor=self.centred_map.descriptor,
                    momentum_as_parameter=momentum_as_parameter,
                )
                phases.append(nominal_phase.copy())

        result = ParametricTwiss.from_families(
            families,
            s=s,
            nominal_phases=np.stack(phases, axis=-1),
            method=lidx.method,
            beta0=float(m.beta0),
            pzeta0=float(c0[5]),
        )

        degree = self.max_parameter_degree
        result.W_matrix = result.W_matrix.truncate(degree)
        result.alpha_matrix = result.alpha_matrix.truncate(degree)
        result.beta_matrix = result.beta_matrix.truncate(degree)
        result.gamma_matrix = result.gamma_matrix.truncate(degree)
        result.phase_advance = result.phase_advance.truncate(degree)
        result._full_turn_tunes = result.phase_advance[:, -1].copy()
        return result.select(at)
