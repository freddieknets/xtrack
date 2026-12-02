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
from .linear import linear_normalise
from .parametric_twiss_table import (
    ParametricTwissTable, differentiate_delta, fractional_tunes, optics_descriptor,
    transport_families,
)
from ..general import _print
from ..line import Line, LineParticleRef, _preserve_track_flags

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
    def tracked_map(self) -> Particles | None:
        if self._one_turn_map_result is None:
            return None
        result = self._one_turn_map_result
        return result.retracked_map if result.retracked_map is not None else result.tracked_map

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
    def fractional_tunes(self) -> TpsaTensor:
        """One-turn eigenphases, without any further tracking.

        The nominal values are in [0, 1). The integer tune is not encoded
        in a one-turn map. Use twiss() or supply a numerical branch via
        tunes_at_reference() to recover it.
        """
        return fractional_tunes(self.R_matrix)

    @property
    def tunes(self) -> TpsaTensor:
        """Alias for fractional_tunes (no transport)."""
        return self.fractional_tunes

    def tunes_at_reference(self, nominal_tunes) -> TpsaTensor:
        """Choose the integer branches nearest to known nominal full tunes."""
        q = self.fractional_tunes
        ref = np.asarray(nominal_tunes, dtype=float)
        if ref.shape != q.shape:
            raise ValueError(f'Expected {q.shape} nominal tunes, got {ref.shape}')
        q.const_part = q.const_part + np.rint(ref-q.const_part)
        return q

    @property
    def qx(self):
        """Fractional horizontal tune, without transport."""
        return self.fractional_tunes[0]

    @property
    def qy(self):
        """Fractional vertical tune, without transport."""
        return self.fractional_tunes[1]

    @property
    def qs(self):
        """Positive synchrotron eigen-tune on the branch nearest zero."""
        if self.method != '6d':
            return 0.
        q = self.fractional_tunes[2]
        q.const_part -= np.rint(q.const_part)
        return abs(q)

    def chromaticity_order(self, order=1, *, beta0=None, pzeta0=None):
        """Differentiate the tune family with respect to physical delta.

        No transport is performed. A map-only normal form needs the physical
        reference beta0 (and optionally the nonzero reference pzeta0).
        """
        d = self.R_matrix.descriptor
        if self.method == '6d' or 'pzeta' not in d.var_names + d.param_names:
            raise ValueError('Chromaticity requires an independent coasting momentum')
        if beta0 is None:
            if self.particle_ref is None:
                raise ValueError('Supply beta0 for a map-only normal form')
            beta0 = float(np.asarray(self.particle_ref.beta0).reshape(-1)[0])
        if pzeta0 is None:
            pzeta0 = (0. if self._one_turn_map_result is None else
                      float(self._one_turn_map_result.reference_orbit[5]))
        p = d.param('pzeta') if 'pzeta' in d.param_names else d.var('pzeta')
        return differentiate_delta(self.fractional_tunes, p+pzeta0, beta0, order)

    @property
    def chromaticity(self):
        return self.chromaticity_order(1)

    @property
    def chromaticity2(self):
        return self.chromaticity_order(2)

    @property
    def dqx(self):
        return self.chromaticity[0]

    @property
    def dqy(self):
        return self.chromaticity[1]

    @property
    def ddqx(self):
        return self.chromaticity2[0]

    @property
    def ddqy(self):
        return self.chromaticity2[1]

    def twiss(self, *, line=None, at=None, with_progress=True,
              monitor_bytes=64*1024**2, compact=True) -> ParametricTwissTable:
        """Transport the closed orbit and linear family, using coefficient monitors.

        Optical columns are lazily calculated. Full tunes are unwrapped using
        nominal phases at all element entrances, irrespective of `at`.
        `monitor_bytes` bounds the approximate recording buffer for each batch,
        not the storage needed by the resulting TPSA columns. With compact=True
        (default) the optical series use a smaller descriptor without
        oscillatory amplitudes; use compact=False for the map descriptor.
        """
        if line is None:
            line = self._line
        if line is None or self.tracked_map is None:
            raise ValueError('Twiss requires a tracked ParticlesTpsa reference')
        particle_ref = _resolve_particle_ref(line, self.particle_ref)
        lidx = self._longitudinal_indices
        c0 = self._one_turn_map_result.reference_orbit
        initial_map = lidx.lift_to_6d(self.X << self.A,
                                     descriptor=self.tracked_map.descriptor) + c0
        m = _create_map_from_initial_map(particle_ref, initial_map)

        if line.tracker is None:
            line.build_tracker()
        tt = line.get_table()
        names = list(line.element_names) + [tt.name[-1]]
        if len(names) == 1:
            raise ValueError('Cannot transport through an empty line')
        if len(set(names)) != len(names):
            raise ValueError('Parametric Twiss currently requires unique element names')
        indices = {name: i for i, name in enumerate(names)}
        at = names if at is None else [at] if isinstance(at, str) else list(at)
        if not at:
            raise ValueError('No observation points requested')
        at_indices = sorted({indices[name] for name in at})
        save_indices = set(at_indices) | {0, len(names)-1}
        momentum_as_parameter = (self.method == '4d' and
                                 'pzeta' in self.A.descriptor.param_names)
        descriptor = self.centred_map.descriptor
        if compact:
            descriptor = optics_descriptor(descriptor, lidx.rank)
        with _preserve_track_flags(line):
            if self.method in ('4d', '5d', '56d'):
                line.tracker.track_flags.XS_FLAG_KILL_CAVITY_KICK = True
            families, phases, betas = transport_families(
                line, m, names, save_indices, lidx, descriptor,
                momentum_as_parameter=momentum_as_parameter,
                with_progress=with_progress, monitor_bytes=monitor_bytes)
        return ParametricTwissTable.from_families(
            names, tt.rows[names].s, families, phases, betas,
            at_indices=at_indices, method=self.method,
            tunes=self.fractional_tunes, pzeta0=c0[5])
