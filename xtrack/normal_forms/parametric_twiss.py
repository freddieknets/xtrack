# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
from madng_tpsa import TpsaTensor

from .longitudinal import MapLongitudinalIndices


@dataclass(slots=True)
class ParametricTwiss:
    name: tuple[str, ...]
    method: MapLongitudinalIndices
    s: np.ndarray
    orbit: TpsaTensor                 # (map_size, nlocations), Tpsa
    W_matrix: TpsaTensor              # (rank, rank, nlocations), Tpsa
    alpha_matrix: TpsaTensor          # (physical_plane, mode, nlocations), Tpsa
    beta_matrix: TpsaTensor
    gamma_matrix: TpsaTensor
    phase_advance: TpsaTensor         # (mode, nlocations), Tpsa, in turns
    beta0: float | None = None
    pzeta0: float = 0.
    # Caches
    _phase_matrix: TpsaTensor | None = field(default=None, init=False, repr=False)
    _A_matrix: TpsaTensor | None = field(default=None, init=False, repr=False)
    _full_turn_tunes: TpsaTensor | None = field(default=None, init=False, repr=False)
    _dispersion: TpsaTensor | None = field(default=None, init=False, repr=False)
    _dispersion2: TpsaTensor | None = field(default=None, init=False, repr=False)
    _chroma: TpsaTensor | None = field(default=None, init=False, repr=False)
    _chroma2: TpsaTensor | None = field(default=None, init=False, repr=False)

    @classmethod
    def from_maps(
        cls,
        transported_maps,
        *,
        s,
        rank=6,
        momentum_index=None,
        nominal_phases=None,
        method='6d',
        beta0=None,
        pzeta0=0.,
    ):
        """Build from an ordered dict of maps, with the start map first.

        The names correspond to the start of the element when maps were saved.
        """
        families = {
            name: extract_linear_family(m, rank=rank, momentum_index=momentum_index)
            for name, m in transported_maps.items()
        }
        return cls.from_families(
            families,
            s=s,
            nominal_phases=nominal_phases,
            method=method,
            beta0=beta0,
            pzeta0=pzeta0
        )

    @classmethod
    def from_families(
        cls,
        families,
        *,
        s,
        nominal_phases=None,
        method='6d',
        beta0=None,
        pzeta0=0.,
    ):
        names = tuple(families)
        if not names:
            raise ValueError("No transported linear families.")
        orbit = np.stack([families[name][0] for name in names], axis=-1)
        w = np.stack([families[name][1] for name in names], axis=-1)
        alpha, beta, gamma = _twiss_matrices(w)
        phases = _parametric_phases(w, nominal_phases=nominal_phases) / (2 * np.pi)
        return cls(
            names,
            method,
            s,
            TpsaTensor(orbit),
            TpsaTensor(w),
            TpsaTensor(alpha),
            TpsaTensor(beta),
            TpsaTensor(gamma),
            TpsaTensor(phases),
            beta0=beta0,
            pzeta0=pzeta0,
        )

    def __getattr__(self, name: str):
        if len(name) >= 3 and name[:3] in ('alf', 'bet', 'gam'):
            return self._get_coupled_optical(name)
        if name in ('x', 'px', 'y', 'py'):
            return getattr(self.orbit, name)
        if name in ('zeta', 'pzeta', 'ptau', 'delta'):
            if self.method != '6d':
                raise NotImplementedError  # TODO: check what regular twiss4d outputs
                raise ValueError("No longitudinal mode in 4D twiss!")
            return getattr(self.orbit, name)

    def _get_coupled_optical(self, name):
        # Mais–Ripken coupled optical functions
        typ = name[:3]
        match typ:
            case 'alf':
                mat = self.alpha_matrix
            case 'bet':
                mat = self.beta_matrix
            case 'gam':
                mat = self.gamma_matrix
        plane = name[3]
        match plane:
            case 'x':
                idx1 = 0
                idx2 = 0
            case 'y':
                idx1 = 1
                idx2 = 1
            case 's':
                if self.method != '6d':
                    raise NotImplementedError  # TODO: check what regular twiss4d outputs
                    raise ValueError("No longitudinal mode in 4D twiss!")
                idx1 = 2
                idx2 = 2
        if name[-1] in ('1', '2', '3'):
            idx2 = int(name[-1]) - 1
            if idx2 == 2 and self.method != '6d':
                raise NotImplementedError  # TODO: check what regular twiss4d outputs
                raise ValueError("No longitudinal mode in 4D twiss!")
        print(f"Retrieving {name} [{idx1}, {idx2}]")
        return mat[idx1, idx2]

    @property
    def descriptor(self):
        return self.orbit.descriptor

    @property
    def rank(self):
        return self.W_matrix.shape[0]

    @property
    def mux(self):
        return self.phase_advance[0]

    @property
    def muy(self):
        return self.phase_advance[1]

    @property
    def muzeta(self):
        return self.phase_advance[2] if self.phase_advance.shape[0] == 3 else None

    @property
    def qx(self):
        """Full-turn tunesif available, otherwise the last phase."""
        if self._full_turn_tunes is not None:
            return self._full_turn_tunes[0]
        return self.phase_advance[:, -1, 0]

    @property
    def qy(self):
        """Full-turn tune if available, otherwise the last phase."""
        if self._full_turn_tunes is not None:
            return self._full_turn_tunes[1]
        return self.phase_advance[:, -1, 1]

    @property
    def qs(self):
        """Full-turn tunes if available, otherwise the last phase."""
        if self.method != '6d':
            return 0
        if self._full_turn_tunes is not None:
            return self._full_turn_tunes[2]
        return self.phase_advance[:, -1, 2]

    @property
    def dqx(self):
        if self.method == '6d':
            raise ValueError("Chromaticity not expressed in 6D")
        return self.chromaticity[0]

    @property
    def dqy(self):
        if self.method == '6d':
            raise ValueError("Chromaticity not expressed in 6D")
        return self.chromaticity[1]

    @property
    def ddqx(self):
        if self.method == '6d':
            raise ValueError("Chromaticity not expressed in 6D")
        return self.chromaticity2[0]

    @property
    def ddqy(self):
        if self.method == '6d':
            raise ValueError("Chromaticity not expressed in 6D")
        return self.chromaticity2[1]

    @property
    def dx(self):
        return self.dispersion[0]

    @property
    def dpx(self):
        return self.dispersion[1]

    @property
    def dy(self):
        return self.dispersion[2]

    @property
    def dpy(self):
        return self.dispersion[3]

    @property
    def ddx(self):
        return self.dispersion2[0]

    @property
    def ddpx(self):
        return self.dispersion2[1]

    @property
    def ddy(self):
        return self.dispersion2[2]

    @property
    def ddpy(self):
        return self.dispersion2[3]

    @property
    def dmux(self):
        return self._differentiate_delta(self.mux)

    @property
    def dmuy(self):
        return self._differentiate_delta(self.muy)

    @property
    def dbetx(self):
        return self._differentiate_delta(self.betx)

    @property
    def dbety(self):
        return self._differentiate_delta(self.bety)

    @property
    def dalfx(self):
        return self._differentiate_delta(self.alfx)

    @property
    def dalfy(self):
        return self._differentiate_delta(self.alfy)

    @property
    def bx_chrom(self):
        return self.dbetx / self.betx

    @property
    def by_chrom(self):
        return self.dbety / self.bety

    @property
    def ax_chrom(self):
        return self.dalfx - self.alfx * self.bx_chrom

    @property
    def ay_chrom(self):
        return self.dalfy - self.alfy * self.by_chrom

    @property
    def wx_chrom_squared(self):
        return self.ax_chrom**2 + self.bx_chrom**2

    @property
    def wy_chrom_squared(self):
        return self.ay_chrom**2 + self.by_chrom**2

    @property
    def wx_chrom(self):
        return _sqrt_tensor(self.wx_chrom_squared)

    @property
    def wy_chrom(self):
        return _sqrt_tensor(self.wy_chrom_squared)

    @property
    def dispersion(self):
        """Transverse dispersion with respect to physical delta.

        Shape: (4, n_locations).
        """
        if self.rank != 6:
            raise ValueError("Momentum dependence is unavailable.")
        if self._dispersion is None:
            if self.has_momentum_family:
                self._dispersion = self._differentiate_delta(self.orbit[:4])
            W = self.W_matrix
            components = []
            for i in range(4):
                for s in range(len(self.name)):
                    det = W[4, 4, s] * W[5, 5, s] - W[4, 5, s] * W[5, 4, s]
                    if abs(det.const_part) < 1e-14:
                        raise ValueError(f"Singular longitudinal projection at {self.name[s]!r}.")
                    numerator = W[i, 5, s] * W[4, 4, s] - W[i, 4, s] * W[4, 5, s]
                    rvv = self._rvv(self.orbit[5, s])
                    components.append(rvv * numerator / det)
            self._dispersion = TpsaTensor(components, shape=(4, len(self.name)))
        return self._dispersion

    @property
    def dispersion2(self):
        if self._dispersion2 is None:
            self._dispersion2 = self._differentiate_delta(self.orbit[:4], order=2)
        return self._dispersion2

    def dispersion_order(self, order):
        return self._differentiate_delta(self.orbit[:4], order=order)

    @property
    def chromaticity(self):
        if self._chroma is None:
            self._chroma = self._differentiate_delta(self.tunes)
        return self._chroma

    @property
    def chromaticity2(self):
        if self._chroma2 is None:
            self._chroma2 = self._differentiate_delta(self.tunes, order=2,)
        return self._chroma2

    def chromaticity_order(self, order):
        return self._differentiate_delta(self.tunes, order=order)

    @property
    def chromatic_beta_matrix(self):
        return self._differentiate_delta(self.beta_matrix)

    @property
    def chromatic_alpha_matrix(self):
        return self._differentiate_delta(self.alpha_matrix)

    @property
    def chromatic_gamma_matrix(self):
        return self._differentiate_delta(self.gamma_matrix)

    @property
    def phase_matrix(self):
        """Block-diagonal rotation from start to each observation point."""
        if self._phase_matrix is None:
            rank, _, count = self.W_matrix.shape
            rot = np.empty((rank, rank, count), dtype=object)
            for s in range(count):
                d = self.W_matrix[0, 0, s].descriptor
                for i in range(rank):
                    for j in range(rank):
                        rot[i, j, s] = d.zero()
                for k in range(rank // 2):
                    mu = 2 * np.pi * self.phase_advance[k, s]
                    c, ss = np.cos(mu), np.sin(mu)
                    i = 2 * k
                    rot[i, i, s] = c
                    rot[i, i + 1, s] = ss
                    rot[i + 1, i, s] = -ss
                    rot[i + 1, i + 1, s] = c
            self._phase_matrix = TpsaTensor(rot)
        return self._phase_matrix

    @property
    def A_matrix(self):
        """Local phase-gauged normalisation W(s) @ phase_matrix(s)^-1."""
        if self._A_matrix is None:
            rank, _, count = self.W_matrix.shape
            out = np.empty(self.W_matrix.shape, dtype=object)
            rotations = self.phase_matrix
            for s in range(count):
                for k in range(rank // 2):
                    j = 2 * k
                    c = rotations[j, j, s]
                    ss = rotations[j, j + 1, s]
                    for i in range(rank):
                        u = self.W_matrix[i, j, s]
                        v = self.W_matrix[i, j + 1, s]
                        out[i, j, s] = u * c + v * ss
                        out[i, j + 1, s] = -u * ss + v * c
            self._A_matrix = TpsaTensor(out)
        return self._A_matrix

    def select(self, at):
        indices = {name: i for i, name in enumerate(self.name)}
        ii = [indices[name] for name in at]
        result = type(self)(
            tuple(at),
            self.method,
            self.s[..., ii],
            self.orbit[..., ii],
            self.W_matrix[..., ii],
            self.alpha_matrix[..., ii],
            self.beta_matrix[..., ii],
            self.gamma_matrix[..., ii],
            self.phase_advance[..., ii],
        )
        if self._full_turn_tunes is not None:
            result._full_turn_tunes = self._full_turn_tunes.copy()
        return result

    def beam_covariance(self, emittances):
        """Covariance for independent normal modes.

        Emittances must be geometric canonical emittances.
        """
        rank = self.rank
        if len(emittances) != rank // 2:
            raise ValueError("One emittance per mode is required.")
        components = []
        for i in range(rank):
            for j in range(rank):
                for s in range(len(self.name)):
                    value = self.descriptor.zero()
                    for mode, emit in enumerate(emittances):
                        k = 2 * mode
                        value += emit * (self.W_matrix[i, k, s] * self.W_matrix[j, k, s]
                                    + self.W_matrix[i, k+1, s] * self.W_matrix[j, k+1, s])
                    components.append(value)
        return TpsaTensor(components, shape=(rank, rank, len(self.name)))

    @property
    def has_momentum_family(self):
        d = self.descriptor
        return self.rank == 4 and ('pzeta' in d.var_names or 'pzeta' in d.param_names)

    def _momentum_argument(self):
        if not self.has_momentum_family:
            raise ValueError(
                "No independent conserved momentum argument. "
                "Use 4D with momentum_as_parameter=True, "
                "5D, or 56D."
            )
        d = self.descriptor
        if 'pzeta' in d.param_names:
            return d.param('pzeta')
        return d.var('pzeta')

    def _rvv(self, pzeta):
        if self.beta0 is None:
            raise ValueError("Reference beta0 is required.")
        b2 = self.beta0**2
        return np.sqrt(1 + 2*pzeta + b2*pzeta**2) / (1 + b2*pzeta)

    def _differentiate_delta(self, value, order=1):
        """Differentiate a coasting-beam family with respect to delta."""
        pzeta = self.pzeta0 + self._momentum_argument()
        rvv = self._rvv(pzeta)
        result = value
        for _ in range(order):
            if isinstance(result, TpsaTensor):
                result = result.partial_derivative('pzeta') * rvv
            else:
                result = result.derivative('pzeta') * rvv
        return result


def extract_linear_family(transported_map, rank: int, momentum_index: int | None = None):
    """Return orbit(k), W(k)=dT/du at u=0. Retain external parameters,
    and for coasting systems retain the conserved momentum as an independent
    variable. No nonlinear-amplitude dependence remains in W.
    """
    d = transported_map.descriptor
    substitutions = {name: 0. for i, name in enumerate(d.var_names) if i != momentum_index}
    orbit_map = transported_map.substitute(**substitutions)
    jac = transported_map.jacobian().substitute(**substitutions)
    orbit = list(orbit_map.components)
    w = np.empty((rank, rank), dtype=object)
    for i in range(rank):
        for j in range(rank):
            w[i, j] = jac[i, j]
    return orbit, w


def extract_linear_family_6d(
    transported_map,
    lidx,
    descriptor,
    *,
    momentum_as_parameter=False,
):
    """Extract reduced optics directly from a transported 6D map.

    Retains only the closed orbit and the linear oscillatory
    family, without constructing an intermediate reduced map.
    """
    src = transported_map.descriptor
    dst = descriptor
    rank = lidx.rank
    keep_momentum = lidx.method in ('5d', '56d') or momentum_as_parameter
    src_names = src.var_names + src.param_names
    dst_names = dst.var_names + dst.param_names
    # In 4D, this also maps pzeta from variable to parameter.
    index_map = [src_names.index(name) for name in dst_names]
    orbit = [dst.zero() for _ in range(lidx.map_size)]
    w = np.empty((rank, rank), dtype=object)
    for i in range(rank):
        for j in range(rank):
            w[i, j] = dst.zero()
    for i, ic in enumerate(lidx._selector):
        component = transported_map.components[ic]
        for mono, coeff in component.monomial_coeffs(tol=0.).items():
            amplitude_degree = sum(mono[:rank])
            # No nonlinear oscillatory dependence is needed.
            if amplitude_degree > 1:
                continue
            # Evaluate omitted longitudinal variables at zero.
            if rank == 4 and mono[4]:
                continue
            if rank == 4 and not keep_momentum and mono[5]:
                continue
            target = tuple(mono[j] for j in index_map)
            if amplitude_degree == 0:
                if not dst.is_valid_monomial(target):
                    raise ValueError(f"Invalid orbit monomial: {target}")
                orbit[i].set(target, coeff)
                continue
            # Only the oscillatory rows contribute to W.
            if i >= rank:
                continue
            j = next(j for j in range(rank) if mono[j])
            power = list(target)
            power[j] -= 1
            power = tuple(power)
            if not dst.is_valid_monomial(power):
                raise ValueError(f"Invalid Jacobian monomial: {power}")
            w[i, j].set(power, coeff)
    return orbit, w


def _twiss_matrices(w):
    """Mais-Ripken contributions per physical plane and eigenmode."""
    rank, _, count = w.shape
    modes = rank // 2
    alpha = np.empty((modes, modes, count), dtype=object)
    beta = np.empty_like(alpha)
    gamma = np.empty_like(alpha)
    for i in range(modes):
        for j in range(modes):
            x, p = 2 * i, 2 * i + 1
            u, v = 2 * j, 2 * j + 1
            for s in range(count):
                xu, xv = w[x, u, s], w[x, v, s]
                pu, pv = w[p, u, s], w[p, v, s]
                alpha[i, j, s] = -(xu * pu + xv * pv)
                beta[i, j, s] = xu * xu + xv * xv
                gamma[i, j, s] = pu * pu + pv * pv
    return alpha, beta, gamma


def _parametric_phases(w, nominal_phases=None):
    """Continuous nominal phase, TPSA perturbation about each nominal phase.

    Fix each mode's gauge using its physical position coordinate (x, y, zeta).
    This requires a nonzero projection of the mode into that coordinate at
    every observation point. For strongly coupled systems, a more sophisticated
    continuously transported phase gauge is needed.

    nominal_phases, if supplied, contains the independently
    unwrapped nominal phases in radians.
    """
    rank, _, count = w.shape
    nm = rank // 2
    out = np.empty((nm, count), dtype=object)

    if nominal_phases is not None:
        nominal_phases = np.asarray(nominal_phases)
        if nominal_phases.shape != (nm, count):
            raise ValueError("Invalid nominal phase array shape.")

    for j in range(nm):
        row, col = 2 * j, 2 * j
        a0 = w[row, col, 0]
        b0 = w[row, col + 1, 0]
        principal = np.empty(count, dtype=float)
        raw = []
        for s in range(count):
            a = w[row, col, s]
            b = w[row, col + 1, s]
            real = a * a0 + b * b0
            imag = b * a0 - a * b0
            principal[s] = np.arctan2(float(imag.const_part), float(real.const_part))
            raw.append((real, imag))

        if nominal_phases is None:
            unwrapped = np.unwrap(principal)
        else:
            unwrapped = nominal_phases[j]

        for s, (real, imag) in enumerate(raw):
            theta0 = principal[s]
            ct, st = np.cos(theta0), np.sin(theta0)
            numerator = imag * ct - real * st
            denominator = real * ct + imag * st
            if float(denominator.const_part) <= 1e-24:
                raise ValueError(f"Mode {j} projection vanishes at location {s}.")
            delta = np.arctan(numerator / denominator)
            # The nominal phase was determined independently.
            delta.const_part = 0.
            out[j, s] = real.descriptor.constant(float(unwrapped[s])) + delta

    return out


def _sqrt_tensor(tensor):
    return TpsaTensor([np.sqrt(t) for t in tensor.flat], shape=tensor.shape)
