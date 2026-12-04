# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #

"""Physical (unscaled) observables of a phasor normal form."""

from __future__ import annotations

from math import prod
from types import MappingProxyType

import numpy as np

from madng_tpsa import Descriptor, TpsaTensor

from .linear import rescale_arguments


def action_descriptor(nf):
    """Actions J=(q*q+p*p)/2, with the original parameter names and caps.

    In 56D keep pzeta as a spectator variable, not a new external knob.
    The descriptor has room for every represented monomial after collapsing
    each phasor pair to one action. It is not a weighted-degree descriptor:
    the source map still limits which mixed action/parameter orders are known.
    """
    d = nf.normal_map.descriptor
    rank = 4 if nf.factorisation.method == '56d' else d.num_vars
    names = ('Jx', 'Jy', 'Js')[:rank//2]
    tail = d.var_names[rank+1:] if rank < d.num_vars else ()
    order = d.order + 1
    caps = (order//2,) * len(names)
    if tail:
        caps += (d.max_orders[rank+1] + 1,)
    return Descriptor(var_names=names + tail, order=order,
                      param_names=d.param_names, param_order=d.param_order,
                      max_orders=caps + d.max_orders[d.num_vars:])


def _physical_terms(nf, generators):
    """Yield (phasor powers, spectator powers, physical coefficient).

    D.T @ S @ D = a**2 S, hence f_phys(z) = a**2 f_scaled(D^-1 z).
    The sparse traversal is needed only for changing monomial exponents;
    differentiation, logarithms and substitutions remain native TPSA ops.
    """
    d = nf.normal_map.descriptor
    rank = 4 if nf.factorisation.method == '56d' else d.num_vars
    scales = nf.argument_scales
    names = d.var_names + d.param_names
    inverse = tuple(1. / scales[name] for name in names)
    a2 = nf.coordinate_scale**2
    for f in generators.values():
        for mono, value in f.monomial_coeffs(tol=0.).items():
            if rank < d.num_vars and mono[rank]:
                raise ValueError('Coasting Hamiltonians must be independent of zeta.')
            tail = mono[rank+1:] if rank < d.num_vars else mono[rank:]
            weight = a2 * prod(s**p for s, p in zip(inverse, mono, strict=True) if p)
            yield mono[:rank], tail, value * weight


def _is_action(powers):
    return powers[::2] == powers[1::2]


def action_hamiltonian(nf, *, require_integrable=False):
    """Action projection of the nonlinear normal generators in physical units."""
    d = nf.action_descriptor
    result = d.complex_zero()
    coeffs = {}
    for powers, tail, value in _physical_terms(nf, nf.normal_generators):
        if not _is_action(powers):
            if require_integrable:
                raise ValueError('Resonant normal form has no action-only tune polynomial.')
            continue
        # h+ h- = 2 J, with the Forest/MAD-NG phasor convention.
        exponents = powers[::2]
        mono = exponents + tail
        coeffs[mono] = coeffs.get(mono, 0.) + value * 2**sum(exponents)
    result.update(coeffs)
    return result.real()


def linear_tunes(nf):
    """Fractional linear tunes, including represented spectator dependence."""
    m = nf.factorisation.linear_map
    d = m.descriptor
    ad = nf.action_descriptor
    rank = 4 if nf.factorisation.method == '56d' else d.num_vars
    names = ('qx', 'qy', 'qs')[:rank//2]
    scales = {name: nf.argument_scales[name]
              for name in ad.var_names[rank//2:] + ad.param_names}
    result = []
    # Multiplication by h+ in the map consumes one order. Do not retain
    # spurious higher orders from the logarithm of a truncated eigenvalue.
    for i in range(0, rank, 2):
        eigenvalue = m.flat[i].derivative(i+1).homogeneous(0, wrt=d.var_names[:rank])
        eigenvalue = eigenvalue.change_descriptor(ad, truncation_order=ad.order)
        q = (-eigenvalue.log().imag() / (2*np.pi)).truncate(min(d.order-1, ad.order))
        q.const_part = q.const_part % 1.
        result.append(q)
    values = rescale_arguments(TpsaTensor(result), scales, inverse=True)
    return MappingProxyType(dict(zip(names, values.flat, strict=True)))


def tune_polynomials(nf):
    """Full represented action-dependent tunes; undefined on resonant terms."""
    h = action_hamiltonian(nf, require_integrable=True)
    result = {}
    tunes = nf.linear_tunes
    for action, (name, q) in zip(h.descriptor.var_names[:len(tunes)], tunes.items(), strict=True):
        # madng-tpsa uses V_f = -S grad(f), so h+ advances by +i dH/dJ.
        result[name] = q - h.derivative(action) / (2*np.pi)
    return MappingProxyType(result)


def rdt_coefficients(nf, generators, *, resonant=False):
    """Complex spectator TPSAs indexed by the full phasor exponent tuple.

    Use the shared action descriptor; the coefficient TPSAs are independent
    of the action variables. In 56D they may depend on conserved pzeta.
    With resonant=True omit the action monomials of the normal Hamiltonian.
    """
    d = nf.action_descriptor
    groups = {}
    for powers, tail, value in _physical_terms(nf, generators):
        if resonant and _is_action(powers):
            continue
        mono = (0,) * (len(powers)//2) + tail
        coefficients = groups.setdefault(powers, {})
        coefficients[mono] = coefficients.get(mono, 0.) + value
    result = {}
    for powers, coefficients in groups.items():
        term = d.complex_zero()
        term.update(coefficients)
        result[powers] = term
    return MappingProxyType(result)
