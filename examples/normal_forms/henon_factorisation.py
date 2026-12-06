# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #

"""Accelerator Hénon maps in one, two, and three canonical planes."""

import numpy as np
from madng_tpsa import Descriptor, TpsaMap
from xtrack.normal_form import DragtFinnFactorisation

desc = Descriptor(var_names=('x', 'px'), order=6)
x, px = desc.vars()

a = 0.15
quad_map = TpsaMap(x=x, px=px + a * x**2)

b = 0.03
sext_map = TpsaMap(x=x, px=px + b * x**3)

mu = 0.71
rot_map = TpsaMap(
    x = np.cos(mu) * x + np.sin(mu) * px,
    px = -np.sin(mu) * x + np.cos(mu) * px
)

m = rot_map << sext_map << quad_map
print(m.format())

fact = DragtFinnFactorisation.from_map(m)

print(fact.generators[3])  # expect a/3 x^3

print(fact.generators[4])  # expect b/4 x^4

print(fact.generators[5])  # expect 0
print(fact.generators[6])  # expect 0




# More general example
# --------------------

def henon_map(dim, order=6, a=0.15, mu=(0.71, 1.21, 0.19)):
    """Rotation after a thin cubic-potential kick; 6D is a coupled toy model."""
    if dim not in (2, 4, 6):
        raise ValueError('Choose 2, 4, or 6 dimensions')
    d = Descriptor(var_names=('x', 'px', 'y', 'py', 'zeta', 'pzeta')[:dim], order=order)
    q = d.vars()[::2]
    p = list(d.vars()[1::2])
    # f3 = a*(x^3/3 - x*y^2 + x*zeta^2/2), keeping existing planes.
    p[0] += a*q[0]**2
    if dim >= 4:
        p[0] -= a*q[1]**2
        p[1] -= 2*a*q[0]*q[1]
    if dim == 6:
        p[0] += a*q[2]**2/2
        p[2] += a*q[0]*q[2]
    components = []
    for qi, pi, angle in zip(q, p, mu):
        c, s = np.cos(angle), np.sin(angle)
        components.extend((c*qi + s*pi, -s*qi + c*pi))
    return TpsaMap(components)


for dim in (2, 4, 6):
    m = henon_map(dim)
    for turns in (1, 3):
        mt = m.composition_power(turns)
        fact = DragtFinnFactorisation.from_map(mt)
        print(f'{dim}D, {turns} turns: reconstruction L1 = '
                f'{(fact.reconstruct() - mt).norm():.3e}')
        for degree, generator in fact.generators.items():
            print(f'  f{degree}: L1 = {generator.norm():.3e}, '
                    f'projection = {fact.projection_errors[degree]:.3e}')
