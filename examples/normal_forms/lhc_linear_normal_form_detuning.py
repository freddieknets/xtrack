# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #

from math import factorial
import numpy as np
from numpy.polynomial import Polynomial
import matplotlib.pyplot as plt

from madng_tpsa import TpsaTensor

import xtrack as xt
from xtrack.normal_form import LinearNormalForm

env = xt.load('lhc_2026_15cm.json')
line = env.b1

normal = LinearNormalForm.from_line(line, method='4d', momentum_as_parameter=True)
tw = normal.twiss()

print(tw.qx.format(coeff_spec='.5g'))
print(tw.qy.format(coeff_spec='.5g'))

# We can change variables from pzeta to delta.
# The new var_name in the new descriptor is inferred
# from the variable name in the function signature.
def pzeta_from_delta(delta):
    b0 = line.particle_ref.beta0[0]
    u = 2*delta + delta**2
    return u / (1 + np.sqrt(1 + b0**2 * u))
print(tw.qx.change_basis({'pzeta': pzeta_from_delta}).format(coeff_spec='.5g'))
print(tw.qy.change_basis({'pzeta': pzeta_from_delta}).format(coeff_spec='.5g'))


# The same calculation in MAD-NG:
mad = line.to_madng(sequence_name='seq')
mad.send(f'''
    local damap, twiss, track in MAD
    local normal in MAD.gphys

    local tw = twiss {{sequence=seq, nocavity=true, mapdef=1}}
    local X0 = damap {{nv=6, mo=6}}
    X0:set0({{tw.x[1], tw.px[1], tw.y[1], tw.py[1], tw.t[1], tw.pt[1]}})
    local _, flow = track {{sequence=seq, X0=X0, nocavity=true, save=false}}
    local nf = normal(flow[1]):analyse('anh')
    local qx, qy = {{tw.q1}}, {{tw.q2}}

    for n=1,6 do
        qx[n+1] = nf:dq1{{n}}
        qy[n+1] = nf:dq2{{n}}
    end
    py:send(qx, true)
    py:send(qy, true)
''')
qx_mad = Polynomial([v/factorial(n) for n, v in enumerate(mad.recv())], symbol='pζ')
qy_mad = Polynomial([v/factorial(n) for n, v in enumerate(mad.recv())], symbol='pζ')

print(qx_mad)
print(qy_mad)


# Comparison
qx_new = TpsaTensor([tw.qx])
qy_new = TpsaTensor([tw.qy])
pzeta = np.linspace(-1, 1, 200)
qx_xt = [qx_new.evaluate(var_values=[0,0,0,0], param_values=[1.e-3*pp])[0] for pp in pzeta]
qy_xt = [qy_new.evaluate(var_values=[0,0,0,0], param_values=[1.e-3*pp])[0] for pp in pzeta]

fig, ax = plt.subplots(2, 2, figsize=(12,8))
ax[0][0].plot(pzeta, qx_mad(1.e-3*pzeta), label='MAD-NG')
ax[0][0].plot(pzeta, qx_xt, label='Xtrack')
ax[0][1].plot(pzeta, qy_mad(1.e-3*pzeta), label='MAD-NG')
ax[0][1].plot(pzeta, qy_xt, label='Xtrack')
ax[1][0].plot(pzeta, np.abs(qx_xt - qx_mad(1.e-3*pzeta)))
ax[1][1].plot(pzeta, np.abs(qy_xt - qy_mad(1.e-3*pzeta)))
ax[0][0].set_xlabel('pζ [1e-3]')
ax[0][1].set_xlabel('pζ [1e-3]')
ax[1][0].set_xlabel('pζ [1e-3]')
ax[1][1].set_xlabel('pζ [1e-3]')
ax[0][0].set_ylabel('Qx')
ax[0][1].set_ylabel('Qy')
ax[1][0].set_ylabel('|Qx(Xtrack) - Qx(MAD-NG)|')
ax[1][1].set_ylabel('|Qy(Xtrack) - Qy(MAD-NG)|')
ax[0][0].legend()
ax[0][1].legend()
ax[1][0].set_yscale('log')
ax[1][1].set_yscale('log')
plt.tight_layout()
plt.show()
