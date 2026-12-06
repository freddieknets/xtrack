# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #

import numpy as np
from numpy.polynomial import Polynomial
import matplotlib.pyplot as plt

from madng_tpsa import Descriptor
import xtrack as xt
from xtrack.tpsa import COORDS
from xtrack.normal_form import NonlinearNormalForm

env = xt.load('lhc_2026_15cm.json')
line = env.b1

descriptor = Descriptor(var_names=COORDS, order=6, param_names=['k'], param_order=3)
env.vars['dkod.a12b1'] = descriptor.param('k')  # Promote the variable to a TPSA parameter
env.vars['kod.a12b1'] += env.vars['dkod.a12b1']

normal = NonlinearNormalForm.from_line(line, method='6d')

for rdt in ['f3000', 'f2002', 'f4000', 'f1300']:
    tup = tuple(int(ii) for ii in rdt[1:]) + (0, 0)
    print(f"{rdt} = {normal.rdts[tup].format()}")

# Example derivative
print(normal.rdts[(2,0,0,2,0,0)].derivative('k').const_part)


# RDTs from MAD-NG:
rdt_names = ['f3000', 'f1200', 'f1020', 'f0120', 'f0111', 'f2002', 'f4000', 'f1300']
t0 = time.time()
tw_ng = line.madng_twiss(rdts=rdt_names)
print(f"Calculated MAD-NG RDTs (no parameters) in {time.time()-t0:.3}s")



# The same calculation in MAD-NG:
import numpy as np
from numpy.polynomial import Polynomial
import xtrack as xt
env = xt.load('lhc_2026_15cm.json')
line = env.b1
mad = line.to_madng(sequence_name='seq')
mad.send("""
    local damap, track, twiss in MAD
    local normal in MAD.gphys
    local tw = twiss {sequence=seq, nocavity=false, mapdef=1, method=4, nslice=3}
    local X0 = damap {nv=6, mo=6, np=1, po=3, pn={'k'}}
    MADX.kod_a12b1 = MADX.kod_a12b1 + X0.k

    X0.x  = X0.x  + tw.x[1]
    X0.px = X0.px + tw.px[1]
    X0.y  = X0.y  + tw.y[1]
    X0.py = X0.py + tw.py[1]
    X0.t  = X0.t  + tw.t[1]
    X0.pt = X0.pt + tw.pt[1]

    local _, flow = track {sequence=seq, X0=X0, nocavity=false, method=4, nslice=3, save=false}
    local nf = normal(flow[1]):analyse('gnf')

    for _, rdt in ipairs({'3000', '2002', '4000', '1300'}) do
        local degree = 0
        for i=1,4 do
            degree = degree + tonumber(rdt:sub(i,i))
        end
        local coeffs = {}
        for n=0,math.min(3,6-degree) do
            local c = nf:gnfu(rdt, 1, n)
            coeffs[#coeffs+1] = c.re
            coeffs[#coeffs+1] = c.im
        end
        py:send(coeffs, true)
    end
""")

# Reconstruct the complex polynomials in Python
rdts = {}
for rdt in ['f3000', 'f2002', 'f4000', 'f1300']:
    coeffs = np.asarray(mad.recv()).reshape(-1, 2)
    coeffs = coeffs[:, 0] + 1j * coeffs[:, 1]
    rdts[rdt] = Polynomial(coeffs, symbol='k')
    print(f"{rdt} = {rdts[rdt]}")

# Example derivative
print(rdts['f2002'].deriv()(0))
