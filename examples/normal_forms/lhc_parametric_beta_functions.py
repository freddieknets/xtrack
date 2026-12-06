# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #

import numpy as np
import matplotlib.pyplot as plt

from madng_tpsa import Descriptor
import xtrack as xt
from xtrack.tpsa import COORDS
from xtrack.normal_form import LinearNormalForm

env = xt.load('lhc_2026_15cm.json')
line = env.b1

descriptor = Descriptor(var_names=COORDS, order=6, param_names=['k'], param_order=1)
env.vars['dkqt.12r1'] = descriptor.param('k')  # Promote the variable to a TPSA parameter
env.ref['mqt.12r1.b1'].k1 += env.ref['dkqt.12r1']

normal = LinearNormalForm.from_line(line, method='6d')
tw = normal.twiss()
print(tw.betx)
print(tw.betx.partial_derivative('k').const_part)


# The same calculation in MAD-NG:
import xtrack as xt
env = xt.load('lhc_2026_15cm.json')  # Need to reload - TPSA knob will break otherwise
line = env.b1
env.vars['dkqt.12r1'] = 0
env.ref['mqt.12r1.b1'].k1 += env.ref['dkqt.12r1']
mad = line.to_madng(sequence_name='seq')
mad.send("""
    local X0 = MAD.damap {
        nv = 6,
        mo = 6,
        np = 1,
        po = 1,
        pn = {'k'},
    }
    MADX.dkqt_12r1 = X0.k
    tw, flw = MAD.twiss {
        sequence = seq,
        X0 = X0,
        nocavity = false,
        implicit = true,
        misalign = true,
        trkopt = {'beta11_1'},
    }
""")
tw_ng = mad.tw.to_df(columns=['name', 's', 'beta11', 'beta11_1'])
print(tw_ng['beta11'].to_numpy())
print(tw_ng['beta11_1'].to_numpy()[:-1])


# Comparison plot
fig, ax = plt.subplots(2, 1, figsize=(12,7))
ax[0].plot(tw_ng['s'].to_numpy(), tw_ng['beta11_1'].to_numpy(), label='MAD-NG')
ax[0].plot(tw.s, tw.betx.partial_derivative('k').const_part, label='Xtrack')
ax[1].plot(tw.s, np.abs(tw.betx.partial_derivative('k').const_part - tw_ng['beta11_1'].to_numpy()[:-1])/tw_ng['beta11_1'].to_numpy()[:-1])
ax[0].set_xlabel('s [m]')
ax[1].set_xlabel('s [m]')
ax[0].set_ylabel('dßx/dk')
ax[1].set_ylabel('relative difference')
ax[0].legend()
ax[1].set_yscale('log')
fig.set_title('Linear normal form — parametric beta functions')
plt.tight_layout()
plt.show()
