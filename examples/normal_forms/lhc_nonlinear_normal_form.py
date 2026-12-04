# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #

from xtrack.normal_form import LinearNormalForm, NonlinearNormalForm

from get_lhc_lattice import generate_lhc_with_params

env, descriptor = generate_lhc_with_params('oct')
line = env.b1

nf_linear = LinearNormalForm.from_line(line, method='6d')

fact = nf_linear.factorisation()
nf = NonlinearNormalForm.from_factorisation(fact)

nf.tunes['qx']

# nf.rdts[(2,0,0,2,0,0)]
nf.transverse_rdts[(2,0,0,2)].derivative('i_mo')
