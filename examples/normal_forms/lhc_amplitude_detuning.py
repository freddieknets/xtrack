# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #

from math import factorial
import numpy as np
from sympy import Poly, symbols, lambdify
import matplotlib.pyplot as plt

import xtrack as xt
from xtrack.normal_form import NonlinearNormalForm

env = xt.load('lhc_2026_15cm.json')
line = env.b1

normal = NonlinearNormalForm.from_line(line, method='6d')

print(normal.tunes['qx'])

# Example derivative
print(normal.tunes['qx'].derivative('Jx', 'Jy').const_part)

# Compare to amplitude detuning from finite-differences:
det = line.get_amplitude_detuning_coefficients(num_turns=1028, a0_sigmas=0.5, a1_sigmas=1., a2_sigmas=2.)
print(f"Finite-diff: dQx/dJx = {det['det_xx']:+.6g} and dQx/dJy = {det['det_xy']:+.6g}")
print(f"Normal Form: Qx = {normal.tunes['qx'].format()}")
print(f"Finite-diff: dQy/dJx = {det['det_yx']:+.6g} and dQy/dJy = {det['det_yy']:+.6g}")
print(f"Normal Form: Qy = {normal.tunes['qy'].format()}")


# The same calculation in MAD-NG:
mad = line.to_madng(sequence_name='seq')
mad.send(f'''
    local damap, track, twiss in MAD
    local normal in MAD.gphys
    local tw = twiss {{sequence=seq, mapdef=1, nocavity=false, method=4, nslice=3}}
    local X0 = damap {{nv=6, mo=6}}
    local _, flow = track {{sequence=seq, X0=X0, nocavity=false, method=4, nslice=3,
        O0={{x=tw.x[1], px=tw.px[1], y=tw.y[1], py=tw.py[1], t=tw.t[1], pt=tw.pt[1]}}
    }}

    nf = normal(flow[1]):analyse('anh')
    assert(nf.rk == 6, "Expected a 6D normal form")
    local qx, qy, qs = {{nf:q1()}}, {{nf:q2()}}, {{nf:q3()}}
    qx[1] = nf:q1() + math.floor(tw.q1 - nf:q1() + 0.5)
    qy[1] = nf:q2() + math.floor(tw.q2 - nf:q2() + 0.5)
    for n=1,2 do
        for i=n,0,-1 do
            for j=n-i,0,-1 do
                local k = n-i-j
                qx[#qx+1] = nf:anhx {{i,j,k}}
                qy[#qy+1] = nf:anhy {{i,j,k}}
                qs[#qs+1] = nf:anht {{i,j,k}}
            end
        end
    end
    py:send(qx, true)
    py:send(qy, true)
    py:send(qs, true)
''')

# Create polynomials
powers = [
    (i, j, n-i-j)
    for n in range(1, 3)
    for i in range(n, -1, -1)
    for j in range(n-i, -1, -1)
]

Jx, Jy, Js = symbols('Jx Jy Js')

def make_polynomial(values):
    coefficients = {(0, 0, 0): float(values[0])}
    for (i, j, k), v in zip(powers, values[1:], strict=True):
        coefficients[i, j, k] = float(v) * 2**(i+j+k) / (
            factorial(i) * factorial(j) * factorial(k)
        )
    return Poly.from_dict(coefficients, Jx, Jy, Js)

qx_mad = make_polynomial(mad.recv())
qy_mad = make_polynomial(mad.recv())
qs_mad = make_polynomial(mad.recv())

print(qx_mad.as_expr())
print(qy_mad.as_expr())


# Comparison plot
nemitt_x = 2.5e-6
nemitt_y = 2.5e-6
max_sigma = 10
n_grid = 13
betagamma = line.particle_ref.beta0[0] * line.particle_ref.gamma0[0]
emit_x = nemitt_x / betagamma
emit_y = nemitt_y / betagamma
ax, ay = np.meshgrid(
    np.linspace(0, max_sigma, n_grid),
    np.linspace(0, max_sigma, n_grid),
    indexing='ij',
)

jx = 0.5 * emit_x * ax**2
jy = 0.5 * emit_y * ay**2
js = np.zeros_like(jx)
actions = np.stack([jx, jy, js], axis=-1)

qx_xt_grid = normal.tunes['qx'].evaluate(actions)
qy_xt_grid = normal.tunes['qy'].evaluate(actions)

qx_mad_eval = lambdify((Jx, Jy, Js), qx_mad.as_expr(), 'numpy')
qy_mad_eval = lambdify((Jx, Jy, Js), qy_mad.as_expr(), 'numpy')
qx_mad_grid = qx_mad_eval(jx, jy, js)
qy_mad_grid = qy_mad_eval(jx, jy, js)

fig, ax = plt.subplots(figsize=(12, 8))
for qx, qy, colour, label in [
    (qx_xt_grid, qy_xt_grid, 'C0', 'Xtrack'),
    (qx_mad_grid, qy_mad_grid, 'C1', 'MAD-NG'),
]:
    qx, qy = qx % 1, qy % 1
    for i in range(n_grid):
        ax.plot(qx[i, :], qy[i, :], color=colour, lw=0.8, alpha=0.8)
        ax.plot(qx[:, i], qy[:, i], color=colour, lw=0.8, alpha=0.8)
    ax.scatter(qx, qy, color=colour, s=8, label=label)
    ax.scatter(qx[0, 0], qy[0, 0], color=colour, marker='x', s=80)
ax.set_xlabel(r'$q_x$')
ax.set_ylabel(r'$q_y$')
ax.set_title('Nonlinear normal form — tune footprint')
ax.set_aspect('equal')
ax.grid(alpha=0.2)
ax.legend()
plt.tight_layout()
plt.show()
