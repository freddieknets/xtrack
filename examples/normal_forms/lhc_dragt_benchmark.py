# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #

import argparse
import gc
from statistics import median
from time import perf_counter

from xtrack.normal_form import LinearNormalForm
from get_lhc_lattice import generate_lhc_without_params, generate_lhc_with_params


def benchmark(case, order, param_order, repeats):
    if case == 'none':
        env, descriptor = generate_lhc_without_params(ORDER=order)
    else:
        env, descriptor = generate_lhc_with_params(case, ORDER=order, param_order=param_order)
    start = perf_counter()
    linear = LinearNormalForm.from_line(
        env.b1, method='6d', descriptor=descriptor,
        co_tracking_iterations=1, retrack_around_parametric_co=True,
        symplectify=True, symplectify_before=False, parameter_scales='auto',
    )
    linear_time = perf_counter() - start
    m = linear.scaled_normalised_map
    print(f'{case}: {m.descriptor.num_params} parameters, order {m.descriptor.order}, '
          f'linear pipeline {linear_time:.3f}s', flush=True)
    times, recon_times = [], []
    for _ in range(repeats):
        start = perf_counter()
        factor = linear.factorisation()
        times.append(perf_counter()-start)
        start = perf_counter()
        reconstructed = factor.reconstruct()
        recon_times.append(perf_counter()-start)
        residual = reconstructed - m
        for n in range(m.truncation_order+1):
            error = residual.homogeneous(n).norm()
            reference = m.homogeneous(n).norm()
            assert error <= 1e-10 + 1e-8*reference, (case, n, error, reference)
        del reconstructed, residual
    print(f'  Dragt: median {median(times):.3f}s; samples {times}')
    print(f'  reconstruct: median {median(recon_times):.3f}s')
    for j, f in factor.generators.items():
        print(f'  f{j}: norm {f.norm():.3e}; projection {factor.projection_errors[j]:.3e}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', nargs='+', choices=('none', 'trim', 'tune', 'chrom', 'oct', 'all'),
                        default=('none', 'trim', 'tune', 'all'))
    parser.add_argument('--order', type=int, default=6)
    parser.add_argument('--param-order', type=int, default=2)
    parser.add_argument('--repeats', type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('--repeats must be positive')
    for case in args.cases:
        benchmark(case, args.order, args.param_order, args.repeats)
        gc.collect()
