# SPDX-License-Identifier: Apache-2.0
"""Time real line.track calls with the experimental Xobjects Metal adapter.

On an arm64 Mac, run with --fetch --threads 12 --particles 1000000. Use
--vf64 PATH for a local pinned VF64-metal checkout. With neither option
the default is the CPU control only. Timings include encoding the lattice,
data movement, synchronisation, and loss handling. They exclude JIT, particle
copies, calibration, and checking against the normal Xtrack tracker.
"""
import argparse
from time import perf_counter

import numpy as np
import xobjects as xo
import xtrack as xt


class StrictCpu(xo.ContextCpu):
    """Match the rounding of the independent binary64 operations on Metal."""
    def build_kernels(self, *args, **kwargs):
        kwargs['extra_compile_args'] = tuple(kwargs.get('extra_compile_args', ())) + (
            '-fno-fast-math', '-ffp-contract=off')
        return super().build_kernels(*args, **kwargs)


def make_line(ctx, steps, model):
    elements = []
    for j in range(steps):
        elements += [xt.SimpleThinQuadrupole(knl=[0., (-1)**j * 0.025]),
                     xt.Drift(length=0.87, model=model)]
    line = xt.Line(elements=elements)
    line.build_tracker(_context=ctx, compile=False, use_prebuilt_kernels=False)
    return line


def compare(p, ref):
    if p._num_lost_particles or ref._num_lost_particles:
        raise RuntimeError('Unexpected losses. Reduce the turn or step count.')
    for _, name in p.per_particle_vars:
        a = np.asarray(getattr(p, name)).view('u1')
        b = np.asarray(getattr(ref, name)).view('u1')
        if not np.array_equal(a, b):
            raise ArithmeticError(f'Bitwise difference in {name}')
    for name in ('time_s', 'time_s_error', 't_sim', 'reference_turns'):
        if getattr(p, name) != getattr(ref, name):
            raise ArithmeticError(f'Difference in {name}')


def run(args, fractions, model, cpu, metal):
    ref_line = make_line(cpu, args.steps, model)
    line = make_line(metal, args.steps, model)
    rng = np.random.default_rng(42)
    initial = xt.Particles(_context=cpu, p0c=7e12,
                           x=rng.normal(0., 1e-3, args.particles),
                           y=rng.normal(0., 1e-3, args.particles),
                           delta=rng.normal(0., 1e-3, args.particles),
                           px=rng.normal(0., 5e-5, args.particles),
                           py=rng.normal(0., 5e-5, args.particles))
    print(f'\n{model} drifts, {args.particles} particles, '
          f'{args.steps} steps, {args.turns} turns, {args.threads} threads')
    samples = {key: [] for key in ['Xtrack', 0., *fractions]}
    assigned = {'Xtrack': 0}
    expected = None
    for trial in range(args.repeats + 1):
        order = list(samples)
        if trial:
            rng.shuffle(order)
        for key in order:
            if key == 'Xtrack':
                selected = ref_line
                p = initial.copy()
            else:
                selected = line
                metal.gpu_fraction = key
                p = initial.copy(_context=metal)
            start = perf_counter()
            selected.track(p, num_turns=args.turns)
            elapsed = perf_counter() - start
            if key != 'Xtrack':
                info = metal.last_execution
                assigned[key] = info['gpu_particles']
                if trial and info['verified']:
                    raise RuntimeError('Unexpected verification inside timing')
            if trial:
                samples[key].append(1e3 * elapsed)
            if expected is None:
                expected = p
            compare(p, expected)
    print('Method        GPU share   Median ms    vs Xtrack   vs fused CPU')
    for key, times in samples.items():
        name = 'fused CPU' if key == 0 else str(key)
        ratios = np.array(samples['Xtrack']) / times
        versus_fused = np.array(samples[0.]) / times
        print(f'{name:12}  {assigned[key]/args.particles:8.2%}   '
              f'{np.median(times):9.3f}   {np.median(ratios):8.3f}x    '
              f'{np.median(versus_fused):8.3f}x    bitwise OK')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--fetch', action='store_true')
    source.add_argument('--vf64')
    parser.add_argument('--fractions', nargs='+')
    parser.add_argument('--threads', type=int, default=12)
    parser.add_argument('--particles', type=int, default=100000)
    parser.add_argument('--steps', type=int, default=32)
    parser.add_argument('--turns', type=int, default=1)
    parser.add_argument('--repeats', type=int, default=7)
    parser.add_argument('--model', choices=['expanded', 'exact', 'both'], default='both')
    args = parser.parse_args()
    if args.threads < 0 or min(args.particles, args.steps, args.turns, args.repeats) < 1:
        parser.error('Use positive sizes and a non-negative thread count.')
    fractions = [0.2, 0.3, 'auto', 1.] if args.fetch or args.vf64 else []
    if not (args.fetch or args.vf64):
        print('CPU controls only. Use --fetch or --vf64 PATH to include Metal.')
    if args.fractions:
        fractions = [f if f == 'auto' else float(f) for f in args.fractions]
    if any(fractions) and not (args.fetch or args.vf64):
        parser.error('Metal runs require --fetch or --vf64.')
    cpu = StrictCpu(omp_num_threads=args.threads)
    cpu.allow_kernel_compilation = True
    metal = xo.ContextMetal(omp_num_threads=args.threads, gpu_fraction=0,
                            vf64_path=args.vf64, fetch_vf64=args.fetch,
                            verify='once', allow_cpu_fallback=False)
    for model in (['expanded', 'exact'] if args.model == 'both' else [args.model]):
        run(args, fractions, model, cpu, metal)


if __name__ == '__main__':
    main()
