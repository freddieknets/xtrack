# xtrack

Python package for tracking simulations in particle accelerators on CPU and GPU.

## Experimental Metal tracking

Requires the Xobjects `ContextMetal` version with shared headers and CPU blocks. Ordinary CPU, CUDA, and OpenCL
tracking remain available without that extension.

```python
import numpy as np
import xobjects as xo
import xtrack as xt

ctx = xo.ContextMetal(omp_num_threads=12, gpu_fraction=0.3,
                      fetch_vf64=True, allow_cpu_fallback=False)
line = xt.Line(elements=[xt.SimpleThinQuadrupole(knl=[0., 0.02]),
                         xt.Drift(length=1., model='exact')])
line.build_tracker(_context=ctx, compile=False)
p = xt.Particles(_context=ctx, p0c=7e12, x=np.linspace(-1e-3, 1e-3, 100000))
line.track(p, num_turns=4)
print(ctx.last_execution)
```

This is an opt-in whole-turn kernel for independent, compacted particles.
It supports forward tracking with ordinary turn resets, markers, expanded
and exact drifts, simple thin quadrupoles, zero-length thin multipoles
without curvature, relative components, taper, or radiation, and aligned
rectangular and elliptical apertures. It re-reads the element data on every
call. After losses compare by particle ID, as the array order can change.
Unsupported element types and settings fail during tracker construction,
even with `compile=False`. Mutable settings are checked again at tracking
time. Partial turns, monitors, backtracking, collective tracking, and other
unsupported requests also raise by default. Set `allow_cpu_fallback=True`
to permit ordinary CPU tracking for unsupported requests. Native Metal
compilation remains lazy until the first non-empty GPU dispatch.

Metal uses software binary64. The default verifies each Metal result
against the CPU implementation of the same map. It cannot catch a mistake
shared by both versions. Use the independent Xtrack comparisons below.
The benchmark uses separate, non-contracted binary64 operations for its
reference. An existing CPU binary compiled with FMA contraction can round
differently. Keep normal verification enabled outside benchmarking.

```sh
python examples/tracking_time/benchmark_metal.py --fetch --threads 12 --particles 1000000
python examples/tracking_time/benchmark_metal.py --fetch --model exact --fractions 0.2 0.25 0.3 0.35 auto
```

Use `--vf64 PATH` for the pinned local VF64-metal checkout described in
Xobjects, or omit both source options for the CPU-only control. For the
mixed-line test run `python -m pytest -q tests/test_metal_tracking.py`.
Set `XOBJECTS_VF64_PATH` to that checkout to exercise the Metal split there.
The benchmark checks every result against ordinary tracking outside the
timed interval. The ratios are medians of paired runs. Values above one
in the last column measure a gain over running the same fused map on CPU.

For developers adding support for more elements, see
[Adding Metal support to an element](xtrack/README_metal.md).
