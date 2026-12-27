# Adding Metal support to an element

The CPU and Metal maps compile the element headers in
[`beam_elements/elements_src/`](beam_elements/elements_src/). The CPU
executes a block of particles per element. A Metal thread tracks one
particle through the line. Both use the same element expressions.

## Adding an element

1. Start with the regular `*_track_local_particle` routine. For a simple
   example see [SimpleThinQuadrupole](beam_elements/elements_src/simplethinquadrupole.h).
   Use the usual per-particle blocks and `LocalParticle` API. Put any shared
   physics needed by a subset of an element in a common helper, as in
   [track_simple_kick.h](beam_elements/elements_src/track_simple_kick.h).
2. Register the exact class and its fields in `_FIELDS` in [`_metal.py`](_metal.py)
   and include its header in [`metal/track_line.h`](headers/metal/track_line.h).
   The registry supplies dispatch cases and scalar getters. For array or
   integer fields, check the layout and add the corresponding getters.
   Cache field offsets only. Expressions can change the values between calls.
3. Reject unsupported modes in `_validate` at build time and check mutable
   settings again in `_MetalLayout.read`. Add any new particle fields to
   the Python argument lists and the matching C struct, in the same order.
   Check loss indices, global aperture checks for thick elements, and turn
   bookkeeping before enabling the class. The current map assumes forward,
   flag-free, independent tracking over complete turns.

## Scalar and pointer types

- Keep `xt_float_or_tpsa` for coordinates that can carry TPSAs. Use `xt_real`
  for ordinary scalar parameters. It aliases `double` for standard contexts,
  including the scalar parameters in TPSA builds. Metal uses Xobjects'
  software binary64 type with overloaded arithmetic and comparisons.
- Use `XT_ZERO`, `XT_ONE`, `XT_TWO`, `XT_FROM_INDEX` (non-negative integers),
  and ordinary maths calls such as `sqrt(x)`. Pass other constants as
  binary64 parameters. Avoid float literals, casts, and implicit conversions
  on the Metal path. Check new transcendental calls against the reference
  tracker separately. Both halves of a Metal map share the same algorithms,
  which can round differently from the host maths library.
- Qualify local pointers with `XT_THREAD` and shared coefficient pointers
  with `XT_COEFF`. These expand to nothing on ordinary targets.
- `XTRACK_METAL_MAP` selects the compact particle and element interfaces
  for both halves. `XO_CONTEXT_METAL` selects the device code only.

## Validation

Extend [test_metal_tracking.py](../tests/test_metal_tracking.py) and run
`python -m pytest -q tests/test_metal_tracking.py`. Compare against ordinary
Xtrack with contraction disabled. Check by particle ID after losses and
include changes between calls, partial CPU blocks, and unsupported modes.
On Apple Silicon, set `XOBJECTS_VF64_PATH` to the pinned VF64 checkout to
exercise Metal. Check `ctx.last_execution` and keep verification enabled.
