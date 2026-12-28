# Adding Metal support to an element

The CPU and Metal maps compile the element headers in
[`beam_elements/elements_src/`](beam_elements/elements_src/). The CPU
executes a block of particles per element. A Metal thread tracks one
particle through the line. Both use the same element expressions.

## Adding an element

1. Start with the regular `*_track_local_particle` routine. For a simple
   example see [SimpleThinQuadrupole](beam_elements/elements_src/simplethinquadrupole.h).
   Use the usual per-particle blocks and `LocalParticle` API. For elements
   that normally use a magnet plan, see the thin branch of
   [multipole.h](beam_elements/elements_src/multipole.h). It calls the same
   kick as the full tracker. Guard unsupported helpers and their includes
   with `#ifndef XTRACK_METAL_MAP` so neither half needs the full tracker.
2. Register the exact class and its fields in `_FIELDS` in [`_metal.py`](_metal.py).
   The registry supplies the element include (lower-case class name with
   suffix `.h`), dispatch case, and scalar getters. Array or integer fields
   may need additional getters. Keep the line loop independent of individual
   element implementations.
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
- Use integers directly, as in `1 + delta`, `x / 2`, and `1 / sqrt(x)`.
  Expressions such as `1 / 2` still use integer division.
- For a fixed decimal, write `xt_real a = XT_CONST(0.1);` or
  `XT_CONST(-2.5e-6) * x`. Wrap only the unsuffixed decimal literal.
  On Metal, Xobjects converts it directly to binary64 during preprocessing.
  Other contexts use the ordinary C literal cast to double. This also keeps
  scalar constants scalar in TPSA expressions. Keep adjustable parameters
  in the element data so changing them does not require recompilation.
  Check new transcendental calls against the reference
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
