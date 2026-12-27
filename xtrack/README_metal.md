# Adding Metal support to an element

The experimental Metal tracker in [`_metal.py`](_metal.py) runs a fused
whole-turn map, one particle per work item. It does not automatically translate
the regular element C kernels to Metal. The same map body runs on CPU and GPU.

## Adding an element or extending its supported features

1. **Encode the element.** In `_encode()`, extend the supported element types
   and assign a new operation code (or extend an existing operation). Append
   the required parameters to `values` (binary64) and use the integer
   operation record to identify the operation, its parameter offset, and
   any additional integer information. Parameters are read on every tracking
   call, so do not cache strengths or other mutable element values.
2. **Implement the operation.** Add its branch in `_BODY`. Start from the
   corresponding regular tracking routine in
   [`beam_elements/elements_src/`](beam_elements/elements_src/) and preserve
   the physics conventions, order of operations, state updates, and loss
   checks. Use the existing per-particle locals. If extra particle fields are
   required, update the argument lists and their write/read classification.
3. **Guard unsupported settings.** Reject features not implemented by the
   Metal map with `NotImplementedError` in the encoder, before tracking
   modifies particles. The adapter then falls back to the ordinary CPU
   tracker (or raises if `allow_cpu_fallback=False`). Do not silently ignore
   a non-default element property, transformation, or tracking feature.

For example, the simple thin quadrupole encodes `el.knl[1]` in `values`
and applies its two momentum kicks in operation 3.

## Binary64 and the map contract

Metal stores `xo_real` as the integer bit pattern of a binary64 value,
whereas the CPU uses `double`. Use the shared operations from Xobjects:

- Arithmetic: `XO_ADD`, `XO_SUB`, `XO_MUL`, `XO_DIV`, `XO_NEG`, `XO_SQRT`.
- Comparison: `XO_LE`; constants: `XO_ZERO`, `XO_ONE`, `XO_TWO`.
- Use `xo_int` and ordinary integer operations for indices and counters.
- Pass other real constants through `values`. Never use native arithmetic,
  comparisons, casts, or floating-point literals on `xo_real`.

For example, write `XO_ADD(x, XO_MUL(k, p))`, not `x + k*p`.
If another binary64 operation is needed, extend both implementations in
Xobjects' `context_metal.py` and validate it before using it here.

Each work item may access and update only its own particle. The encoded
lattice arrays (`ops` and `values`) are shared and read-only. Compaction
after losses is handled outside the map.

## Validation

Extend [`tests/test_metal_tracking.py`](../tests/test_metal_tracking.py)
with a comparison against ordinary Xtrack tracking, including non-default
parameters, relevant limits, and parameter changes between tracking calls.
Compare by particle ID when there can be losses. Use the strict CPU reference
(with floating-point contraction disabled); the hybrid map's built-in bitwise
verification alone cannot detect physics mistakes shared by its CPU and GPU
implementations.

Run from the Xtrack repository root:

```sh
python -m pytest -q tests/test_metal_tracking.py
```

This tests the fused map on CPU with `gpu_fraction=0`. On Apple Silicon,
also run with `XOBJECTS_VF64_PATH` pointing to the pinned VF64-metal checkout
described in the Xobjects README. Keep verification and
`allow_cpu_fallback=False` enabled in tests intended to exercise the map, and
check `last_execution` to confirm which kernel/backend ran. Add a fallback
test for unsupported settings where appropriate.
