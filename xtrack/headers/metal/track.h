// SPDX-License-Identifier: Apache-2.0
#ifndef XTRACK_METAL_TRACK_H
#define XTRACK_METAL_TRACK_H
#include "xtrack/headers/particle_states.h"

#ifdef XO_CONTEXT_METAL
    #define GPUFUN inline
    typedef long int64_t;
#else
    #define GPUFUN static inline
#endif
typedef xo_real xt_real;
typedef xo_real xt_float_or_tpsa;
typedef const xo_real xt_float_or_tpsa_arg;
#define XT_THREAD XO_THREAD
#define XT_COEFF XO_GLOBAL
#define XT_ZERO XO_ZERO
#define XT_ONE XO_ONE
#define XT_TWO XO_TWO
#define XT_SQRT xo_sqrt
#define XT_FROM_INDEX xo_from_index

// Only the forward, flag-free path is accepted by the host.
#define LocalParticle_check_track_flag(p, flag) 0

// A CPU work item processes a block, a Metal thread owns a single particle.
// Keep losses in place until both halves have completed verification.
typedef struct {
    xo_int start, stop, ipart, element;
    XO_THREAD xo_real *x, *px, *y, *py, *s, *zeta, *cumulative_radiated_energy;
    XO_THREAD const xo_real *delta, *rvv, *rpp, *chi;
    XO_THREAD xo_int *state, *at_element, *at_turn;
} LocalParticle;

#define XT_GET(name) \
    GPUFUN xt_real LocalParticle_get_##name(XT_THREAD LocalParticle* p) { \
        return p->name[p->ipart]; \
    }
#define XT_ADD(name) \
    GPUFUN void LocalParticle_add_to_##name(XT_THREAD LocalParticle* p, xt_real v) { \
        p->name[p->ipart] = p->name[p->ipart] + v; \
    }
XT_GET(x) XT_GET(y) XT_GET(px) XT_GET(py)
XT_GET(delta) XT_GET(rvv) XT_GET(rpp) XT_GET(chi)
XT_ADD(x) XT_ADD(y) XT_ADD(px) XT_ADD(py) XT_ADD(s) XT_ADD(zeta)
#undef XT_GET
#undef XT_ADD

GPUFUN void LocalParticle_set_state(XT_THREAD LocalParticle* p, xo_int state) {
    // Each supported call starts at element zero and covers whole turns.
    // Materialise the element index only at a loss or at the turn boundary.
    p->at_element[p->ipart] += p->element;
    p->state[p->ipart] = state;
}

#define START_PER_PARTICLE_BLOCK(src, part) { \
    XT_THREAD LocalParticle* part = (src); \
    for (xo_int idx = part->start; idx < part->stop; ++idx) { \
        if (part->state[idx] <= 0) continue; \
        part->ipart = idx;
#define END_PER_PARTICLE_BLOCK } }

#endif
