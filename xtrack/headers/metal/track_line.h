// SPDX-License-Identifier: Apache-2.0
#ifndef XTRACK_METAL_TRACK_LINE_H
#define XTRACK_METAL_TRACK_LINE_H
#include "xtrack/headers/track.h"

GPUFUN void xt_track_block(XT_THREAD LocalParticle* p, XO_GLOBAL const xo_int* ops,
                           XO_GLOBAL const xt_real* values) {
    const xt_real limit = values[0];
    for (xo_int turn = 0; turn < ops[0]; ++turn) {
        for (xo_int j = 0; j < ops[1]; ++j) {
            const xo_int kind = ops[3 + 3*j];
            XtMetalElement el = {values + ops[4 + 3*j], ops[5 + 3*j]};
            p->element = j;
            switch (kind) {
                XT_METAL_CASES
            }
            if (ops[2] && kind == XT_METAL_DRIFT) {
                START_PER_PARTICLE_BLOCK(p, part);
                    const xt_real x = LocalParticle_get_x(part);
                    const xt_real y = LocalParticle_get_y(part);
                    if (!(x >= -limit && x <= limit && y >= -limit && y <= limit)) {
                        LocalParticle_set_state(part, -1);
                    }
                END_PER_PARTICLE_BLOCK;
            }
#ifdef XO_CONTEXT_METAL
            if (p->state[0] <= 0) return;
#endif
        }
        START_PER_PARTICLE_BLOCK(p, part);
            const xo_int k = part->ipart;
            ++part->at_turn[k];
            part->at_element[k] = 0;
            part->s[k] = 0;
            part->cumulative_radiated_energy[k] = 0;
            part->zeta[k] = part->zeta[k] + 0;
        END_PER_PARTICLE_BLOCK;
    }
}
#endif
