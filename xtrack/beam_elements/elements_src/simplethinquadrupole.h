// copyright ############################### //
// This file is part of the Xtrack Package.  //
// Copyright (c) CERN, 2021.                 //
// ######################################### //

#ifndef XTRACK_FASTQUADRUPOLE_H
#define XTRACK_FASTQUADRUPOLE_H

#include "xtrack/headers/track.h"


GPUFUN
void SimpleThinQuadrupole_track_local_particle(SimpleThinQuadrupoleData el, XT_THREAD LocalParticle* part0){

    xt_real knl1 = SimpleThinQuadrupoleData_get_knl(el, 1);

    if (LocalParticle_check_track_flag(part0, XS_FLAG_BACKTRACK)) {
        knl1 = -knl1;
    }

    START_PER_PARTICLE_BLOCK(part0, part);
        xt_real const x = LocalParticle_get_x(part);
        xt_real const y = LocalParticle_get_y(part);
        xt_real const chi = LocalParticle_get_chi(part);


        xt_real const dpx = - chi * knl1 * x;
        xt_real const dpy = chi * knl1 * y;

        LocalParticle_add_to_px(part, dpx);
        LocalParticle_add_to_py(part, dpy);
    END_PER_PARTICLE_BLOCK;
}

#endif
