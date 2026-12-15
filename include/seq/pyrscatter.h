#pragma once
#include "seq/add.h"
#include "seq/pyramid.h"

// The force scatter of the pyramid force kernels, apart from seq/pyramid.h,
// whose routines the host code and the tests also use.

namespace tinker {
/// Adds the forces frc of pyrSiteForce() to the triple atoms and the center
/// of a site, and with \c dov sums their virial relative to the site atom in
/// v (xx, xy, xz, yy, yz, zz).
SEQ_ROUTINE
inline void pyrSiteScatter(const PyrSite& restrict s,
                           const real (*restrict frc)[3],
                           const real* restrict x,
                           const real* restrict y,
                           const real* restrict z,
                           grad_prec* restrict gx,
                           grad_prec* restrict gy,
                           grad_prec* restrict gz,
                           bool dov,
                           real* restrict v)
{
   int i = s.atom;
   int iat[4] = {s.tri[0], s.tri[1], s.tri[2], s.cen};
   for (int q = 0; q < 6; ++q)
      v[q] = 0;
#if _OPENACC
#pragma acc loop seq
#endif
   for (int sl = 0; sl < 4; ++sl) {
      int j = iat[sl];
      real fx = frc[sl][0], fy = frc[sl][1], fz = frc[sl][2];
      atomic_add(fx, gx, j);
      atomic_add(fy, gy, j);
      atomic_add(fz, gz, j);
      if (dov) {
         real xr = x[j] - x[i], yr = y[j] - y[i], zr = z[j] - z[i];
         v[0] += xr * fx;
         v[1] += 0.5f * (yr * fx + xr * fy);
         v[2] += 0.5f * (zr * fx + xr * fz);
         v[3] += yr * fy;
         v[4] += 0.5f * (zr * fy + yr * fz);
         v[5] += zr * fz;
      }
   }
}
}
