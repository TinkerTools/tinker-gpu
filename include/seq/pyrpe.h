#pragma once
#include "ff/amoeba/mpole.h"
#include "ff/precision.h"
#include "seq/seq.h"

// The pair term of the pyramid site derivatives (dpyramid.f:pyrpe), apart from
// seq/pyramid.h so that the pair routines can use it.

namespace tinker {
/// dM/du of the site in slot \c s of #pyrslot, or a null pointer for an atom
/// that is not a pyramid site.
SEQ_ROUTINE
inline const real* pyrDmOf(const real (*restrict dm)[MPL_TOTAL], int s)
{
   return s >= 0 ? dm[s] : nullptr;
}

/// The multipole pair energy with the moments of the first site replaced by
/// a charge-free derivative multipole pm, interacting with the multipoles pk
/// of a second site at (xr,yr,zr) from the first (pyrpe); pk[MPL_PME_0] is
/// not read. The charge of the second site enters as ck*(pdr*rr3c +
/// pqr*rr5c) and vk*(pdr*rr3 + pqr*rr5): plain multipoles take its charge as
/// ck with rr3c = rr3 and rr5c = rr5, and vk = 0; charge penetration takes
/// ck = 1 with rr3c and rr5c the summed core and damped valence factors
/// (fk3, fk5), and vk = 0; repulsion takes ck = 0 and its valence count vk.
SEQ_ROUTINE
inline real pyrPe(real xr,
                  real yr,
                  real zr,
                  const real* restrict pm,
                  const real* restrict pk,
                  real ck,
                  real vk,
                  real rr3c,
                  real rr5c,
                  real rr3,
                  real rr5,
                  real rr7,
                  real rr9)
{
   real pdr = pm[MPL_PME_X] * xr + pm[MPL_PME_Y] * yr + pm[MPL_PME_Z] * zr;
   real pqx = pm[MPL_PME_XX] * xr + pm[MPL_PME_XY] * yr + pm[MPL_PME_XZ] * zr;
   real pqy = pm[MPL_PME_XY] * xr + pm[MPL_PME_YY] * yr + pm[MPL_PME_YZ] * zr;
   real pqz = pm[MPL_PME_XZ] * xr + pm[MPL_PME_YZ] * yr + pm[MPL_PME_ZZ] * zr;
   real pqr = pqx * xr + pqy * yr + pqz * zr;
   real dkr = pk[MPL_PME_X] * xr + pk[MPL_PME_Y] * yr + pk[MPL_PME_Z] * zr;
   real qkx = pk[MPL_PME_XX] * xr + pk[MPL_PME_XY] * yr + pk[MPL_PME_XZ] * zr;
   real qky = pk[MPL_PME_XY] * xr + pk[MPL_PME_YY] * yr + pk[MPL_PME_YZ] * zr;
   real qkz = pk[MPL_PME_XZ] * xr + pk[MPL_PME_YZ] * yr + pk[MPL_PME_ZZ] * zr;
   real qkr = qkx * xr + qky * yr + qkz * zr;
   real pdk = pm[MPL_PME_X] * pk[MPL_PME_X] + pm[MPL_PME_Y] * pk[MPL_PME_Y] + pm[MPL_PME_Z] * pk[MPL_PME_Z];
   real pqk = pqx * qkx + pqy * qky + pqz * qkz;
   real pdqk = pm[MPL_PME_X] * qkx + pm[MPL_PME_Y] * qky + pm[MPL_PME_Z] * qkz;
   real dkqp = pk[MPL_PME_X] * pqx + pk[MPL_PME_Y] * pqy + pk[MPL_PME_Z] * pqz;
   real pqqk = 2 * (pm[MPL_PME_XY] * pk[MPL_PME_XY] + pm[MPL_PME_XZ] * pk[MPL_PME_XZ] + pm[MPL_PME_YZ] * pk[MPL_PME_YZ]) + pm[MPL_PME_XX] * pk[MPL_PME_XX]
      + pm[MPL_PME_YY] * pk[MPL_PME_YY] + pm[MPL_PME_ZZ] * pk[MPL_PME_ZZ];
   return ck * (pdr * rr3c + pqr * rr5c) + (vk * pdr + pdk) * rr3 + (vk * pqr - pdr * dkr + 2 * (dkqp - pdqk + pqqk)) * rr5
      + (pdr * qkr - dkr * pqr - 4 * pqk) * rr7 + pqr * qkr * rr9;
}
}
