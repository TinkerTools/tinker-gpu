#pragma once
#include "ff/hippo/expolscr.h"
#include "math/sinhc.h"
#include "math/switch.h"
#include "seq/seq.h"

namespace tinker {
#pragma acc routine seq
template <bool DO_G>
SEQ_CUDA
inline void damp_expl(ExpolScr scrtyp, real& restrict s2, real& restrict ds2, real r, real sizik, real alphai, real alphak)
{
   constexpr real inv2 = 1. / 2, inv3 = 1. / 3;
   constexpr real one = 1.;

   if (scrtyp == ExpolScr::S2U) {
      real alphaik, dmpik2, dampik, dampik2, expik, s;
      alphaik = REAL_SQRT(alphai * alphak);
      dmpik2 = inv2 * alphaik;
      dampik = dmpik2 * r;
      dampik2 = dampik * dampik;
      expik = REAL_EXP(-dampik);
      s = (one + dampik + dampik2 * inv3) * expik;
      s2 = s * s;
      if (DO_G)
         ds2 = s * (-alphaik * inv3) * (dampik + dampik2) * expik;
   } else if (scrtyp == ExpolScr::S2) {
      real pfac = 2 / (alphai + alphak);
      real r2 = r * r;
      pfac = pfac * pfac;
      pfac = pfac * alphai * alphak;
      pfac = pfac * pfac * pfac;
      pfac *= r2;

      real a = alphai * r / 2, b = alphak * r / 2;
      real c = (a + b) / 2, d = (b - a) / 2;
      real expmc = REAL_EXP(-c);

      real c2 = c * c;
      real d2 = d * d;
      real c2d2 = (c * d) * (c * d);
      real f1d, f2d, f3d;
      fsinhc3(d, f1d, f2d, f3d);

      real s;
      s = f1d * (c + 1) + f2d * c2;
      s /= r;
      s *= expmc;
      s2 = pfac * s * s;

      if (DO_G) {
         real ds;
         ds = f1d * c2 + f2d * ((c - 2) * c2 - (c + 1) * d2) - f3d * c2d2;
         ds /= -r2;
         ds *= expmc;
         ds2 = pfac * 2 * s * ds;
      }

   } else if (scrtyp == ExpolScr::G) {
      real alphaik = REAL_SQRT(alphai * alphak);
      s2 = REAL_EXP(-alphaik / (real)10 * r * r);
      if (DO_G)
         ds2 = (-alphaik / (real)5) * r * s2;
   }

   s2 = sizik * s2;
   if (DO_G)
      ds2 = sizik * ds2;
}

SEQ_ROUTINE
inline void pair_alterpol(ExpolScr scrtyp,
                          real r,
                          real pscale,
                          real cut,
                          real off,
                          real xr,
                          real yr,
                          real zr,
                          real springi,
                          real sizi,
                          real alphai,
                          real springk,
                          real sizk,
                          real alphak,
                          real ks2i[3][3],
                          real ks2k[3][3])
{
   real sizik = sizi * sizk;
   real s2;
   real ds2;

   constexpr bool DO_G = false;
   damp_expl<DO_G>(scrtyp, s2, ds2, r, sizik, alphai, alphak);

   if (r > cut) {
      real taper, dtaper;
      switchTaper5<0>(r, cut, off, taper, dtaper);
      s2 = s2 * taper;
   }

   real p33i, p33k;
   p33i = springi * s2 * pscale;
   p33k = springk * s2 * pscale;

   real ai[3]; // ak = -ai

   ai[0] = xr / r;
   ai[1] = yr / r;
   ai[2] = zr / r;

#if _OPENACC
#pragma acc loop seq collapse(2)
#endif
   for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
         ks2i[j][i] = p33i * ai[i] * ai[j];
         ks2k[j][i] = p33k * ai[i] * ai[j]; // ak_i * ak_j = ai_i * ai_j
      }
   }
}

/// The force on site i of the exchange polarization energy, which is s2 (u.n)^2 at either site, n = r / |r|.
SEQ_ROUTINE
inline void pair_dexpol(ExpolScr scrtyp, real r, real pscale, real cut, real off, real xr, real yr, real zr,
   real uix, real uiy, real uiz, real ukx, real uky, real ukz, real springi, real sizi, real alphai, real springk,
   real sizk, real alphak, const real f, real frc[3])
{
   real s2, ds2;
   damp_expl<true>(scrtyp, s2, ds2, r, sizi * sizk, alphai, alphak);
   if (r > cut) {
      real taper, dtaper;
      switchTaper5<1>(r, cut, off, taper, dtaper);
      ds2 = ds2 * taper + s2 * dtaper;
      s2 = s2 * taper;
   }
   real rinv = REAL_RECIP(r);
   real uin = (uix * xr + uiy * yr + uiz * zr) * rinv;
   real ukn = (ukx * xr + uky * yr + ukz * zr) * rinv;
   real fs = -f * pscale;
   real ci = 2 * fs * springi * s2 * uin * rinv, ck = 2 * fs * springk * s2 * ukn * rinv;
   real cr = (fs * ds2 * (springi * uin * uin + springk * ukn * ukn) - ci * uin - ck * ukn) * rinv;
   frc[0] = cr * xr + ci * uix + ck * ukx;
   frc[1] = cr * yr + ci * uiy + ck * uky;
   frc[2] = cr * zr + ci * uiz + ck * ukz;
}
}
