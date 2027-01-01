#pragma once
#include "ff/elec.h"
#include "ff/hippo/edisp.h"
#include "math/libfunc.h"
#include "math/switch.h"
#include "seq/add.h"
#include "seq/damp.h"
#include "seq/damp_hippodisp.h"
#include "seq/pair_vlambda.h"
#include "seq/seq.h"

namespace tinker {
/// The dispersion soft core of ligand group 2 if \c two, else of group 1,
/// chosen field by field as pair_softcore() does.
SEQ_ROUTINE
inline DispSoft pair_dispsoft(bool two, const DispSoft& s1, const DispSoft& s2)
{
   return {two ? s2.dlsc : s1.dlsc, two ? s2.dlsq : s1.dlsq, two ? s2.dlsc1 : s1.dlsc1, two ? s2.dlsq1 : s1.dlsq1,
      two ? s2.dlsc2 : s1.dlsc2, two ? s2.dlsq2 : s1.dlsq2, s1.rs2, s1.rrs2};
}

/// \ingroup disp
/// The soft core scaling \c soft of a mutated damped dispersion pair and its
/// distance derivative \c dsoft, along with, as the flags ask, its lambda
/// derivatives \c dsdl and \c d2sdl2 and the lambda derivative \c d2sdldr of
/// \c dsoft (edspsc.f:edspsc4). Beyond the switch radius every mutated pair
/// carries the plain lambda power.
#pragma acc routine seq
template <bool DL1, bool DL2, bool GDL>
SEQ_CUDA
inline void pair_dspsc(real r, real r2, const DispSoft& ds, real& restrict soft, real& restrict dsoft, real& restrict dsdl,
   real& restrict d2sdl2, real& restrict d2sdldr)
{
   soft = ds.dlsc;
   dsoft = 0;
   if CONSTEXPR (DL1)
      dsdl = ds.dlsc1;
   if CONSTEXPR (DL2)
      d2sdl2 = ds.dlsc2;
   if CONSTEXPR (GDL)
      d2sdldr = 0;
   if (r2 < ds.rs2) {
      real t = 1 - r2 * ds.rrs2;
      real t2 = t * t;
      real sw = t2 * t;
      real dsw = 6 * r * t2 * ds.rrs2;
      soft = ds.dlsc - (ds.dlsc - ds.dlsq) * sw;
      dsoft = (ds.dlsc - ds.dlsq) * dsw;
      if CONSTEXPR (DL1)
         dsdl = ds.dlsc1 - (ds.dlsc1 - ds.dlsq1) * sw;
      if CONSTEXPR (DL2)
         d2sdl2 = ds.dlsc2 - (ds.dlsc2 - ds.dlsq2) * sw;
      if CONSTEXPR (GDL)
         d2sdldr = (ds.dlsc1 - ds.dlsq1) * dsw;
   }
}

/// \ingroup disp
/// The real space Ewald share of a dispersion pair, \f$ g = (t-1)/r^6 \f$
/// with \f$ t = e^{-x}(1+x+x^2/2) \f$ and \f$ x = (\alpha r)^2 \f$, and, if
/// \c DO_G, its distance derivative \c dg. Since \f$ t-1 \f$ falls as
/// \f$ r^6 \f$, near contact its roundoff is all that is left of it, so there
/// both come from the series
/// \f$ g = -\alpha^6 \sum_k (-x)^k / (2 k! (k+3)) \f$. The prolate split has
/// its own (prolate_dsp).
#pragma acc routine seq
template <bool DO_G>
SEQ_CUDA
inline void pair_dspewald(real r, real rr1, real rr6, real aewald, real& restrict g, real& restrict dg)
{
#ifdef __CUDACC__
   if (prolate_disp_dev.use) {
      prolate_dsp<DO_G>(r, rr1, rr6, g, dg);
      return;
   }
#endif
   // Below the switch point the series is good to 4e-7 (single) or 9e-12
   // (double) relative; above it the roundoff of the closed form stays below
   // 9e-5 or 9e-12.
   constexpr real xser = sizeof(real) == sizeof(float) ? 0.5 : 0.175;
   real a2 = aewald * aewald;
   real x = r * r * a2;
   if (x < xser) {
      constexpr int nc = 9;
      constexpr real c[nc] = {1. / 6, -1. / 8, 1. / 20, -1. / 72, 1. / 336, -1. / 1920, 1. / 12960, -1. / 100800,
         1. / 887040};
      real a6 = a2 * a2 * a2;
      // the polynomial and its derivative in x
      real p = c[nc - 1], dp = 0;
      #pragma acc loop seq
      for (int k = nc - 2; k >= 0; --k) {
         if CONSTEXPR (DO_G)
            dp = dp * x + p;
         p = p * x + c[k];
      }
      g = -a6 * p;
      if CONSTEXPR (DO_G)
         dg = -2 * a6 * a2 * r * dp;
   } else {
      real expterm = REAL_EXP(-x);
      g = rr6 * (expterm * (1 + x + 0.5f * x * x) - 1);
      if CONSTEXPR (DO_G)
         dg = -rr1 * (6 * g + rr6 * x * x * x * expterm);
   }
}

/// \ingroup disp
/// A damped dispersion pair of class \c mc (pair_mutcls), with the soft core
/// of ligand group \c mc, \c ds1 or \c ds2, if it is mutated, and, as the
/// flags ask, its lambda derivatives \c dle and \c dle2 and the lambda
/// derivative \c dlde of \c de (edisp1.f). Under Ewald summation the real
/// space of a mutated pair removes the share that the reciprocal space adds
/// with the plain lambda power. The soft core is chosen only on the branches
/// of a mutated pair, which a pair at full weight leaves alone. DHAL: the
/// Ewald tail of a buffered 14-7 vdW, its pair weighted across the vdW switch
/// of \c dh, undamped unless \c dh asks (edisp1.f).
#pragma acc routine seq
template <bool DO_G, class DTYP, int SCALE, bool DL1, bool DL2, bool GDL, bool DHAL = false>
SEQ_CUDA
inline void pair_disp(real r,
                      real r2,
                      real rr1,
                      real dspscale,
                      real aewald,
                      real ci,
                      real ai,
                      real ck,
                      real ak,
                      int mc,
                      const DispSoft& ds1,
                      const DispSoft& ds2,
                      real edcut,
                      real edoff,
                      const DispHal& dh,
                      real& restrict e,
                      real& restrict de,
                      real& restrict dle,
                      real& restrict dle2,
                      real& restrict dlde)
{
   static_assert(not DHAL or eq<DTYP, DEWALD>(), "");
   if CONSTEXPR (DL1)
      dle = 0;
   if CONSTEXPR (DL2)
      dle2 = 0;
   if CONSTEXPR (GDL)
      dlde = 0;
#ifdef __CUDACC__
   const bool within = SCALE == 1 ? r <= edoff : scaledPairWithin<DTYP>(r2, edoff);
#else
   const bool within = r <= edoff;
#endif
   if (not within) {
      e = 0;
      if CONSTEXPR (DO_G)
         de = 0;
      return;
   }

   real rr2 = rr1 * rr1;
   real rr6 = rr2 * rr2 * rr2;
   real damp = 1, ddamp = 0;
   if (not DHAL or dh.damp) {
      real dmpik[2];
      damp_hippodisp<DO_G or GDL>(dmpik, r, rr1, ai, ak);
      damp = dmpik[0];
      if CONSTEXPR (DO_G or GDL)
         ddamp = dmpik[1];
   }
   // the damping squared and half its derivative, which the tail of a hal vdW
   // weights by w, its derivative going to the second (edspsc.f:dhalwt)
   real dmp2 = damp * damp, dmpd = damp * ddamp;
   if CONSTEXPR (DHAL) {
      // whole beyond the switch, which an empty window ends at once
      real w = 0, dw = 0;
      if (r >= dh.off)
         w = 1;
      else if (r > dh.cut)
         switchTaper5<DO_G or GDL>(r, dh.off, dh.cut, w, dw);
      dmpd = w * dmpd + 0.5f * dw * dmp2;
      dmp2 = w * dmp2;
   }

   if CONSTEXPR (SCALE == 1)
      dspscale = 1;

   const bool mutik = mc > 0;
   const DispSoft ds = pair_dispsoft(mc == 2, ds1, ds2);
   real soft = 1, dsoft = 0, dsdl = 0, d2sdl2 = 0, d2sdldr = 0;
   if (mutik)
      pair_dspsc<DL1, DL2, GDL>(r, r2, ds, soft, dsoft, dsdl, d2sdl2, d2sdldr);

   // the damped pair and its distance derivative
   real cc = -ci * ck;
   real d0 = rr6 * dmp2, dd0 = 0;
   if CONSTEXPR (DO_G or GDL)
      dd0 = rr6 * (2 * dmpd - 6 * dmp2 * rr1);

   if CONSTEXPR (eq<DTYP, DEWALD>()) {
      real g, dg = 0;
      pair_dspewald<DO_G or GDL>(r, rr1, rr6, aewald, g, dg);
      // the plain lambda power weights the share of the reciprocal space
      real wsc = 1, scs = dspscale;
      if (mutik) {
         wsc = ds.dlsc;
         scs = dspscale * soft;
      }
      e = cc * (scs * d0 + wsc * g);
      if CONSTEXPR (DO_G) {
         de = cc * (scs * dd0 + wsc * dg);
         if (mutik)
            de += cc * dspscale * d0 * dsoft;
      }
      if (mutik) {
         if CONSTEXPR (DL1)
            dle = cc * (dspscale * d0 * dsdl + ds.dlsc1 * g);
         if CONSTEXPR (DL2)
            dle2 = cc * (dspscale * d0 * d2sdl2 + ds.dlsc2 * g);
         if CONSTEXPR (GDL)
            dlde = cc * (dspscale * (dd0 * dsdl + d0 * d2sdldr) + ds.dlsc1 * dg);
      }
   } else if CONSTEXPR (eq<DTYP, NON_EWALD_TAPER>()) {
      e = cc * d0;
      if CONSTEXPR (DO_G or GDL)
         de = cc * dd0;
      if (r > edcut) {
         real taper, dtaper;
         switchTaper5<DO_G or GDL>(r, edcut, edoff, taper, dtaper);
         if CONSTEXPR (DO_G or GDL)
            de = e * dtaper + de * taper;
         e = e * taper;
      }
      e *= dspscale;
      if CONSTEXPR (DO_G or GDL)
         de *= dspscale;
      // the soft core multiplies the tapered pair (edisp1.f)
      if (mutik) {
         if CONSTEXPR (DL1)
            dle = dsdl * e;
         if CONSTEXPR (DL2)
            dle2 = d2sdl2 * e;
         if CONSTEXPR (GDL)
            dlde = dsdl * de + d2sdldr * e;
         if CONSTEXPR (DO_G)
            de = soft * de + dsoft * e;
         e *= soft;
      }
   }
}

/// \ingroup disp
/// A damped dispersion pair without lambda derivatives.
#pragma acc routine seq
template <bool DO_G, class DTYP, int SCALE, bool DHAL = false>
SEQ_CUDA
inline void pair_disp(real r,
                      real r2,
                      real rr1,
                      real dspscale,
                      real aewald,
                      real ci,
                      real ai,
                      real ck,
                      real ak,
                      bool mutik,
                      const DispSoft& ds,
                      real edcut,
                      real edoff,
                      const DispHal& dh,
                      real& restrict e,
                      real& restrict de)
{
   real dle, dle2, dlde;
   pair_disp<DO_G, DTYP, SCALE, false, false, false, DHAL>(
      r, r2, rr1, dspscale, aewald, ci, ai, ck, ak, mutik ? 1 : 0, ds, ds, edcut, edoff, dh, e, de, dle, dle2, dlde);
}
}
