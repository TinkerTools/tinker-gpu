#pragma once
#include "ff/image.h"
#include "ff/watermccheap.h"
#include "seq/pair_chgtrn.h"
#include "seq/pair_disp.h"
#include "seq/pair_hal.h"
#include "seq/pair_lj.h"
#include "seq/pair_mpole.h"
#include "seq/pair_mpole_chgpen.h"
#include "seq/pair_repel.h"
#include "seq/pair_vlambda.h"
#include "seq/pairchgtrnaplus.h"

namespace tinker {
/// \ingroup mdintg
/// Turns a multipole by m, the charge kept, the dipole by m and the quadrupole
/// by m Q m^T.
#pragma acc routine seq
SEQ_CUDA
inline void waterMcTurn(const real* restrict m, const real* restrict in, real* restrict out)
{
   const real q[3][3] = {{in[MPL_PME_XX], in[MPL_PME_XY], in[MPL_PME_XZ]}, //
      {in[MPL_PME_XY], in[MPL_PME_YY], in[MPL_PME_YZ]},                    //
      {in[MPL_PME_XZ], in[MPL_PME_YZ], in[MPL_PME_ZZ]}};
   real d[3], t[3][3];
   for (int i = 0; i < 3; ++i) {
      const real* mi = m + 3 * i;
      d[i] = mi[0] * in[MPL_PME_X] + mi[1] * in[MPL_PME_Y] + mi[2] * in[MPL_PME_Z];
      for (int j = 0; j < 3; ++j)
         t[i][j] = mi[0] * q[0][j] + mi[1] * q[1][j] + mi[2] * q[2][j];
   }
   auto el = [&](int i, int j) { return t[i][0] * m[3 * j] + t[i][1] * m[3 * j + 1] + t[i][2] * m[3 * j + 2]; };
   out[MPL_PME_0] = in[MPL_PME_0];
   out[MPL_PME_X] = d[0], out[MPL_PME_Y] = d[1], out[MPL_PME_Z] = d[2];
   out[MPL_PME_XX] = el(0, 0), out[MPL_PME_YY] = el(1, 1), out[MPL_PME_ZZ] = el(2, 2);
   out[MPL_PME_XY] = el(0, 1), out[MPL_PME_XZ] = el(0, 2), out[MPL_PME_YZ] = el(1, 2);
}

/// \ingroup mdintg
/// Atom \c k of the water turned by \c m about its oxygen, as \c ws
/// (WMC_NSITE values).
#pragma acc routine seq
SEQ_CUDA
inline void waterMcCheapSite(const WaterMcCheapTerms& t, const WaterMcCheapDev& p, const WaterMcCheapBody& w, int k,
   const real* restrict m, real* restrict ws)
{
   const int kp = w.vpar[k];
   for (int j = 0; j < 3; ++j) {
      const real x = m[3 * j] * w.b[k][0] + m[3 * j + 1] * w.b[k][1] + m[3 * j + 2] * w.b[k][2];
      const real xp = m[3 * j] * w.b[kp][0] + m[3 * j + 1] * w.b[kp][1] + m[3 * j + 2] * w.b[kp][2];
      ws[WMC_X + j] = x;
      ws[WMC_V + j] = xp + w.vred[k] * (x - xp);
   }
   if (t.elec >= 2 or t.spol != 0)
      waterMcTurn(m, p.rpole[t.a[k]], ws + WMC_M);
   if (t.repel)
      waterMcTurn(m, p.rrepole[t.a[k]], ws + WMC_R);
}

/// \ingroup mdintg
/// The values \c nb of a neighbor relative to the position \c pos, from those
/// in the frame of the batch \c nbr.
#pragma acc routine seq
SEQ_CUDA
inline void waterMcCheapFrom(const real* restrict nbr, const real* restrict pos, TINKER_IMAGE_PARAMS,
   real* restrict nb)
{
   real xr = nbr[WMC_ND] - pos[0], yr = nbr[WMC_ND + 1] - pos[1], zr = nbr[WMC_ND + 2] - pos[2];
   image(xr, yr, zr);
   nb[WMC_ND] = xr, nb[WMC_ND + 1] = yr, nb[WMC_ND + 2] = zr;
   nb[WMC_NV] = xr + nbr[WMC_NV], nb[WMC_NV + 1] = yr + nbr[WMC_NV + 1], nb[WMC_NV + 2] = zr + nbr[WMC_NV + 2];
   nb[WMC_NOV] = nbr[WMC_NOV], nb[WMC_NCT] = nbr[WMC_NCT], nb[WMC_NAL] = nbr[WMC_NAL];
}

/// \ingroup mdintg
/// The cheap energy of water atom \c i, turned and put as \c ws (WMC_NSITE
/// values), with atom \c j of pair class \c mc (pair_mutcls), whose values
/// relative to the point of the oxygen are \c nb (WMC_NNB). Raises \c hit to
/// WMC_HIT if the two come closer than the neighbor allows by more than
/// \c t.edge, and to WMC_EDGE if they come within \c t.edge of it either way,
/// which the host settles.
#pragma acc routine seq
SEQ_CUDA
inline real waterMcCheapPair(const WaterMcCheapTerms& t, const WaterMcCheapDev& p, const real* restrict ws, int i,
   int j, int mc, const real* restrict nb, int& restrict hit)
{
   // from the water atom to the other, as the energy kernels take i to k
   const real xr = nb[WMC_ND + 0] - ws[WMC_X + 0];
   const real yr = nb[WMC_ND + 1] - ws[WMC_X + 1];
   const real zr = nb[WMC_ND + 2] - ws[WMC_X + 2];
   const real r2 = xr * xr + yr * yr + zr * zr;
   const real ov = nb[WMC_NOV];
   if (ov > 0) {
      const real hi = ov + t.edge, lo = ov - t.edge;
      if (r2 < hi * hi) {
         const int h = (lo > 0 and r2 < lo * lo) ? WMC_HIT : WMC_EDGE;
         hit = hit > h ? hit : h;
      }
   }
   if (r2 == 0)
      return 0;
   const real r = REAL_SQRT(r2);
   const real invr = REAL_RECIP(r);
   const real big = t.big;
   real e = 0;

   if (t.elec == 1) {
      e += t.f * p.pchg[i] * p.pchg[j] * invr;
   } else if (t.elec >= 2) {
      const real* mi = ws + WMC_M;
      const real* mk = p.rpole[j];
      real em = 0;
      if (t.elec == 2) {
         PairMPoleGrad pg;
         pair_mpole<true, false, NON_EWALD, 0>(r2, xr, yr, zr, 1,                               //
            mi[MPL_PME_0], mi[MPL_PME_X], mi[MPL_PME_Y], mi[MPL_PME_Z],                      //
            mi[MPL_PME_XX], mi[MPL_PME_XY], mi[MPL_PME_XZ], mi[MPL_PME_YY], mi[MPL_PME_YZ], //
            mi[MPL_PME_ZZ],                                                                  //
            mk[MPL_PME_0], mk[MPL_PME_X], mk[MPL_PME_Y], mk[MPL_PME_Z],                      //
            mk[MPL_PME_XX], mk[MPL_PME_XY], mk[MPL_PME_XZ], mk[MPL_PME_YY], mk[MPL_PME_YZ], //
            mk[MPL_PME_ZZ],                                                                  //
            t.f, 0, em, pg);
      } else {
         PairMPoleGrad pg;
         real poti, potk;
         if (t.elec == 3)
            pair_mpole_chgpen<true, false, NON_EWALD, Chgpen::GORDON1, 0>(r2, xr, yr, zr, 1,          //
               mi[MPL_PME_0], mi[MPL_PME_X], mi[MPL_PME_Y], mi[MPL_PME_Z], p.pcore[i], p.pval[i],     //
               p.palpha[i], mi[MPL_PME_XX], mi[MPL_PME_XY], mi[MPL_PME_XZ], mi[MPL_PME_YY],           //
               mi[MPL_PME_YZ], mi[MPL_PME_ZZ],                                                        //
               mk[MPL_PME_0], mk[MPL_PME_X], mk[MPL_PME_Y], mk[MPL_PME_Z], p.pcore[j], p.pval[j],     //
               p.palpha[j], mk[MPL_PME_XX], mk[MPL_PME_XY], mk[MPL_PME_XZ], mk[MPL_PME_YY],           //
               mk[MPL_PME_YZ], mk[MPL_PME_ZZ],                                                        //
               t.f, 0, em, poti, potk, pg);
         else
            pair_mpole_chgpen<true, false, NON_EWALD, Chgpen::GORDON2, 0>(r2, xr, yr, zr, 1,          //
               mi[MPL_PME_0], mi[MPL_PME_X], mi[MPL_PME_Y], mi[MPL_PME_Z], p.pcore[i], p.pval[i],     //
               p.palpha[i], mi[MPL_PME_XX], mi[MPL_PME_XY], mi[MPL_PME_XZ], mi[MPL_PME_YY],           //
               mi[MPL_PME_YZ], mi[MPL_PME_ZZ],                                                        //
               mk[MPL_PME_0], mk[MPL_PME_X], mk[MPL_PME_Y], mk[MPL_PME_Z], p.pcore[j], p.pval[j],     //
               p.palpha[j], mk[MPL_PME_XX], mk[MPL_PME_XY], mk[MPL_PME_XZ], mk[MPL_PME_YY],           //
               mk[MPL_PME_YZ], mk[MPL_PME_ZZ],                                                        //
               t.f, 0, em, poti, potk, pg);
      }
      e += em;
   }

   // A pair the full energy leaves out (mc < 0) is left out here too.
   if (mc < 0)
      return e;

   if (t.vdw != 0) {
      // between the van der Waals sites, which a reduction factor moves toward
      // the neighbor of an atom
      const real vx = nb[WMC_NV + 0] - ws[WMC_V + 0];
      const real vy = nb[WMC_NV + 1] - ws[WMC_V + 1];
      const real vz = nb[WMC_NV + 2] - ws[WMC_V + 2];
      const real rv = REAL_SQRT(vx * vx + vy * vy + vz * vz);
      const int row = p.jvdw[i] * p.njvdw + p.jvdw[j];
      const real rad = p.radmin[row], eps = p.epsilon[row];
      const SoftCoreLmda lp = pair_vdw_softcore<true>(mc, t.vs1, t.vs2);
      real ev = 0, dev;
      if (rv > 0) {
         if (t.vdw == 1)
            pair_hal<false, 1, false, false, false>(rv, 1, rad, eps, big, big, lp, t.ghal, t.dhal, ev, dev, nullptr,
               false);
         else
            pair_lj_v0<false, true>(rv, REAL_RECIP(rv), lp, rad, eps, ev, dev);
      }
      e += REAL_MIN(ev, t.cap);
   }

   if (t.repel) {
      const real* ri = ws + WMC_R;
      const real* rk = p.rrepole[j];
      real er;
      PairRepelGrad pg;
      pair_repel<false>(r2, 1, mc > 0, pair_softcore(mc == 2, t.rs1, t.rs2), big, big, xr, yr, zr, //
         p.sizpr[i], p.dmppr[i], p.elepr[i],                                                       //
         ri[MPL_PME_0], ri[MPL_PME_X], ri[MPL_PME_Y], ri[MPL_PME_Z],                               //
         ri[MPL_PME_XX], ri[MPL_PME_XY], ri[MPL_PME_XZ], ri[MPL_PME_YY], ri[MPL_PME_YZ],          //
         ri[MPL_PME_ZZ],                                                                           //
         p.sizpr[j], p.dmppr[j], p.elepr[j],                                                       //
         rk[MPL_PME_0], rk[MPL_PME_X], rk[MPL_PME_Y], rk[MPL_PME_Z],                               //
         rk[MPL_PME_XX], rk[MPL_PME_XY], rk[MPL_PME_XZ], rk[MPL_PME_YY], rk[MPL_PME_YZ],          //
         rk[MPL_PME_ZZ], er, pg);
      e += REAL_MIN(er, t.cap);
   }

   if (t.disp) {
      real ed, ded, dle, dle2, dlde;
      const DispHal dh = {big, big, true};
      pair_disp<false, NON_EWALD_TAPER, 1, false, false, false, false>(r, r2, invr, 1, 0, p.csix[i], p.adisp[i],
         p.csix[j], p.adisp[j], mc, t.ds1, t.ds2, big, big, dh, ed, ded, dle, dle2, dlde);
      e += ed;
   }

   const real ctw = nb[WMC_NCT];
   if (t.ct != 0 and ctw != 0) {
      e_prec ec, dec;
      if (t.ct == 1)
         pair_chgtrn<false>(r, big, big, 1, t.f, p.dmpct[i], p.chgct[i], p.dmpct[j], p.chgct[j], 1, ec, dec);
      else
         pair_chgtrn_aplus<false>(r, big, big, 1, t.f, p.dmpct[i], p.chgct[i], p.dmpct[j], p.chgct[j], 1, ec, dec);
      e += ctw * ec;
   }
   return e;
}

/// \ingroup mdintg
/// Adds to \c f the field of atom \c i, of multipole \c m, on atom \c k at the
/// separation (xr,yr,zr) from it, damped by erfc(aew r) and by the Thole factors of
/// the pair, and 0 past \c t.rpol.
#pragma acc routine seq
SEQ_CUDA
inline void waterMcField(const WaterMcCheapTerms& t, const WaterMcCheapDev& p, int i, int k, const real* restrict m,
   real xr, real yr, real zr, real3& restrict f)
{
   const real r2 = xr * xr + yr * yr + zr * zr;
   if (r2 > t.rpol * t.rpol or r2 == 0)
      return;
   const real r = REAL_SQRT(r2), invr = REAL_RECIP(r), rr2 = invr * invr;
   const real rr3 = invr * rr2, rr5 = 3 * rr3 * rr2, rr7 = 5 * rr5 * rr2;
   // not damp_ewald(), which may take the damping of the prolate PME
   const real ar = t.aew * r, a2 = 2 * t.aew * t.aew;
   const real ex = 2 * t.aew * REAL_EXP(-ar * ar) / sqrtpi;
   real b3 = (REAL_ERFC(ar) * invr + ex) * rr2;
   real b5 = (3 * b3 + a2 * ex) * rr2;
   real b7 = (5 * b5 + a2 * a2 * ex) * rr2;
   real s3, s5, s7;
   dmpthole3_a(r, p.thlval[p.njpolar * p.jpolar[i] + p.jpolar[k]], p.pdamp[i], p.pdamp[k], s3, s5, s7);
   b3 -= (1 - s3) * rr3;
   b5 -= (1 - s5) * rr5;
   b7 -= (1 - s7) * rr7;
   const real qx = m[MPL_PME_XX] * xr + m[MPL_PME_XY] * yr + m[MPL_PME_XZ] * zr;
   const real qy = m[MPL_PME_XY] * xr + m[MPL_PME_YY] * yr + m[MPL_PME_YZ] * zr;
   const real qz = m[MPL_PME_XZ] * xr + m[MPL_PME_YZ] * yr + m[MPL_PME_ZZ] * zr;
   const real dr = m[MPL_PME_X] * xr + m[MPL_PME_Y] * yr + m[MPL_PME_Z] * zr;
   const real c = b3 * m[MPL_PME_0] + b5 * dr + b7 * (qx * xr + qy * yr + qz * zr);
   f.x += xr * c - b3 * m[MPL_PME_X] - 2 * b5 * qx;
   f.y += yr * c - b3 * m[MPL_PME_Y] - 2 * b5 * qy;
   f.z += zr * c - b3 * m[MPL_PME_Z] - 2 * b5 * qz;
}

/// \ingroup mdintg
/// What the water, turned and put as the three atoms of \c ws, adds to al F^2 of
/// neighbor \c j, whose values relative to the point of the oxygen are \c nb and
/// on which the other atoms put the field \c env. Adds the field of the neighbor
/// on each water atom to \c fw, 3 values each.
#pragma acc routine seq
SEQ_CUDA
inline real waterMcPolarPair(const WaterMcCheapTerms& t, const WaterMcCheapDev& p, const real* restrict ws, int j,
   const real* restrict nb, const real* restrict env, real* restrict fw)
{
   real3 fn = make_real3(0, 0, 0);
   for (int w = 0; w < 3; ++w) {
      const real* s = ws + w * WMC_NSITE;
      const real xr = nb[WMC_ND + 0] - s[WMC_X + 0];
      const real yr = nb[WMC_ND + 1] - s[WMC_X + 1];
      const real zr = nb[WMC_ND + 2] - s[WMC_X + 2];
      real3 f = make_real3(0, 0, 0);
      waterMcField(t, p, t.a[w], j, s + WMC_M, xr, yr, zr, fn);
      waterMcField(t, p, j, t.a[w], p.rpole[j], -xr, -yr, -zr, f);
      fw[3 * w + 0] += f.x;
      fw[3 * w + 1] += f.y;
      fw[3 * w + 2] += f.z;
   }
   return nb[WMC_NAL] * (fn.x * (2 * env[0] + fn.x) + fn.y * (2 * env[1] + fn.y) + fn.z * (2 * env[2] + fn.z));
}
}
