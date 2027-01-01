#pragma once
#include "ff/hippo/chgpen.h"
#include "seq/damp.h"
#include "seq/damp_hippo.h"
#include "seq/dampaplus.h"
#include "seq/pair_mpole.h"
#include "seq/pyrpe.h"

namespace tinker {
/// The polarizability damping of an AMOEBA+ pair: the widths of the two sites, and the Thole values of the pair for the
/// direct and for the mutual field.
struct PairThole
{
   real pdi, pdk, pgd, pga;
};

/// The permanent multipoles of a pair with charge penetration and, with \c POL, its one set of induced dipoles: the
/// energy of the multipoles, and the force, torques and flux potentials of both. The energy of the dipoles comes from
/// the dot product.
///
/// An induced dipole enters like a permanent one, but its field is damped on its own (rrNi, rrNk), so most of its force
/// and torque joins the coefficients of the permanent pair.
///
/// HIPPO (GORDON1) and AMOEBA+ (GORDON2) damp the multipoles differently. HIPPO damps the field of a dipole by the
/// penetration of the permanent site, and AMOEBA+ by the polarizabilities of both (\c th), for the total charges.
#pragma acc routine seq
template <bool do_e, bool do_g, class ETYP, Chgpen CP, int CFLX, bool POL, bool PYR = false>
SEQ_CUDA
inline void pair_mplar_chgpen(real r2, real xr, real yr, real zr, real mscale, real dscale, real wscale, //
   real ci, real dix, real diy, real diz, real corei, real vali, real alphai,                              //
   real qixx, real qixy, real qixz, real qiyy, real qiyz, real qizz, real uix, real uiy, real uiz,         //
   real ck, real dkx, real dky, real dkz, real corek, real valk, real alphak,                              //
   real qkxx, real qkxy, real qkxz, real qkyy, real qkyz, real qkzz, real ukx, real uky, real ukz,         //
   real f, real aewald, real& restrict e, real& restrict poti, real& restrict potk, PairMPoleGrad& restrict pgrad,
   // with PYR, dM/du of either site that is a pyramid site, or null, and the
   // derivatives of the pair energy with u at the two sites (dpyramid.f:pyrpair)
   const real* restrict dmi = nullptr, const real* restrict dmk = nullptr, real* restrict dui = nullptr,
   real* restrict duk = nullptr, PairThole th = PairThole())
{
   static_assert(CP == Chgpen::GORDON1 or CP == Chgpen::GORDON2, "");
   static_assert(do_g or not PYR, "the derivatives with u follow the torques of a gradient");
   static_assert(not(POL and PYR), "the derivatives with u leave out the induced dipoles");
   real r = REAL_SQRT(r2);
   // the same root in every kernel version (see REAL_RSQRT_V2)
   real invr1 = REAL_RSQRT_V2(r2);
   real rr2 = invr1 * invr1;

   real dmpi[5], dmpk[5], dmpik[6];
   real bn[6], one = 1;

   real rr1 = f * invr1;
   real rr3 = rr1 * rr2;
   real rr5 = 3 * rr3 * rr2;
   real rr7 = 5 * rr5 * rr2;
   real rr9 = 7 * rr7 * rr2;
   real rr11 = 9 * rr9 * rr2;

   real dir = dix * xr + diy * yr + diz * zr;
   real qix = qixx * xr + qixy * yr + qixz * zr;
   real qiy = qixy * xr + qiyy * yr + qiyz * zr;
   real qiz = qixz * xr + qiyz * yr + qizz * zr;
   real qir = qix * xr + qiy * yr + qiz * zr;
   real dkr = dkx * xr + dky * yr + dkz * zr;
   real qkx = qkxx * xr + qkxy * yr + qkxz * zr;
   real qky = qkxy * xr + qkyy * yr + qkyz * zr;
   real qkz = qkxz * xr + qkyz * yr + qkzz * zr;
   real qkr = qkx * xr + qky * yr + qkz * zr;
   real dik = dix * dkx + diy * dky + diz * dkz;
   real qik = qix * qkx + qiy * qky + qiz * qkz;
   real diqk = dix * qkx + diy * qky + diz * qkz;
   real dkqi = dkx * qix + dky * qiy + dkz * qiz;
   real qiqk = 2 * (qixy * qkxy + qixz * qkxz + qiyz * qkyz) + qixx * qkxx + qiyy * qkyy + qizz * qkzz;

   real term4ik = dir * qkr - dkr * qir - 4 * qik;
   real term5ik = qir * qkr;
   real term6ik = 2 * (dkqi - diqk + qiqk) - dir * dkr;

   // the penetration terms, 1 - damping factors
   constexpr int order = do_g ? 11 : 9;
   if CONSTEXPR (CP == Chgpen::GORDON1)
      damp_pole_v2c<order>(dmpik, dmpi, dmpk, r, alphai, alphak);
   else
      damp_gordon2<order>(dmpik, dmpi, dmpk, r, alphai, alphak);

   if CONSTEXPR (eq<ETYP, EWALD>()) {
      const bool scaled = mscale != 1 or (POL and (dscale != 1 or wscale != 1));
      one = damp_ewald_pair<do_g ? 6 : 5>(bn, r, invr1, rr2, aewald, scaled);
      bn[0] *= f;
      bn[1] *= f;
      bn[2] *= f;
      bn[3] *= f;
      bn[4] *= f;
      if CONSTEXPR (do_g)
         bn[5] *= f;
   } else {
      bn[0] = rr1;
      bn[1] = rr3;
      bn[2] = rr5;
      bn[3] = rr7;
      bn[4] = rr9;
      if CONSTEXPR (do_g)
         bn[5] = rr11;
   }

   // A damped factor is the scaled undamped factor rrNs less mscale*p*rrN, where
   // the penetration terms p (dmpi, dmpk, dmpik) decay like exp(-alpha*r). The
   // core-core, core-valence and valence-valence products are each thousands of
   // kcal/mol and cancel down to the total-charge interaction, so summed apart
   // they lose ~1e-3 kcal/mol in float. Grouped around the total charges, only
   // the small p terms are left to add.
   real m = one - mscale;
   real rr1s = bn[0] - m * rr1, w1 = mscale * rr1;
   real rr3s = bn[1] - m * rr3, w3 = mscale * rr3;
   real rr5s = bn[2] - m * rr5, w5 = mscale * rr5;
   real rr7s = bn[3] - m * rr7, w7 = mscale * rr7;
   real rr9s = bn[4] - m * rr9, w9 = mscale * rr9;
   real rr3ik = rr3s - dmpik[1] * w3;
   real rr5ik = rr5s - dmpik[2] * w5;
   real rr7ik = rr7s - dmpik[3] * w7;
   real rr9ik = rr9s - dmpik[4] * w9;

   // Total charges; corei + vali is what the separate products add up to.
   real qi = corei + vali;
   real qk = corek + valk;
   // Charge of k seen at i (fk), and of i seen at k (fi), through the damping
   // of the other site: fkN = corek*rrNi + valk*rrNik, fiN = corei*rrNk + vali*rrNik.
   real fk3 = qk * rr3s - w3 * (corek * dmpi[1] + valk * dmpik[1]);
   real fi3 = qi * rr3s - w3 * (corei * dmpk[1] + vali * dmpik[1]);
   real fk5 = qk * rr5s - w5 * (corek * dmpi[2] + valk * dmpik[2]);
   real fi5 = qi * rr5s - w5 * (corei * dmpk[2] + vali * dmpik[2]);

   // the derivatives with u: the charge of the other site seen through the
   // damping, fk3 = corek*rr3i + valk*rr3ik and so on, is the core and valence
   // part of pyrpe in this grouped form
   if CONSTEXPR (PYR) {
      real pmi[MPL_TOTAL] = {ci, dix, diy, diz, qixx, qiyy, qizz, qixy, qixz, qiyz};
      real pmk[MPL_TOTAL] = {ck, dkx, dky, dkz, qkxx, qkyy, qkzz, qkxy, qkxz, qkyz};
      if (dmi)
         *dui += pyrPe(xr, yr, zr, dmi, pmk, 1, 0, fk3, fk5, rr3ik, rr5ik, rr7ik, rr9ik);
      if (dmk)
         *duk += pyrPe(-xr, -yr, -zr, dmk, pmi, 1, 0, fi3, fi5, rr3ik, rr5ik, rr7ik, rr9ik);
   }

   if CONSTEXPR (do_e) {
      real cc1 = qi * qk * rr1s - w1 * (corek * vali * dmpi[0] + corei * valk * dmpk[0] + vali * valk * dmpik[0]);
      e = cc1 + dir * fk3 - dkr * fi3 + dik * rr3ik + qir * fk5 + qkr * fi5 + term6ik * rr5ik + term4ik * rr7ik + term5ik * rr9ik;
   }

   if CONSTEXPR (do_g) {
      real qixk = qixx * qkx + qixy * qky + qixz * qkz;
      real qiyk = qixy * qkx + qiyy * qky + qiyz * qkz;
      real qizk = qixz * qkx + qiyz * qky + qizz * qkz;
      real qkxi = qkxx * qix + qkxy * qiy + qkxz * qiz;
      real qkyi = qkxy * qix + qkyy * qiy + qkyz * qiz;
      real qkzi = qkxz * qix + qkyz * qiy + qkzz * qiz;

      real rr11ik = bn[5] - m * rr11 - dmpik[5] * mscale * rr11;
      real fk7 = qk * rr7s - w7 * (corek * dmpi[3] + valk * dmpik[3]);
      real fi7 = qi * rr7s - w7 * (corei * dmpk[3] + vali * dmpik[3]);
      real cc3 = qi * qk * rr3s - w3 * (corek * vali * dmpi[1] + corei * valk * dmpk[1] + vali * valk * dmpik[1]);
      real de = cc3 + dir * fk5 - dkr * fi5 + dik * rr5ik + qir * fk7 + qkr * fi7 + term6ik * rr7ik + term4ik * rr9ik + term5ik * rr11ik;

      real term1 = -fk3 + dkr * rr5ik - qkr * rr7ik;
      real term2 = fi3 + dir * rr5ik + qir * rr7ik;
      real term3 = 2 * rr5ik;
      real term4 = -2 * (fk5 - dkr * rr7ik + qkr * rr9ik);
      real term5 = -2 * (fi5 + dir * rr7ik + qir * rr9ik);
      real term6 = 4 * rr7ik;

      if CONSTEXPR (CFLX) {
         poti = qk * rr1s - w1 * (corek * dmpi[0] + valk * dmpik[0]) - dkr * rr3ik + qkr * rr5ik;
         potk = qi * rr1s - w1 * (corei * dmpk[0] + vali * dmpik[0]) + dir * rr3ik + qir * rr5ik;
      }

      // Every torque is a cross product with the dipole, r, or the quadrupole times r. di is crossed with
      //    ai = term1 r - rr3ik dk - rr3i uk,
      // and the dipoles that multiply the quadrupole of i are vk = 2 rr5ik dk + 2 rr5i uk; likewise ak and vi.
      real aix = -rr3ik * dkx, aiy = -rr3ik * dky, aiz = -rr3ik * dkz;
      real akx = -rr3ik * dix, aky = -rr3ik * diy, akz = -rr3ik * diz;
      real vkx = term3 * dkx, vky = term3 * dky, vkz = term3 * dkz;
      real vix = term3 * dix, viy = term3 * diy, viz = term3 * diz;
      // the parts of the torques without ai, ak or r, which are opposite but for the induced dipoles
      real pix = vky * qiz - vkz * qiy + viy * qkz - viz * qky
         - 2 * term3 * (qixy * qkxz + qiyy * qkyz + qiyz * qkzz - qixz * qkxy - qiyz * qkyy - qizz * qkyz) - term6 * (qky * qiz - qkz * qiy);
      real piy = vkz * qix - vkx * qiz + viz * qkx - vix * qkz
         - 2 * term3 * (qixz * qkxx + qiyz * qkxy + qizz * qkxz - qixx * qkxz - qixy * qkyz - qixz * qkzz) - term6 * (qkz * qix - qkx * qiz);
      real piz = vkx * qiy - vky * qix + vix * qky - viy * qkx
         - 2 * term3 * (qixx * qkxy + qixy * qkyy + qixz * qkyz - qixy * qkxx - qiyy * qkxy - qiyz * qkxz) - term6 * (qkx * qiy - qky * qix);
      real pkx = -pix, pky = -piy, pkz = -piz;

      if CONSTEXPR (POL) {
         // The factors of the field of a dipole at either site, and gsN, usN, rsN, less their slopes over r: with
         // the damping of the permanent site alone, or of both for two induced dipoles, these are the next factors.
         real d = one - dscale, d3 = dscale * rr3, d5 = dscale * rr5, d7 = dscale * rr7, d9 = dscale * rr9;
         real u3 = bn[1] - d * rr3, u5 = bn[2] - d * rr5, u7 = bn[3] - d * rr7, u9 = bn[4] - d * rr9;
         real w = one - wscale;
         real rr3i, rr3k, rr5i, rr5k, rr7i, rr7k, uu5, gk3, gi3;
         real rs5i, rs5k, rs7i, rs7k, rs9i, rs9k, us5, us7, gs5k, gs5i;
         if CONSTEXPR (CP == Chgpen::GORDON1) {
            rr3i = u3 - d3 * dmpi[1], rr3k = u3 - d3 * dmpk[1];
            rr5i = u5 - d5 * dmpi[2], rr5k = u5 - d5 * dmpk[2];
            rr7i = u7 - d7 * dmpi[3], rr7k = u7 - d7 * dmpk[3];
            rs5i = rr5i, rs5k = rr5k;
            rs7i = rr7i, rs7k = rr7k;
            rs9i = u9 - d9 * dmpi[4], rs9k = u9 - d9 * dmpk[4];
            uu5 = bn[2] - w * rr5 - wscale * rr5 * dmpik[2];
            us5 = uu5;
            us7 = bn[3] - w * rr7 - wscale * rr7 * dmpik[3];
            // the charges: gkN = corek*rrNcore + valk*rrNk
            gk3 = qk * u3 - valk * d3 * dmpk[1], gi3 = qi * u3 - vali * d3 * dmpi[1];
            gs5k = qk * u5 - valk * d5 * dmpk[2], gs5i = qi * u5 - vali * d5 * dmpi[2];
         } else {
            real ex3, ex5, ex7, rc3, rc5, rc7;
            dmpaplus3r_a(r, rr2, th.pgd, th.pdi, th.pdk, ex3, ex5, ex7, rc3, rc5, rc7);
            rr3i = u3 - d3 * ex3, rr3k = rr3i;
            rr5i = u5 - d5 * ex5, rr5k = rr5i;
            rr7i = u7 - d7 * ex7, rr7k = rr7i;
            rs5i = u5 - d5 * ex3 - d3 * rc3, rs5k = rs5i;
            rs7i = u7 - d7 * ex5 - d5 * rc5, rs7k = rs7i;
            rs9i = u9 - d9 * ex7 - d7 * rc7, rs9k = rs9i;
            gk3 = ck * rr3i, gi3 = ci * rr3i;
            gs5k = ck * rs5i, gs5i = ci * rs5i;
            dmpthole3r_a(r, rr2, th.pga, th.pdi, th.pdk, ex3, ex5, ex7, rc3, rc5, rc7);
            uu5 = bn[2] - w * rr5 - wscale * rr5 * ex5;
            us5 = bn[2] - w * rr5 - wscale * (rr5 * ex3 + rr3 * rc3);
            us7 = bn[3] - w * rr7 - wscale * (rr7 * ex5 + rr5 * rc5);
         }

         real uir = uix * xr + uiy * yr + uiz * zr;
         real ukr = ukx * xr + uky * yr + ukz * zr;
         real uik = uix * ukx + uiy * uky + uiz * ukz;
         real diu = dix * ukx + diy * uky + diz * ukz;
         real dku = dkx * uix + dky * uiy + dkz * uiz;
         real qiu = qix * ukx + qiy * uky + qiz * ukz;
         real qku = qkx * uix + qky * uiy + qkz * uiz;

         de += uir * (gs5k - dkr * rs7k + qkr * rs9k) - ukr * (gs5i + dir * rs7i + qir * rs9i) + diu * rs5i
            + dku * rs5k + 2 * (qiu * rs7i - qku * rs7k) + uik * us5 - uir * ukr * us7;
         real termi = -gk3 + dkr * rr5k - qkr * rr7k + ukr * uu5;
         real termk = gi3 + dir * rr5i + qir * rr7i + uir * uu5;
         term1 += ukr * rr5i;
         term2 += uir * rr5k;
         term4 += 2 * ukr * rr7i;
         term5 -= 2 * uir * rr7k;
         pgrad.frcx = termi * uix + termk * ukx;
         pgrad.frcy = termi * uiy + termk * uky;
         pgrad.frcz = termi * uiz + termk * ukz;

         if CONSTEXPR (CFLX) {
            poti -= ukr * rr3i;
            potk += uir * rr3k;
         }

         aix -= rr3i * ukx, aiy -= rr3i * uky, aiz -= rr3i * ukz;
         akx -= rr3k * uix, aky -= rr3k * uiy, akz -= rr3k * uiz;
         real wkx = 2 * rr5i * ukx, wky = 2 * rr5i * uky, wkz = 2 * rr5i * ukz;
         real wix = 2 * rr5k * uix, wiy = 2 * rr5k * uiy, wiz = 2 * rr5k * uiz;
         vkx += wkx, vky += wky, vkz += wkz;
         vix += wix, viy += wiy, viz += wiz;
         pix += wky * qiz - wkz * qiy;
         piy += wkz * qix - wkx * qiz;
         piz += wkx * qiy - wky * qix;
         pkx -= wiy * qkz - wiz * qky;
         pky -= wiz * qkx - wix * qkz;
         pkz -= wix * qky - wiy * qkx;
      } else {
         pgrad.frcx = 0;
         pgrad.frcy = 0;
         pgrad.frcz = 0;
      }

      aix += term1 * xr, aiy += term1 * yr, aiz += term1 * zr;
      akx += term2 * xr, aky += term2 * yr, akz += term2 * zr;
      real viqkx = vix * qkxx + viy * qkxy + viz * qkxz;
      real viqky = vix * qkxy + viy * qkyy + viz * qkyz;
      real viqkz = vix * qkxz + viy * qkyz + viz * qkzz;
      real vkqix = vkx * qixx + vky * qixy + vkz * qixz;
      real vkqiy = vkx * qixy + vky * qiyy + vkz * qiyz;
      real vkqiz = vkx * qixz + vky * qiyz + vkz * qizz;

      pgrad.frcx += de * xr + term1 * dix + term2 * dkx + (viqkx - vkqix) + term4 * qix + term5 * qkx + term6 * (qixk + qkxi);
      pgrad.frcy += de * yr + term1 * diy + term2 * dky + (viqky - vkqiy) + term4 * qiy + term5 * qky + term6 * (qiyk + qkyi);
      pgrad.frcz += de * zr + term1 * diz + term2 * dkz + (viqkz - vkqiz) + term4 * qiz + term5 * qkz + term6 * (qizk + qkzi);

      // what is crossed with r
      real bix = vkqix - term4 * qix - term6 * qixk;
      real biy = vkqiy - term4 * qiy - term6 * qiyk;
      real biz = vkqiz - term4 * qiz - term6 * qizk;
      real bkx = -viqkx - term5 * qkx - term6 * qkxi;
      real bky = -viqky - term5 * qky - term6 * qkyi;
      real bkz = -viqkz - term5 * qkz - term6 * qkzi;

      pgrad.ttmi[0] = diy * aiz - diz * aiy + biz * yr - biy * zr + pix;
      pgrad.ttmi[1] = diz * aix - dix * aiz + bix * zr - biz * xr + piy;
      pgrad.ttmi[2] = dix * aiy - diy * aix + biy * xr - bix * yr + piz;
      pgrad.ttmk[0] = dky * akz - dkz * aky + bkz * yr - bky * zr + pkx;
      pgrad.ttmk[1] = dkz * akx - dkx * akz + bkx * zr - bkz * xr + pky;
      pgrad.ttmk[2] = dkx * aky - dky * akx + bky * xr - bkx * yr + pkz;
   }
}

/// The permanent multipoles of a pair with charge penetration.
#pragma acc routine seq
template <bool do_e, bool do_g, class ETYP, Chgpen CP, int CFLX, bool PYR = false>
SEQ_CUDA
inline void pair_mpole_chgpen(real r2, real xr, real yr, real zr, real mscale,        //
   real ci, real dix, real diy, real diz, real corei, real vali, real alphai,         //
   real qixx, real qixy, real qixz, real qiyy, real qiyz, real qizz,                  //
   real ck, real dkx, real dky, real dkz, real corek, real valk, real alphak,         //
   real qkxx, real qkxy, real qkxz, real qkyy, real qkyz, real qkzz,                  //
   real f, real aewald, real& restrict e, real& restrict poti, real& restrict potk, PairMPoleGrad& restrict pgrad,
   const real* restrict dmi = nullptr, const real* restrict dmk = nullptr, real* restrict dui = nullptr,
   real* restrict duk = nullptr)
{
   pair_mplar_chgpen<do_e, do_g, ETYP, CP, CFLX, false, PYR>(r2, xr, yr, zr, mscale, 1, 1, //
      ci, dix, diy, diz, corei, vali, alphai, qixx, qixy, qixz, qiyy, qiyz, qizz, 0, 0, 0, //
      ck, dkx, dky, dkz, corek, valk, alphak, qkxx, qkxy, qkxz, qkyy, qkyz, qkzz, 0, 0, 0, //
      f, aewald, e, poti, potk, pgrad, dmi, dmk, dui, duk);
}
}
