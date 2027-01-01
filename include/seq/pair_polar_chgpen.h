#pragma once
#include "seq/damp_hippo.h"
#include "seq/pair_polar.h"

namespace tinker {
/// The induced dipoles of a pair with charge penetration: the energy, the force, and the field and field gradient of
/// the dipole of either site at the other, for the torques.
#pragma acc routine seq
template <bool do_e, bool do_g, class ETYP, int CFLX>
SEQ_CUDA
inline void pair_polar_chgpen(real r2, real xr, real yr, real zr, real dscale, real wscale,    //
   real ci, real dix, real diy, real diz, real corei, real vali, real alphai,                      //
   real qixx, real qixy, real qixz, real qiyy, real qiyz, real qizz, real uix, real uiy, real uiz, //
   real ck, real dkx, real dky, real dkz, real corek, real valk, real alphak,                      //
   real qkxx, real qkxy, real qkxz, real qkyy, real qkyz, real qkzz, real ukx, real uky, real ukz, //
   real f, real aewald, real& restrict e, real& restrict poti, real& restrict potk, PairPolarGrad& restrict pgrad)
{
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
   real uir = uix * xr + uiy * yr + uiz * zr;
   real ukr = ukx * xr + uky * yr + ukz * zr;

   real r = REAL_SQRT(r2);
   // the same root in every kernel version (see REAL_RSQRT_V2)
   real invr1 = REAL_RSQRT_V2(r2);
   real rr2 = invr1 * invr1;
   real f2 = 2 * f;
   real rr1 = f2 * invr1;
   real rr3 = rr1 * rr2;
   real rr5 = 3 * rr3 * rr2;
   real rr7 = 5 * rr5 * rr2;
   real rr9 = 7 * rr7 * rr2;

   real bn[5], one = 1;
   real dmpi[5], dmpk[5], dmpik[6];
   damp_pole_v2c<9>(dmpik, dmpi, dmpk, r, alphai, alphak);
   if CONSTEXPR (eq<ETYP, EWALD>()) {
      one = damp_ewald_pair<do_g ? 5 : 4>(bn, r, invr1, rr2, aewald, dscale != 1 or wscale != 1);
      bn[1] *= f2;
      bn[2] *= f2;
      bn[3] *= f2;
      bn[4] *= f2;
   } else {
      bn[1] = rr3;
      bn[2] = rr5;
      bn[3] = rr7;
      bn[4] = rr9;
   }
   real d = one - dscale, d3 = dscale * rr3, d5 = dscale * rr5, d7 = dscale * rr7, d9 = dscale * rr9;
   real u3 = bn[1] - d * rr3, u5 = bn[2] - d * rr5, u7 = bn[3] - d * rr7, u9 = bn[4] - d * rr9;
   real rr3i = u3 - d3 * dmpi[1], rr3k = u3 - d3 * dmpk[1];
   real rr5i = u5 - d5 * dmpi[2], rr5k = u5 - d5 * dmpk[2];
   real rr7i = u7 - d7 * dmpi[3], rr7k = u7 - d7 * dmpk[3];
   real rr9i = u9 - d9 * dmpi[4], rr9k = u9 - d9 * dmpk[4];
   real qi = corei + vali, qk = corek + valk;
   real gk3 = qk * u3 - valk * d3 * dmpk[1], gi3 = qi * u3 - vali * d3 * dmpi[1];
   real diu = dix * ukx + diy * uky + diz * ukz;
   real dku = dkx * uix + dky * uiy + dkz * uiz;
   real qiu = qix * ukx + qiy * uky + qiz * ukz;
   real qku = qkx * uix + qky * uiy + qkz * uiz;
   if CONSTEXPR (do_e)
      e = 0.5f * (uir * gk3 - ukr * gi3 + diu * rr3i + dku * rr3k + 2 * (qiu * rr5i - qku * rr5k) - dkr * uir * rr5k - dir * ukr * rr5i
             + qkr * uir * rr7k - qir * ukr * rr7i);
   if CONSTEXPR (do_g) {
      real w = one - wscale;
      real uu5 = bn[2] - w * rr5 - wscale * rr5 * dmpik[2];
      real uu7 = bn[3] - w * rr7 - wscale * rr7 * dmpik[3];
      real uik = uix * ukx + uiy * uky + uiz * ukz;
      real gk5 = qk * u5 - valk * d5 * dmpk[2], gi5 = qi * u5 - vali * d5 * dmpi[2];
      real de = uir * gk5 - ukr * gi5 + diu * rr5i + dku * rr5k - dkr * uir * rr7k - dir * ukr * rr7i + 2 * (qiu * rr7i - qku * rr7k)
         + qkr * uir * rr9k - qir * ukr * rr9i + uik * uu5 - uir * ukr * uu7;
      real termi = -gk3 + dkr * rr5k - qkr * rr7k + ukr * uu5;
      real termk = gi3 + dir * rr5i + qir * rr7i + uir * uu5;
      if CONSTEXPR (CFLX) {
         poti = -ukr * rr3i;
         potk = uir * rr3k;
      }
      real ti = -rr5i * ukr, tk = -rr5k * uir;
      real vkx = 2 * rr5i * ukx, vky = 2 * rr5i * uky, vkz = 2 * rr5i * ukz;
      real vix = 2 * rr5k * uix, viy = 2 * rr5k * uiy, viz = 2 * rr5k * uiz;
      real si = 2 * ukr * rr7i, sk = -2 * uir * rr7k;
      pgrad.frcx = de * xr - ti * dix - tk * dkx + termi * uix + termk * ukx + si * qix + sk * qkx + vix * qkxx + viy * qkxy + viz * qkxz
         - vkx * qixx - vky * qixy - vkz * qixz;
      pgrad.frcy = de * yr - ti * diy - tk * dky + termi * uiy + termk * uky + si * qiy + sk * qky + vix * qkxy + viy * qkyy + viz * qkyz
         - vkx * qixy - vky * qiyy - vkz * qiyz;
      pgrad.frcz = de * zr - ti * diz - tk * dkz + termi * uiz + termk * ukz + si * qiz + sk * qkz + vix * qkxz + viy * qkyz + viz * qkzz
         - vkx * qixz - vky * qiyz - vkz * qizz;
      pgrad.ufldi[0] = rr3i * ukx + xr * ti;
      pgrad.ufldi[1] = rr3i * uky + yr * ti;
      pgrad.ufldi[2] = rr3i * ukz + zr * ti;
      pgrad.ufldk[0] = rr3k * uix + xr * tk;
      pgrad.ufldk[1] = rr3k * uiy + yr * tk;
      pgrad.ufldk[2] = rr3k * uiz + zr * tk;
      // r times (2 rr5 u - rr7 ur r / 2), symmetrized
      real hi = -0.5f * rr7i * ukr, hk = -0.5f * rr7k * uir;
      real pix = vkx + hi * xr, piy = vky + hi * yr, piz = vkz + hi * zr;
      real pkx = vix + hk * xr, pky = viy + hk * yr, pkz = viz + hk * zr;
      pix += hi * xr, piy += hi * yr, piz += hi * zr;
      pkx += hk * xr, pky += hk * yr, pkz += hk * zr;
      pgrad.dufldi[0] = xr * pix;
      pgrad.dufldi[1] = xr * piy + yr * pix;
      pgrad.dufldi[2] = yr * piy;
      pgrad.dufldi[3] = xr * piz + zr * pix;
      pgrad.dufldi[4] = yr * piz + zr * piy;
      pgrad.dufldi[5] = zr * piz;
      pgrad.dufldk[0] = -xr * pkx;
      pgrad.dufldk[1] = -(xr * pky + yr * pkx);
      pgrad.dufldk[2] = -yr * pky;
      pgrad.dufldk[3] = -(xr * pkz + zr * pkx);
      pgrad.dufldk[4] = -(yr * pkz + zr * pky);
      pgrad.dufldk[5] = -zr * pkz;
   }
}
}
