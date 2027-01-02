#pragma once
#include "ff/amoeba/mpole.h"
#include "math/realn.h"
#include "seq/damp.h"
#include "seq/pyrpe.h"
#include "tool/rcman.h"

// The fused permanent multipole plus polarization pair interaction, in the
// quasi-internal frame. It lives here rather than in emplar.cu so that the
// ordinary and the dual topology kernels can each compile in their own
// translation unit.

namespace tinker {
// Rt Q = G
__device__
inline void rotQI2GVector(const real (&restrict rot)[3][3], real3 qif, real3& restrict glf)
{
   glf = make_real3(dot3(rot[0][0], rot[1][0], rot[2][0], qif), dot3(rot[0][1], rot[1][1], rot[2][1], qif),
      dot3(rot[0][2], rot[1][2], rot[2][2], qif));
}

// R G = Q
__device__
inline void rotG2QIVector(const real (&restrict rot)[3][3], real3 glf, real3& restrict qif)
{
   qif = make_real3(dot3(rot[0][0], rot[0][1], rot[0][2], glf), dot3(rot[1][0], rot[1][1], rot[1][2], glf),
      dot3(rot[2][0], rot[2][1], rot[2][2], glf));
}

// R G Rt = Q
__device__
inline void rotG2QIMat_v1(const real (&restrict rot)[3][3],                 //
   real glxx, real glxy, real glxz, real glyy, real glyz, real glzz, //
   real& restrict qixx, real& restrict qixy, real& restrict qixz, real& restrict qiyy, real& restrict qiyz,
   real& restrict qizz)
{
   real gl[3][3] = {{glxx, glxy, glxz}, {glxy, glyy, glyz}, {glxz, glyz, glzz}};
   real out[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
   // out[i][j] = sum(k,m) R[i][k] gl[k][m] Rt[m][j]
   //           = sum(k,m) R[i][k] gl[k][m] R[j][m]
   for (int i = 0; i < 2; ++i)
      for (int j = i; j < 3; ++j)
         for (int k = 0; k < 3; ++k)
            for (int m = 0; m < 3; ++m)
               out[i][j] += rot[i][k] * gl[k][m] * rot[j][m];
   qixx = out[0][0];
   qixy = out[0][1];
   qixz = out[0][2];
   qiyy = out[1][1];
   qiyz = out[1][2];
   // qizz = out[2][2];
   qizz = -(out[0][0] + out[1][1]);
}

// R G Rt = Q
__device__
inline void rotG2QIMat_v2(const real (&restrict r)[3][3],                   //
   real glxx, real glxy, real glxz, real glyy, real glyz, real glzz, //
   real& restrict qixx, real& restrict qixy, real& restrict qixz, real& restrict qiyy, real& restrict qiyz,
   real& restrict qizz)
{
   // clang-format off
   qixx=r[0][0]*(r[0][0]*glxx+2*r[0][1]*glxy) + r[0][1]*(r[0][1]*glyy+2*r[0][2]*glyz) + r[0][2]*(r[0][2]*glzz+2*r[0][0]*glxz);
   qiyy=r[1][0]*(r[1][0]*glxx+2*r[1][1]*glxy) + r[1][1]*(r[1][1]*glyy+2*r[1][2]*glyz) + r[1][2]*(r[1][2]*glzz+2*r[1][0]*glxz);
   qixy=r[0][0]*(r[1][0]*glxx+r[1][1]*glxy+r[1][2]*glxz) + r[0][1]*(r[1][0]*glxy+r[1][1]*glyy+r[1][2]*glyz) + r[0][2]*(r[1][0]*glxz+r[1][1]*glyz+r[1][2]*glzz);
   qixz=r[0][0]*(r[2][0]*glxx+r[2][1]*glxy+r[2][2]*glxz) + r[0][1]*(r[2][0]*glxy+r[2][1]*glyy+r[2][2]*glyz) + r[0][2]*(r[2][0]*glxz+r[2][1]*glyz+r[2][2]*glzz);
   qiyz=r[1][0]*(r[2][0]*glxx+r[2][1]*glxy+r[2][2]*glxz) + r[1][1]*(r[2][0]*glxy+r[2][1]*glyy+r[2][2]*glyz) + r[1][2]*(r[2][0]*glxz+r[2][1]*glyz+r[2][2]*glzz);
   // clang-format on
   qizz = -(qixx + qiyy);
}

#define rotG2QIMatrix rotG2QIMat_v2

/// The derivative of a pair energy with the pyramidality of a site, from the
/// potential and its derivatives phi at the site in the QI frame, which the
/// energy contracts with the site multipoles, and the global frame dM/du of
/// the site (pyramid.f): dM/du is rotated into the QI frame and weighted as
/// the energy weights the multipoles. dM/du has no monopole.
__device__
inline real pyrQIDot(const real (&restrict rot)[3][3], const real* restrict phi, const real* restrict dm)
{
   real3 d;
   rotG2QIVector(rot, make_real3(dm[MPL_PME_X], dm[MPL_PME_Y], dm[MPL_PME_Z]), d);
   real qxx, qxy, qxz, qyy, qyz, qzz;
   rotG2QIMatrix(rot, dm[MPL_PME_XX], dm[MPL_PME_XY], dm[MPL_PME_XZ], dm[MPL_PME_YY], dm[MPL_PME_YZ], dm[MPL_PME_ZZ],
      qxx, qxy, qxz, qyy, qyz, qzz);
   return phi[1] * d.x + phi[2] * d.y + phi[3] * d.z + phi[4] * qxx + phi[5] * qyy + phi[6] * qzz + phi[7] * qxy
      + phi[8] * qxz + phi[9] * qyz;
}

// The functions of a pair are declared inline: the ck3 LOCAL_TILES/IMAGE_TEMPLATE
// kernels call them from two tile loops, and without the hint nvcc 13.3 (sm_120)
// keeps them out of line, which costs emplar with lambda 254 registers plus a
// ~400-byte stack frame and made the dual-topology polarization kernels ~3.5x
// slower.

/// The radial functions of a pair, and the rotation into the frame where its
/// separation is along z: R G = Q.
struct MplarFrame
{
   real r, r2, invr1;
   real bn[6];              ///< Of the permanent multipoles, times mscale.
   real sr3, sr5, sr7, sr9; ///< Of the induced dipoles, damped.
   real rot[3][3];
};

/// The multipoles of a site in the frame of a pair.
struct MplarSite
{
   real c;
   real3 d;
   real qxx, qxy, qxz, qyy, qyz, qzz;

   __device__
   void scale(real s)
   {
      c *= s;
      d *= s;
      qxx *= s, qxy *= s, qxz *= s, qyy *= s, qyz *= s, qzz *= s;
   }
};

/// The potential at site i of the pair from site k (phi1) and the other way
/// around (phi2), and the derivative of phi1 with the distance (phi1z):
/// phi,dphi/d(x,y,z),d2phi/dd(xx,yy,zz,xy,xz,yz)
///   0        1 2 3            4  5  6  7  8  9
struct MplarPhi
{
   real phi1[10], phi2[10], phi1z[10];
};

/// The induced dipoles of both sites in the frame of a pair.
struct MplarDipoles
{
   real3 uid, uip, ukd, ukp;
};

template <class Ver, class ETYP>
__device__
inline void mplarFrame(real r2, real3 dR, real mscale, real pdi, real pdk, real pga, real aewald,
   MplarFrame& restrict fr)
{
   constexpr bool do_g = Ver::g;
   constexpr bool LESS_COULOMB = eq<ETYP, EWALD_LESS_COULOMB>();
   auto& rot = fr.rot;
   auto& bn = fr.bn;
   real r = REAL_SQRT(r2);
   // the same root in every kernel version (see REAL_RSQRT_V2)
   real invr1 = REAL_RSQRT_V2(r2);
   real rr2 = invr1 * invr1;
   real rr1 = invr1;
   real rr3 = rr1 * rr2;
   real rr5 = 3 * rr3 * rr2;
   real rr7 = 5 * rr5 * rr2;
   real rr9 = 7 * rr7 * rr2;
   real rr11;
   if CONSTEXPR (do_g) {
      rr11 = 9 * rr9 * rr2;
   }

   if CONSTEXPR (eq<ETYP, EWALD>()) {
      if CONSTEXPR (!do_g) {
         damp_ewald<5>(bn, r, invr1, rr2, aewald);
      } else {
         damp_ewald<6>(bn, r, invr1, rr2, aewald);
      }
   } else if CONSTEXPR (LESS_COULOMB) {
      damp_ewald_less_coulomb<do_g ? 6 : 5>(bn, r, invr1, rr2, aewald);
   } else if CONSTEXPR (eq<ETYP, NON_EWALD>()) {
      bn[0] = rr1;
      bn[1] = rr3;
      bn[2] = rr5;
      bn[3] = rr7;
      bn[4] = rr9;
      if CONSTEXPR (do_g) {
         bn[5] = rr11;
      }
   }

   // if use_thole
   real ex3, ex5, ex7, ex9;
   if CONSTEXPR (LESS_COULOMB)
      ex3 = 0, ex5 = 0, ex7 = 0, ex9 = 0; // the Coulomb part is damped
   else
      dmpthole4_a(r, pga, pdi, pdk, ex3, ex5, ex7, ex9);
   fr.sr3 = bn[1] - ex3 * rr3;
   fr.sr5 = bn[2] - ex5 * rr5;
   fr.sr7 = bn[3] - ex7 * rr7;
   fr.sr9 = bn[4] - ex9 * rr9;
   // end if use_thole

   for (int i = 0; i < 6; ++i) {
      bn[i] *= mscale;
   }
   fr.r = r;
   fr.r2 = r2;
   fr.invr1 = invr1;

   // a rotation matrix that rotates (xr,yr,zr) to (0,0,r); R G = Q
   real3 rotz = invr1 * dR;
   // pick a random vector as rotx; rotx and rotz cannot be parallel
   real3 rotx = rotz;
   if (dR.y != 0 || dR.z != 0)
      rotx.x += 1;
   else
      rotx.y += 1;
   // Gram–Schmidt process for rotx with respect to rotz
   rotx -= dot3(rotx, rotz) * rotz;
   // normalize rotx
   real invxlen = REAL_RSQRT(dot3(rotx, rotx));
   rotx = invxlen * rotx;
   real3 roty = cross(rotz, rotx);
   rot[0][0] = rotx.x;
   rot[0][1] = rotx.y;
   rot[0][2] = rotx.z;
   rot[1][0] = roty.x;
   rot[1][1] = roty.y;
   rot[1][2] = roty.z;
   rot[2][0] = rotz.x;
   rot[2][1] = rotz.y;
   rot[2][2] = rotz.z;
}

__device__
inline MplarSite mplarSite(const MplarFrame& fr, real c, real3 d, real qxx, real qxy, real qxz, real qyy, real qyz,
   real qzz)
{
   MplarSite m;
   m.c = c;
   rotG2QIVector(fr.rot, d, m.d);
   rotG2QIMatrix(fr.rot, qxx, qxy, qxz, qyy, qyz, qzz, m.qxx, m.qxy, m.qxz, m.qyy, m.qyz, m.qzz);
   return m;
}

__device__
inline MplarDipoles mplarDipoles(const MplarFrame& fr, real3 Iud, real3 Iup, real3 Kud, real3 Kup)
{
   MplarDipoles u;
   rotG2QIVector(fr.rot, Iud, u.uid);
   rotG2QIVector(fr.rot, Iup, u.uip);
   rotG2QIVector(fr.rot, Kud, u.ukd);
   rotG2QIVector(fr.rot, Kup, u.ukp);
   return u;
}

/// The potential of the permanent multipoles.
__device__
inline void mplarPermanent(const MplarFrame& fr, const MplarSite& mi, const MplarSite& mk, MplarPhi& restrict phi)
{
   const real r = fr.r, r2 = fr.r2;
   const auto& bn = fr.bn;
   const real ci = mi.c, ck = mk.c;
   const real3 di = mi.d, dk = mk.d;
   const real qixx = mi.qxx, qixy = mi.qxy, qixz = mi.qxz, qiyy = mi.qyy, qiyz = mi.qyz, qizz = mi.qzz;
   const real qkxx = mk.qxx, qkxy = mk.qxy, qkxz = mk.qxz, qkyy = mk.qyy, qkyz = mk.qyz, qkzz = mk.qzz;
   // phi = {} takes the compiler more instructions
   #pragma unroll
   for (int m = 0; m < 10; ++m)
      phi.phi1[m] = 0, phi.phi2[m] = 0, phi.phi1z[m] = 0;
   auto& phi1 = phi.phi1;
   auto& phi2 = phi.phi2;
   auto& phi1z = phi.phi1z;

   // C-C
   {
      real coef1 = bn[0];
      real coef3 = bn[1] * r;
      // phi_c c
      phi1[0] += coef1 * ck;
      phi2[0] += coef1 * ci;
      phi1z[0] += coef3 * ck;
   }

   // D-C and C-D
   {
      real coef3 = bn[1] * r;
      real coef5 = (bn[1] - bn[2] * r2);
      // phi_d c
      phi1[0] += -coef3 * dk.z;
      phi2[0] += coef3 * di.z;
      phi1z[0] += coef5 * dk.z;
      // dphi_c d
      // phi1[1]; phi1[2];
      phi1[3] += coef3 * ck;
      // phi2[1]; phi2[2];
      phi2[3] += -coef3 * ci;
      // phi1z[1]; phi1z[2];
      phi1z[3] += -coef5 * ck;
   }

   // D-D
   {
      real coef3 = bn[1];
      real coef5 = (bn[1] - bn[2] * r2);
      real coez5 = bn[2] * r;
      real coez7 = (3 * bn[2] - bn[3] * r2) * r;
      // dphi_d d
      phi1[1] += coef3 * dk.x;
      phi1[2] += coef3 * dk.y;
      phi1[3] += coef5 * dk.z;
      phi2[1] += coef3 * di.x;
      phi2[2] += coef3 * di.y;
      phi2[3] += coef5 * di.z;
      phi1z[1] += coez5 * dk.x;
      phi1z[2] += coez5 * dk.y;
      phi1z[3] += coez7 * dk.z;
   }

   // Q-C and C-Q
   {
      real coef5 = bn[2] * r2;
      real coez5 = bn[2] * r;
      real coez7 = bn[3] * r2 * r;
      // phi_q c
      phi1[0] += coef5 * qkzz;
      phi2[0] += coef5 * qizz;
      phi1z[0] += -(2 * coez5 - coez7) * qkzz;
      // d2phi_c q
      // phi1[4]; phi1[5];
      phi1[6] += coef5 * ck;
      // phi1[7]; phi1[8]; phi1[9];
      // phi2[4]; phi2[5];
      phi2[6] += coef5 * ci;
      // phi2[7]; phi2[8]; phi2[9];
      // phi1z[4]; phi1z[5];
      phi1z[6] += -(2 * coez5 - coez7) * ck;
      // phi1z[7]; phi1z[8]; phi1z[9];
   }

   // Q-D and D-Q
   {
      real coef5 = bn[2] * r;
      real coef7 = bn[3] * r2 * r;
      real coez7 = (bn[2] - bn[3] * r2);
      real coez9 = (3 * bn[3] - bn[4] * r2) * r2;
      // dphi_q d
      phi1[1] += -2 * coef5 * qkxz;
      phi1[2] += -2 * coef5 * qkyz;
      phi1[3] += -(2 * coef5 - coef7) * qkzz;
      phi2[1] += 2 * coef5 * qixz;
      phi2[2] += 2 * coef5 * qiyz;
      phi2[3] += (2 * coef5 - coef7) * qizz;
      phi1z[1] += 2 * coez7 * qkxz;
      phi1z[2] += 2 * coez7 * qkyz;
      phi1z[3] += (2 * coez7 - coez9) * qkzz;
      // d2phi_d q
      // phi1[4]; phi1[5];
      phi1[6] += (2 * coef5 - coef7) * dk.z;
      // phi1[7];
      phi1[8] += 2 * coef5 * dk.x;
      phi1[9] += 2 * coef5 * dk.y;
      //
      // phi2[4]; phi2[5];
      phi2[6] += -(2 * coef5 - coef7) * di.z;
      // phi2[7];
      phi2[8] += -2 * coef5 * di.x;
      phi2[9] += -2 * coef5 * di.y;
      //
      // phi1z[4]; phi1z[5];
      phi1z[6] += -(2 * coez7 - coez9) * dk.z;
      // phi1z[7];
      phi1z[8] += -2 * coez7 * dk.x;
      phi1z[9] += -2 * coez7 * dk.y;
   }

   // Q-Q
   {
      // d2phi_q q
      real coef5 = bn[2];
      real coef7 = bn[3] * r2;
      real coef9 = bn[4] * r2 * r2;
      real coez7 = bn[3] * r;
      real coez9 = bn[4] * r2 * r;
      real coez11 = bn[5] * r2 * r2 * r;
      //
      phi1[4] += 2 * coef5 * qkxx;
      phi1[5] += 2 * coef5 * qkyy;
      phi1[6] += (2 * coef5 - 4 * coef7 + coef9) * qkzz;
      phi1[7] += 4 * coef5 * qkxy;
      phi1[8] += 4 * (coef5 - coef7) * qkxz;
      phi1[9] += 4 * (coef5 - coef7) * qkyz;
      //
      phi2[4] += 2 * coef5 * qixx;
      phi2[5] += 2 * coef5 * qiyy;
      phi2[6] += (2 * coef5 - 4 * coef7 + coef9) * qizz;
      phi2[7] += 4 * coef5 * qixy;
      phi2[8] += 4 * (coef5 - coef7) * qixz;
      phi2[9] += 4 * (coef5 - coef7) * qiyz;
      //
      phi1z[4] += 2 * coez7 * qkxx;
      phi1z[5] += 2 * coez7 * qkyy;
      phi1z[6] += (10 * coez7 - 8 * coez9 + coez11) * qkzz;
      phi1z[7] += 4 * coez7 * qkxy;
      phi1z[8] += 4 * (3 * coez7 - coez9) * qkxz;
      phi1z[9] += 4 * (3 * coez7 - coez9) * qkyz;
   }
}

/// Adds the potential of the induced dipoles to \c phi, which has that of the
/// permanent multipoles. Returns the force of both on the multipoles and of the
/// multipoles on the dipoles, and the torques on the multipoles.
template <class Ver>
__device__
inline void mplarInduced(const MplarFrame& fr, real dscale, real pscale, const MplarSite& mi, const MplarSite& mk,
   const MplarDipoles& u, MplarPhi& restrict phi, real3& restrict frc, real3& restrict trq1, real3& restrict trq2)
{
   const real r = fr.r, r2 = fr.r2, invr1 = fr.invr1;
   const real sr3 = fr.sr3, sr5 = fr.sr5, sr7 = fr.sr7, sr9 = fr.sr9;
   const real ci = mi.c, ck = mk.c;
   const real3 di = mi.d, dk = mk.d;
   const real qixx = mi.qxx, qixy = mi.qxy, qixz = mi.qxz, qiyy = mi.qyy, qiyz = mi.qyz, qizz = mi.qzz;
   const real qkxx = mk.qxx, qkxy = mk.qxy, qkxz = mk.qxz, qkyy = mk.qyy, qkyz = mk.qyz, qkzz = mk.qzz;
   const real3 uid = u.uid, uip = u.uip, ukd = u.ukd, ukp = u.ukp;
   auto& phi1 = phi.phi1;
   auto& phi2 = phi.phi2;
   auto& phi1z = phi.phi1z;
   real phi1d[3] = {0};
   real phi2d[3] = {0};
   real phi1dz[3] = {0};

   // U-C and C-U
   {
      real coe3 = sr3 * r;
      real coe5 = sr3 - sr5 * r2;
      real coed3 = dscale * coe3;
      real coed5 = dscale * coe5;
      real coep3 = pscale * coe3;
      real coep5 = pscale * coe5;
      // phi_u c
      phi1[0] += -(coed3 * ukp.z + coep3 * ukd.z);
      phi2[0] += coed3 * uip.z + coep3 * uid.z;
      phi1z[0] += coed5 * ukp.z + coep5 * ukd.z;
      // dphi_c u
      phi1d[2] += coe3 * ck;
      phi2d[2] += -coe3 * ci;
      phi1dz[2] += -coe5 * ck;
   }

   // U-D and D-U
   {
      real coe3 = sr3;
      real coe5 = sr5 * r2;
      real coez5 = sr5 * r;
      real coez7 = sr7 * r2 * r;
      real coed3 = dscale * coe3;
      real coed5 = dscale * coe5;
      real coedz5 = dscale * coez5;
      real coedz7 = dscale * coez7;
      real coep3 = pscale * coe3;
      real coep5 = pscale * coe5;
      real coepz5 = pscale * coez5;
      real coepz7 = pscale * coez7;
      // dphi_u d
      phi1[1] += coed3 * ukp.x + coep3 * ukd.x;
      phi1[2] += coed3 * ukp.y + coep3 * ukd.y;
      phi1[3] += (coed3 - coed5) * ukp.z + (coep3 - coep5) * ukd.z;
      phi2[1] += coed3 * uip.x + coep3 * uid.x;
      phi2[2] += coed3 * uip.y + coep3 * uid.y;
      phi2[3] += (coed3 - coed5) * uip.z + (coep3 - coep5) * uid.z;
      phi1z[1] += coedz5 * ukp.x + coepz5 * ukd.x;
      phi1z[2] += coedz5 * ukp.y + coepz5 * ukd.y;
      phi1z[3] += (3 * coedz5 - coedz7) * ukp.z + (3 * coepz5 - coepz7) * ukd.z;
      // dphi_d u
      phi1d[0] += coe3 * dk.x;
      phi1d[1] += coe3 * dk.y;
      phi1d[2] += (coe3 - coe5) * dk.z;
      phi2d[0] += coe3 * di.x;
      phi2d[1] += coe3 * di.y;
      phi2d[2] += (coe3 - coe5) * di.z;
      phi1dz[0] += coez5 * dk.x;
      phi1dz[1] += coez5 * dk.y;
      phi1dz[2] += (3 * coez5 - coez7) * dk.z;
   }

   // U-Q and Q-U
   {
      real coe5 = sr5 * r;
      real coe7 = sr7 * r2 * r;
      real coez7 = sr5 - sr7 * r2;
      real coez9 = (3 * sr7 - sr9 * r2) * r2;
      real coed5 = dscale * coe5;
      real coed7 = dscale * coe7;
      real coedz7 = dscale * coez7;
      real coedz9 = dscale * coez9;
      real coep5 = pscale * coe5;
      real coep7 = pscale * coe7;
      real coepz7 = pscale * coez7;
      real coepz9 = pscale * coez9;
      // d2phi_u q
      // phi1[4]; phi1[5];
      phi1[6] += (2 * coed5 - coed7) * ukp.z + (2 * coep5 - coep7) * ukd.z;
      // phi1[7];
      phi1[8] += 2 * (coed5 * ukp.x + coep5 * ukd.x);
      phi1[9] += 2 * (coed5 * ukp.y + coep5 * ukd.y);
      //
      // phi2[4]; phi2[5];
      phi2[6] += -(2 * coed5 - coed7) * uip.z - (2 * coep5 - coep7) * uid.z;
      // phi2[7];
      phi2[8] += -2 * (coed5 * uip.x + coep5 * uid.x);
      phi2[9] += -2 * (coed5 * uip.y + coep5 * uid.y);
      //
      // phi1z[4]; phi1z[5];
      phi1z[6] += -(2 * coedz7 - coedz9) * ukp.z - (2 * coepz7 - coepz9) * ukd.z;
      // phi1z[7];
      phi1z[8] += -2 * (coedz7 * ukp.x + coepz7 * ukd.x);
      phi1z[9] += -2 * (coedz7 * ukp.y + coepz7 * ukd.y);
      // dphi_q u
      phi1d[0] += -2 * coe5 * qkxz;
      phi1d[1] += -2 * coe5 * qkyz;
      phi1d[2] += -(2 * coe5 - coe7) * qkzz;
      phi2d[0] += 2 * coe5 * qixz;
      phi2d[1] += 2 * coe5 * qiyz;
      phi2d[2] += (2 * coe5 - coe7) * qizz;
      phi1dz[0] += 2 * coez7 * qkxz;
      phi1dz[1] += 2 * coez7 * qkyz;
      phi1dz[2] += (2 * coez7 - coez9) * qkzz;
   }
   if CONSTEXPR (not Ver::g)
      return;

   // torque
   real3 trqa = cross(phi1[1], phi1[2], phi1[3], di);
   trqa.x += phi1[9] * (qizz - qiyy) + 2 * (phi1[5] - phi1[6]) * qiyz + phi1[7] * qixz - phi1[8] * qixy;
   trqa.y += phi1[8] * (qixx - qizz) + 2 * (phi1[6] - phi1[4]) * qixz + phi1[9] * qixy - phi1[7] * qiyz;
   trqa.z += phi1[7] * (qiyy - qixx) + 2 * (phi1[4] - phi1[5]) * qixy + phi1[8] * qiyz - phi1[9] * qixz;
   real3 trqb = cross(phi2[1], phi2[2], phi2[3], dk);
   trqb.x += phi2[9] * (qkzz - qkyy) + 2 * (phi2[5] - phi2[6]) * qkyz + phi2[7] * qkxz - phi2[8] * qkxy;
   trqb.y += phi2[8] * (qkxx - qkzz) + 2 * (phi2[6] - phi2[4]) * qkxz + phi2[9] * qkxy - phi2[7] * qkyz;
   trqb.z += phi2[7] * (qkyy - qkxx) + 2 * (phi2[4] - phi2[5]) * qkxy + phi2[8] * qkyz - phi2[9] * qkxz;
   trq1 = trqa;
   trq2 = trqb;

   real3 trqau = cross(phi1d[0], phi1d[1], phi1d[2], (dscale * uip + pscale * uid));
   real3 trqbu = cross(phi2d[0], phi2d[1], phi2d[2], (dscale * ukp + pscale * ukd));

   // gradient
   real frc1z = phi1z[0] * ci + phi1z[1] * di.x + phi1z[2] * di.y + phi1z[3] * di.z + phi1z[4] * qixx + phi1z[5] * qiyy
      + phi1z[6] * qizz + phi1z[7] * qixy + phi1z[8] * qixz + phi1z[9] * qiyz;
   frc1z += dot3(phi1dz[0], phi1dz[1], phi1dz[2], (dscale * uip + pscale * uid));
   frc.x = -invr1 * (trqa.y + trqb.y + trqau.y + trqbu.y);
   frc.y = invr1 * (trqa.x + trqb.x + trqau.x + trqbu.x);
   frc.z = frc1z;
}

/// Of the force between the induced dipoles of a pair, the products of their
/// components that come with each radial function.
struct MplarMutual
{
   real x, y, z, zz;
};

__device__
inline MplarMutual mplarMutual(const MplarDipoles& u)
{
   const real3 uid = u.uid, uip = u.uip, ukd = u.ukd, ukp = u.ukp;
   MplarMutual m;
   m.x = uid.x * ukp.z + uid.z * ukp.x + uip.x * ukd.z + uip.z * ukd.x;
   m.y = uid.y * ukp.z + uid.z * ukp.y + uip.y * ukd.z + uip.z * ukd.y;
   m.z = uid.x * ukp.x + uid.y * ukp.y + uip.x * ukd.x + uip.y * ukd.y;
   m.zz = uid.z * ukp.z + uip.z * ukd.z;
   return m;
}

__device__
inline void mplarMutualForce(const MplarFrame& fr, real uscale, const MplarMutual& m, real3& restrict frc)
{
   const real coeu5 = uscale * fr.sr5 * fr.r;
   const real coeu7 = uscale * fr.sr7 * fr.r2 * fr.r;
   frc.x += coeu5 * m.x;
   frc.y += coeu5 * m.y;
   frc.z += coeu5 * m.z + (3 * coeu5 - coeu7) * m.zz;
}

/// The scale factors as the functions above take them, half of each for d and p.
template <class ETYP>
__device__
inline void mplarScales(real& restrict mscale, real& restrict dscale, real& restrict pscale, real& restrict uscale)
{
   if CONSTEXPR (eq<ETYP, EWALD>() or eq<ETYP, EWALD_LESS_COULOMB>())
      mscale = 1, dscale = 1, pscale = 1, uscale = 1;
   dscale *= 0.5f;
   pscale *= 0.5f;
   uscale *= 0.5f;
}

/// The energy of the multipoles of site i in the potential phi1.
__device__
inline real mplarEnergy(const MplarSite& mi, const MplarPhi& phi)
{
   const auto& phi1 = phi.phi1;
   return phi1[0] * mi.c + phi1[1] * mi.d.x + phi1[2] * mi.d.y + phi1[3] * mi.d.z + phi1[4] * mi.qxx + phi1[5] * mi.qyy
      + phi1[6] * mi.qzz + phi1[7] * mi.qxy + phi1[8] * mi.qxz + phi1[9] * mi.qyz;
}

/// The energy of the multipoles of either site, times its slope dsi or dsk, in
/// the field of the induced dipoles of the other site.
__device__
inline real mplarPolarAst(const MplarFrame& fr, real dscale, real pscale, const MplarSite& mi, const MplarSite& mk,
   const MplarDipoles& u, real dsi, real dsk)
{
   const real3 vi = dscale * u.uip + pscale * u.uid;
   const real3 vk = dscale * u.ukp + pscale * u.ukd;
   const real c3 = fr.sr3 * fr.r;
   const real c35 = fr.sr3 - fr.sr5 * fr.r2;
   const real c5 = 2 * fr.sr5 * fr.r;
   const real c57 = c5 - fr.sr7 * fr.r2 * fr.r;
   const real epi = fr.sr3 * (vk.x * mi.d.x + vk.y * mi.d.y) + c5 * (vk.x * mi.qxz + vk.y * mi.qyz)
      + vk.z * (c35 * mi.d.z + c57 * mi.qzz - c3 * mi.c);
   const real epk = fr.sr3 * (vi.x * mk.d.x + vi.y * mk.d.y) - c5 * (vi.x * mk.qxz + vi.y * mk.qyz)
      + vi.z * (c35 * mk.d.z - c57 * mk.qzz + c3 * mk.c);
   return dsi * epi + dsk * epk;
}

template <class Ver, class ETYP, bool DO_AST = false, bool PYR = false>
__device__
inline void pairMplar(real r2, real3 dR, real mscale, real dscale, real pscale, real uscale,   //
   real ci, real3 Id, real Iqxx, real Iqxy, real Iqxz, real Iqyy, real Iqyz, real Iqzz, //
   real3 Iud, real3 Iup, real pdi, real pga,                                            //
   real ck, real3 Kd, real Kqxx, real Kqxy, real Kqxz, real Kqyy, real Kqyz, real Kqzz, //
   real3 Kud, real3 Kup, real pdk, real f, real aewald,                                 //
   real& restrict frcxi, real& restrict frcyi, real& restrict frczi, real& restrict frcxk, real& restrict frcyk,
   real& restrict frczk, real& restrict trqxi, real& restrict trqyi, real& restrict trqzi, real& restrict trqxk,
   real& restrict trqyk, real& restrict trqzk, real& restrict eo, real& restrict voxx, real& restrict voxy,
   real& restrict voxz, real& restrict voyy, real& restrict voyz, real& restrict vozz,      //
   real si = 1, real sk = 1, real dsi = 0, real dsk = 0, real deldl = 0,
   real* restrict eo_dl = nullptr,
   // with PYR, dM/du of either site that is a pyramid site, or null, and the
   // derivatives of the pair energy with u at the two sites
   const real* restrict dmi = nullptr, const real* restrict dmk = nullptr, real* restrict dui = nullptr,
   real* restrict duk = nullptr,
   // with DO_AST, the explicit lambda derivative of the polarization energy at
   // fixed induced dipoles: the multipoles times their slopes dsi and dsk in the
   // field of the dipoles of the other site, times dpdl
   real dpdl = 0, real* restrict eo_pdl = nullptr)
{
   constexpr bool do_e = Ver::e;
   constexpr bool do_g = Ver::g;
   constexpr bool do_v = Ver::v;
   static_assert(do_g or not PYR, "the derivatives with u follow the torques of a gradient");

   mplarScales<ETYP>(mscale, dscale, pscale, uscale);
   MplarFrame fr;
   mplarFrame<Ver, ETYP>(r2, dR, mscale, pdi, pdk, pga, aewald, fr);
   MplarSite mi = mplarSite(fr, ci, Id, Iqxx, Iqxy, Iqxz, Iqyy, Iqyz, Iqzz);
   MplarSite mk = mplarSite(fr, ck, Kd, Kqxx, Kqxy, Kqxz, Kqyy, Kqyz, Kqzz);
   const MplarDipoles u = mplarDipoles(fr, Iud, Iup, Kud, Kup);

   MplarPhi phi;
   mplarPermanent(fr, mi, mk, phi);

   if CONSTEXPR (do_e) {
      const real e = mplarEnergy(mi, phi);
      if CONSTEXPR (DO_AST) {
         eo = f * si * sk * e;
         *eo_dl = f * (dsi * sk + si * dsk) * e * deldl;
      } else {
         eo = f * e;
      }
   }

   if CONSTEXPR (DO_AST) {
      // before the multipoles are scaled, so it needs no division by a scale
      if (eo_pdl)
         *eo_pdl = f * dpdl * mplarPolarAst(fr, dscale, pscale, mi, mk, u, dsi, dsk);

      #pragma unroll
      for (int i = 0; i < 10; ++i) {
         phi.phi1[i] *= sk;
         phi.phi1z[i] *= sk;
         phi.phi2[i] *= si;
      }
      mi.scale(si);
      mk.scale(sk);
   }

   real3 frc, trq1, trq2;
   mplarInduced<Ver>(fr, dscale, pscale, mi, mk, u, phi, frc, trq1, trq2);
   if CONSTEXPR (do_g) {
      // phi1 and phi2 now hold the potential of the permanent multipoles and
      // the induced dipoles of the other site, which the torques contract with
      // the site multipoles, scaled by si and sk for single topology
      if CONSTEXPR (PYR) {
         if (dmi)
            *dui += f * si * pyrQIDot(fr.rot, phi.phi1, dmi);
         if (dmk)
            *duk += f * sk * pyrQIDot(fr.rot, phi.phi2, dmk);
      }

      mplarMutualForce(fr, uscale, mplarMutual(u), frc);
   }

   if CONSTEXPR (do_g) {
      real3 glfrc;
      rotQI2GVector(fr.rot, frc, glfrc);
      frc = f * glfrc;
      frcxi += frc.x;
      frcyi += frc.y;
      frczi += frc.z;
      frcxk -= frc.x;
      frcyk -= frc.y;
      frczk -= frc.z;
      real3 gltrq1;
      rotQI2GVector(fr.rot, trq1, gltrq1);
      trqxi += f * gltrq1.x;
      trqyi += f * gltrq1.y;
      trqzi += f * gltrq1.z;
      real3 gltrq2;
      rotQI2GVector(fr.rot, trq2, gltrq2);
      trqxk += f * gltrq2.x;
      trqyk += f * gltrq2.y;
      trqzk += f * gltrq2.z;
   }
   if CONSTEXPR (do_v) {
      voxx = -dR.x * frc.x;
      voxy = -0.5f * (dR.y * frc.x + dR.x * frc.y);
      voxz = -0.5f * (dR.z * frc.x + dR.x * frc.z);
      voyy = -dR.y * frc.y;
      voyz = -0.5f * (dR.z * frc.y + dR.y * frc.z);
      vozz = -dR.z * frc.z;
   }
}

/// \brief Permanent multipole energy of one scaled pair from #pairMplar.
///
/// Kept out of line so that every kernel version gets its pair energy from
/// the same instructions; under fast math, copies inlined into the energy-only
/// and the gradient versions round differently. For the same reason r2 is
/// found here from dR rather than taken from the caller. The energy uses
/// neither the induced dipoles nor the Thole damping, so they are not passed.
template <class ETYP>
__device__ __noinline__
real pairMplarEnergy(real3 dR, real mscale,                                              //
   real ci, real3 Id, real Iqxx, real Iqxy, real Iqxz, real Iqyy, real Iqyz, real Iqzz, //
   real ck, real3 Kd, real Kqxx, real Kqxy, real Kqxz, real Kqyy, real Kqyz, real Kqzz, //
   real f, real aewald)
{
   const real r2 = dR.x * dR.x + dR.y * dR.y + dR.z * dR.z;
   const real3 u0 = make_real3(0, 0, 0);
   auto part = [&](auto etyp) {
      real unused[18];
      real e;
      pairMplar<calc::V0, decltype(etyp)>(r2, dR, mscale, 0, 0, 0, //
         ci, Id, Iqxx, Iqxy, Iqxz, Iqyy, Iqyz, Iqzz, u0, u0, 0, 0,  //
         ck, Kd, Kqxx, Kqxy, Kqxz, Kqyy, Kqyz, Kqzz, u0, u0, 0,     //
         f, aewald,                                                 //
         unused[0], unused[1], unused[2], unused[3], unused[4], unused[5], unused[6], unused[7], unused[8], unused[9],
         unused[10], unused[11], e, unused[12], unused[13], unused[14], unused[15], unused[16], unused[17]);
      return e;
   };
   real e = part(NON_EWALD());
   if CONSTEXPR (eq<ETYP, EWALD>())
      e += part(EWALD_LESS_COULOMB());
   return e;
}

/// \brief Single topology #pairMplarEnergy: the pair energy weighted by the site
/// scales, and its lambda derivative, as #pairMplar with DO_AST gives them.
/// \return The energy in x and its lambda derivative in y.
template <class ETYP>
__device__ __noinline__
real2 pairMplarEnergyAst(real3 dR, real mscale,                                          //
   real ci, real3 Id, real Iqxx, real Iqxy, real Iqxz, real Iqyy, real Iqyz, real Iqzz, //
   real ck, real3 Kd, real Kqxx, real Kqxy, real Kqxz, real Kqyy, real Kqyz, real Kqzz, //
   real f, real aewald, real si, real sk, real dsi, real dsk, real deldl)
{
   const real r2 = dR.x * dR.x + dR.y * dR.y + dR.z * dR.z;
   const real3 u0 = make_real3(0, 0, 0);
   auto part = [&](auto etyp) {
      real unused[18];
      real e, edl;
      pairMplar<calc::V0, decltype(etyp), true>(r2, dR, mscale, 0, 0, 0, //
         ci, Id, Iqxx, Iqxy, Iqxz, Iqyy, Iqyz, Iqzz, u0, u0, 0, 0,        //
         ck, Kd, Kqxx, Kqxy, Kqxz, Kqyy, Kqyz, Kqzz, u0, u0, 0,           //
         f, aewald,                                                       //
         unused[0], unused[1], unused[2], unused[3], unused[4], unused[5], unused[6], unused[7], unused[8], unused[9],
         unused[10], unused[11], e, unused[12], unused[13], unused[14], unused[15], unused[16], unused[17], //
         si, sk, dsi, dsk, deldl, &edl);
      return make_real2(e, edl);
   };
   real2 e = part(NON_EWALD());
   if CONSTEXPR (eq<ETYP, EWALD>()) {
      const real2 e1 = part(EWALD_LESS_COULOMB());
      e.x += e1.x;
      e.y += e1.y;
   }
   return e;
}

/// \brief The explicit polarization lambda derivative of one scaled pair, as
/// #pairMplar with DO_AST gives it in eo_pdl.
template <class ETYP>
__device__ __noinline__
real pairMplarPolarAst(real3 dR, real dscale, real pscale,                               //
   real ci, real3 Id, real Iqxx, real Iqxy, real Iqxz, real Iqyy, real Iqyz, real Iqzz, //
   real3 Iud, real3 Iup, real pdi, real pga,                                            //
   real ck, real3 Kd, real Kqxx, real Kqxy, real Kqxz, real Kqyy, real Kqyz, real Kqzz, //
   real3 Kud, real3 Kup, real pdk, real f, real aewald, real dsi, real dsk, real dpdl)
{
   const real r2 = dR.x * dR.x + dR.y * dR.y + dR.z * dR.z;
   auto part = [&](auto etyp) {
      using TYP = decltype(etyp);
      real mscale = 0, d = dscale, p = pscale, uscale = 0;
      mplarScales<TYP>(mscale, d, p, uscale);
      MplarFrame fr;
      mplarFrame<calc::V0, TYP>(r2, dR, mscale, pdi, pdk, pga, aewald, fr);
      const MplarSite mi = mplarSite(fr, ci, Id, Iqxx, Iqxy, Iqxz, Iqyy, Iqyz, Iqzz);
      const MplarSite mk = mplarSite(fr, ck, Kd, Kqxx, Kqxy, Kqxz, Kqyy, Kqyz, Kqzz);
      return f * dpdl * mplarPolarAst(fr, d, p, mi, mk, mplarDipoles(fr, Iud, Iup, Kud, Kup), dsi, dsk);
   };
   real e = part(NON_EWALD());
   if CONSTEXPR (eq<ETYP, EWALD>())
      e += part(EWALD_LESS_COULOMB());
   return e;
}
}
