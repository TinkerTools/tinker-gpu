#pragma once
#include "ff/pyramid.h"
#include "math/libfunc.h"
#include "seq/rotpole.h"
#include "seq/seq.h"

// Ports of the pyramid site routines in dpyramid.f. The frame axes are rows
// of a[3][3] (x, y, z), as rotpoleAtomI builds them; dpyramid.f keeps them in
// columns. Multipoles are in the MPL_PME order. The per-site routines at the
// end are the bodies of the CUDA and OpenACC kernels alike.

namespace tinker {
// No restrict on these two: they take two rows of one array, and nvc++
// vectorizes the host code of their callers wrongly with it (24.5, -O2).
SEQ_ROUTINE
inline real pyrDot3(const real* a, const real* b)
{
   return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

SEQ_ROUTINE
inline void pyrCross3(real* c, const real* a, const real* b)
{
   c[0] = a[1] * b[2] - a[2] * b[1];
   c[1] = a[2] * b[0] - a[0] * b[2];
   c[2] = a[0] * b[1] - a[1] * b[0];
}

/// Unit vectors e[k] from the center of a site to its triple atoms, and
/// their lengths dl[k] (pyrunit).
SEQ_ROUTINE
inline void pyrUnit(const PyrSite& restrict s, const real* restrict x, const real* restrict y, const real* restrict z, real (*restrict e)[3], real* restrict dl)
{
   int ic = s.cen;
   for (int k = 0; k < 3; ++k) {
      int ia = s.tri[k];
      e[k][0] = x[ia] - x[ic];
      e[k][1] = y[ia] - y[ic];
      e[k][2] = z[ia] - z[ic];
      dl[k] = REAL_SQRT(pyrDot3(e[k], e[k]));
      real r = 1 / dl[k];
      e[k][0] *= r;
      e[k][1] *= r;
      e[k][2] *= r;
   }
}

/// The pyramidality measure q of the unit vectors e[k], and its derivatives
/// g[k] with respect to each unit vector taken as free; dst reaches zero at
/// the triples where q is undefined or jumps (pyrqval).
/// Not a template: nvc++ leaves no usable host copy of a templated OpenACC
/// routine, and the tests call these on the host.
SEQ_ROUTINE
inline void pyrQval(int meas, const real (*restrict e)[3], real& restrict q, real& restrict dst, real (*restrict g)[3])
{
   real cr[3][3];
   for (int k = 0; k < 3; ++k)
      pyrCross3(cr[k], e[(k + 1) % 3], e[(k + 2) % 3]);
   real v = pyrDot3(e[0], cr[0]);

   if (meas == PYR_V) {
      q = v;
      dst = 1;
      for (int k = 0; k < 3; ++k)
         for (int p = 0; p < 3; ++p)
            g[k][p] = cr[k][p];
   } else if (meas == PYR_H) {
      real nv[3];
      for (int p = 0; p < 3; ++p)
         nv[p] = cr[0][p] + cr[1][p] + cr[2][p];
      dst = REAL_SQRT(pyrDot3(nv, nv));
      q = v / dst;
      real f = v / (dst * dst * dst);
      for (int k = 0; k < 3; ++k) {
         int j = (k + 1) % 3, l = (k + 2) % 3;
         real t[3], tn[3];
         for (int p = 0; p < 3; ++p)
            t[p] = e[j][p] - e[l][p];
         pyrCross3(tn, t, nv);
         for (int p = 0; p < 3; ++p)
            g[k][p] = cr[k][p] / dst - f * tn[p];
      }
   } else {
      real d = 1 + pyrDot3(e[0], e[1]) + pyrDot3(e[1], e[2]) + pyrDot3(e[2], e[0]);
      if (d >= 0)
         dst = REAL_ABS(v);
      else
         dst = REAL_SQRT(v * v + d * d);
      q = ((real)2 / 3) * REAL_ATAN2(v, -d);
      real f = ((real)2 / 3) / (v * v + d * d);
      for (int k = 0; k < 3; ++k) {
         int j = (k + 1) % 3, l = (k + 2) % 3;
         for (int p = 0; p < 3; ++p)
            g[k][p] = f * (v * (e[j][p] + e[l][p]) - d * cr[k][p]);
      }
   }
}

/// The pyramidality u of a site, its derivative dudr for the triple atoms
/// and the center, and the degeneracy distance dst (pyrgeom).
SEQ_ROUTINE
inline void pyrMeasure(const PyrSite& restrict s,
                       const real* restrict x,
                       const real* restrict y,
                       const real* restrict z,
                       real& restrict u,
                       real (*restrict dudr)[3],
                       real& restrict dst)
{
   real e[3][3], dl[3], g[3][3], qv;
   pyrUnit(s, x, y, z, e, dl);
   pyrQval(s.meas, e, qv, dst, g);
   u = qv / s.qref + s.udel;
   dudr[3][0] = 0;
   dudr[3][1] = 0;
   dudr[3][2] = 0;
   for (int k = 0; k < 3; ++k) {
      real dotx = pyrDot3(e[k], g[k]);
      for (int q = 0; q < 3; ++q) {
         dudr[k][q] = (g[k][q] - dotx * e[k][q]) / (dl[k] * s.qref);
         dudr[3][q] -= dudr[k][q];
      }
   }
}

/// Intermediates of the frame of a site that its derivatives reuse.
struct PyrFrameWork
{
   real b[3], c[3], w[3];
   real xa[3], ya[3], za[3];
   real nn, xn, dotzw;
   real wh[3], zb[3], wn;
};

/// The frame axes of a site as rows of a (pyrgeom): the plane frame has z
/// normal to the triple plane and x from the center to the first triple atom
/// in that plane; the bond frame keeps y and turns z onto the bond from the
/// first triple atom to the center.
SEQ_ROUTINE
inline void
pyrFrame(const PyrSite& restrict s, const real* restrict x, const real* restrict y, const real* restrict z, real (*restrict a)[3], PyrFrameWork& restrict wk)
{
   int i1 = s.tri[0], i2 = s.tri[1], i3 = s.tri[2], i4 = s.cen;
   wk.b[0] = x[i2] - x[i1];
   wk.b[1] = y[i2] - y[i1];
   wk.b[2] = z[i2] - z[i1];
   wk.c[0] = x[i3] - x[i1];
   wk.c[1] = y[i3] - y[i1];
   wk.c[2] = z[i3] - z[i1];
   wk.w[0] = x[i1] - x[i4];
   wk.w[1] = y[i1] - y[i4];
   wk.w[2] = z[i1] - z[i4];
   real nv[3];
   pyrCross3(nv, wk.b, wk.c);
   wk.nn = REAL_SQRT(pyrDot3(nv, nv));
   for (int q = 0; q < 3; ++q)
      wk.za[q] = nv[q] / wk.nn;
   wk.dotzw = pyrDot3(wk.za, wk.w);
   real xt[3];
   for (int q = 0; q < 3; ++q)
      xt[q] = wk.w[q] - wk.dotzw * wk.za[q];
   wk.xn = REAL_SQRT(pyrDot3(xt, xt));
   for (int q = 0; q < 3; ++q)
      wk.xa[q] = xt[q] / wk.xn;
   pyrCross3(wk.ya, wk.za, wk.xa);
   for (int q = 0; q < 3; ++q) {
      a[0][q] = wk.xa[q];
      a[1][q] = wk.ya[q];
      a[2][q] = wk.za[q];
   }
   if (s.bnd) {
      wk.wn = REAL_SQRT(pyrDot3(wk.w, wk.w));
      for (int q = 0; q < 3; ++q) {
         wk.wh[q] = wk.w[q] / wk.wn;
         wk.zb[q] = -wk.wh[q];
      }
      pyrCross3(a[0], wk.ya, wk.zb);
      for (int q = 0; q < 3; ++q)
         a[2][q] = wk.zb[q];
   }
}

/// Derivatives da of the frame axes for a unit displacement of coordinate q
/// of the atom in slot sl, 0 to 2 for the triple and 3 for the center.
SEQ_ROUTINE
inline void pyrFrameDeriv(const PyrSite& restrict s, const PyrFrameWork& restrict wk, int sl, int q, real (*restrict da)[3])
{
   real db[3] = {0, 0, 0}, dc[3] = {0, 0, 0}, dw[3] = {0, 0, 0};
   if (sl == 0) {
      db[q] = -1;
      dc[q] = -1;
      dw[q] = 1;
   } else if (sl == 1) {
      db[q] = 1;
   } else if (sl == 2) {
      dc[q] = 1;
   } else {
      dw[q] = -1;
   }
   real dn[3], t1[3], t2[3];
   pyrCross3(t1, db, wk.c);
   pyrCross3(t2, wk.b, dc);
   for (int l = 0; l < 3; ++l)
      dn[l] = t1[l] + t2[l];
   real dotz = pyrDot3(wk.za, dn);
   real dz[3];
   for (int l = 0; l < 3; ++l)
      dz[l] = (dn[l] - dotz * wk.za[l]) / wk.nn;
   dotz = pyrDot3(wk.za, dw);
   real dotx = pyrDot3(dz, wk.w);
   real dxt[3];
   for (int l = 0; l < 3; ++l)
      dxt[l] = dw[l] - dotz * wk.za[l] - wk.dotzw * dz[l] - dotx * wk.za[l];
   dotx = pyrDot3(wk.xa, dxt);
   real dx[3];
   for (int l = 0; l < 3; ++l)
      dx[l] = (dxt[l] - dotx * wk.xa[l]) / wk.xn;
   real dy[3];
   pyrCross3(t1, dz, wk.xa);
   pyrCross3(t2, wk.za, dx);
   for (int l = 0; l < 3; ++l)
      dy[l] = t1[l] + t2[l];
   for (int l = 0; l < 3; ++l) {
      da[0][l] = dx[l];
      da[1][l] = dy[l];
      da[2][l] = dz[l];
   }
   if (s.bnd) {
      real dotw = pyrDot3(wk.wh, dw);
      real dzb[3];
      for (int l = 0; l < 3; ++l)
         dzb[l] = -(dw[l] - dotw * wk.wh[l]) / wk.wn;
      pyrCross3(t1, dy, wk.zb);
      pyrCross3(t2, wk.ya, dzb);
      for (int l = 0; l < 3; ++l) {
         da[0][l] = t1[l] + t2[l];
         da[2][l] = dzb[l];
      }
   }
}

/// Whether a site has a degenerate triple at degeneracy distance dst: the
/// volume is defined for every triple, and a neighbor site shares the
/// triple of its center (pyrchk).
SEQ_ROUTINE
inline bool pyrDegenerate(const PyrSite& restrict s, real dst)
{
   return s.meas != PYR_V and s.cen == s.atom and dst < (real)1.0e-3;
}

/// Fills the frame and pyramidality of site k, and returns the degeneracy
/// distance of its measure.
SEQ_ROUTINE
inline real pyrGeomSite(int k, const PyrSite* restrict site, PyrGeo* restrict geo, const real* restrict x, const real* restrict y, const real* restrict z)
{
   const PyrSite& s = site[k];
   PyrGeo& gk = geo[k];
   PyrFrameWork wk;
   pyrFrame(s, x, y, z, gk.a, wk);
   real dst;
   pyrMeasure(s, x, y, z, gk.u, gk.dudr, dst);
   return dst;
}

/// Builds the local multipole M(u) = E + u*O + (1-u**2)*sc*C of site k from
/// the local multipoles at u = 1, rotates it to the global frame, and stores
/// the global frame dM/du (pyrsite). The odd components are dz, Qxz and Qyz
/// in the plane frame, and dx, Qxy and Qxz in the bond frame.
SEQ_ROUTINE
inline void pyrSiteRotate(int k,
                          int i,
                          const PyrSite* restrict site,
                          const PyrGeo* restrict geo,
                          const real (*restrict corr)[MPL_TOTAL],
                          real sc,
                          const real (*restrict pole)[MPL_TOTAL],
                          real (*restrict rpole)[MPL_TOTAL],
                          real (*restrict dm)[MPL_TOTAL])
{
   real u = geo[k].u;
   real tp[1][MPL_TOTAL], dp[1][MPL_TOTAL];
#if _OPENACC
#pragma acc loop seq
#endif
   for (int j = 0; j < MPL_TOTAL; ++j) {
      tp[0][j] = pole[i][j] + (1 - u * u) * sc * corr[k][j];
      dp[0][j] = -2 * u * sc * corr[k][j];
   }
   int o1, o2, o3;
   if (site[k].bnd) {
      o1 = MPL_PME_X;
      o2 = MPL_PME_XY;
      o3 = MPL_PME_XZ;
   } else {
      o1 = MPL_PME_Z;
      o2 = MPL_PME_XZ;
      o3 = MPL_PME_YZ;
   }
   tp[0][o1] = u * pole[i][o1];
   tp[0][o2] = u * pole[i][o2];
   tp[0][o3] = u * pole[i][o3];
   dp[0][o1] = pole[i][o1];
   dp[0][o2] = pole[i][o2];
   dp[0][o3] = pole[i][o3];
   real op[1][MPL_TOTAL];
   rotsite(0, geo[k].a, op, tp);
#if _OPENACC
#pragma acc loop seq
#endif
   for (int j = 0; j < MPL_TOTAL; ++j)
      rpole[i][j] = op[0][j];
   rotsite(0, geo[k].a, op, dp);
#if _OPENACC
#pragma acc loop seq
#endif
   for (int j = 0; j < MPL_TOTAL; ++j)
      dm[k][j] = op[0][j];
}

/// Forces frc on the triple atoms and the center of a site (the slots of
/// dudr) from the torque trq on its multipole (pyrtorq) and its dE/du d
/// (dpyrsum). A rotation of the frame is (x cross dx + y cross dy + z cross
/// dz)/2, and the energy changes by -trq.dtheta. The frame atoms of torque.f
/// are the slots other than the site atom, slot 3 of a center and slot 0 of
/// a neighbor site, which takes minus their sum.
SEQ_ROUTINE
inline void pyrSiteForce(const PyrSite& restrict s,
                         const PyrGeo& restrict geo,
                         const real* restrict x,
                         const real* restrict y,
                         const real* restrict z,
                         const real* restrict trq,
                         real d,
                         real (*restrict frc)[3])
{
   real a[3][3];
   PyrFrameWork wk;
   pyrFrame(s, x, y, z, a, wk);
   int ss = (s.cen == s.atom) ? 3 : 0;
   real sum[3] = {0, 0, 0};
#if _OPENACC
#pragma acc loop seq
#endif
   for (int sl = 0; sl < 4; ++sl) {
      if (sl == ss)
         continue;
      for (int q = 0; q < 3; ++q) {
         real da[3][3];
         pyrFrameDeriv(s, wk, sl, q, da);
         real dth[3] = {0, 0, 0};
         for (int k = 0; k < 3; ++k) {
            dth[0] += a[k][1] * da[k][2] - a[k][2] * da[k][1];
            dth[1] += a[k][2] * da[k][0] - a[k][0] * da[k][2];
            dth[2] += a[k][0] * da[k][1] - a[k][1] * da[k][0];
         }
         real g = -(real)0.5 * pyrDot3(trq, dth);
         frc[sl][q] = g;
         sum[q] += g;
      }
   }
   for (int q = 0; q < 3; ++q)
      frc[ss][q] = -sum[q];
   for (int sl = 0; sl < 4; ++sl)
      for (int q = 0; q < 3; ++q)
         frc[sl][q] += d * geo.dudr[sl][q];
}

/// Contracts Cartesian potential derivatives in the cphi order (potential,
/// gradient, xx, yy, zz, xy, xz, yz) with dM/du in the MPL_PME order (pyrdot);
/// dM/du has no charge, since the even corrections have none.
SEQ_ROUTINE
inline real pyrDot(const real* restrict phi, const real* restrict dm)
{
   return phi[1] * dm[MPL_PME_X] + phi[2] * dm[MPL_PME_Y] + phi[3] * dm[MPL_PME_Z] + phi[4] * dm[MPL_PME_XX] + phi[5] * dm[MPL_PME_YY]
      + phi[6] * dm[MPL_PME_ZZ] + 2 * (phi[7] * dm[MPL_PME_XY] + phi[8] * dm[MPL_PME_XZ] + phi[9] * dm[MPL_PME_YZ]);
}

/// The derivative of an induced dipole energy with the pyramidality of a
/// site, from the field e and field gradient de of the induced dipoles at the
/// site, de in the order xx, yy, zz, xy, xz, yz (dpyrfld; the monopole of
/// dM/du is always zero).
SEQ_ROUTINE
inline real pyrFieldDot(const real* restrict dm, real ex, real ey, real ez, const real* restrict de)
{
   return ex * dm[MPL_PME_X] + ey * dm[MPL_PME_Y] + ez * dm[MPL_PME_Z] + de[0] * dm[MPL_PME_XX] + de[1] * dm[MPL_PME_YY] + de[2] * dm[MPL_PME_ZZ]
      + 2 * (de[3] * dm[MPL_PME_XY] + de[4] * dm[MPL_PME_XZ] + de[5] * dm[MPL_PME_YZ]);
}

/// pyrFieldDot() from ufld e[3] and dufld g[6] (xx, 2xy, yy, 2xz, 2yz, zz)
/// at a site.
SEQ_ROUTINE
inline real pyrUfldDot(const real* restrict dm, const real* restrict e, const real* restrict g)
{
   real de[6] = {g[0], g[2], g[5], (real)0.5 * g[1], (real)0.5 * g[3], (real)0.5 * g[4]};
   return pyrFieldDot(dm, e[0], e[1], e[2], de);
}

/// The derivative of the Ewald self energy of the multipoles p, whose dipole
/// and quadrupole terms are fd*d.d and fq*Q:Q (empoleSelfFactors), along dm
/// (empole1c).
SEQ_ROUTINE
inline real pyrMpoleSelfDot(const real* restrict p, const real* restrict dm, real fd, real fq)
{
   real dpd = p[MPL_PME_X] * dm[MPL_PME_X] + p[MPL_PME_Y] * dm[MPL_PME_Y] + p[MPL_PME_Z] * dm[MPL_PME_Z];
   real qpq = p[MPL_PME_XX] * dm[MPL_PME_XX] + p[MPL_PME_YY] * dm[MPL_PME_YY] + p[MPL_PME_ZZ] * dm[MPL_PME_ZZ]
      + 2 * (p[MPL_PME_XY] * dm[MPL_PME_XY] + p[MPL_PME_XZ] * dm[MPL_PME_XZ] + p[MPL_PME_YZ] * dm[MPL_PME_YZ]);
   return 2 * (fd * dpd + fq * qpq);
}

/// The derivative of the Ewald self energy of the polarization at atom i,
/// -term*(uind+uinp)/2 . dM/du, the one that goes with the self torque
/// term*(d x (uind+uinp)/2) (epolar1c); without uinp the induced dipoles are
/// uind alone.
SEQ_ROUTINE
inline real pyrPolarSelfDot(
   const real* restrict dm, const real (*restrict uind)[3], const real (*restrict uinp)[3], int i, real term)
{
   real ux = uind[i][0], uy = uind[i][1], uz = uind[i][2];
   if (uinp) {
      ux = (real)0.5 * (ux + uinp[i][0]);
      uy = (real)0.5 * (uy + uinp[i][1]);
      uz = (real)0.5 * (uz + uinp[i][2]);
   }
   return -term * (ux * dm[MPL_PME_X] + uy * dm[MPL_PME_Y] + uz * dm[MPL_PME_Z]);
}

/// The derivative of the energy -f*E.d of the dipoles in a uniform external
/// field E (exfdedu).
SEQ_ROUTINE
inline real pyrExfieldDot(const real* restrict dm, real f, real ex, real ey, real ez)
{
   return -f * (ex * dm[MPL_PME_X] + ey * dm[MPL_PME_Y] + ez * dm[MPL_PME_Z]);
}
}
