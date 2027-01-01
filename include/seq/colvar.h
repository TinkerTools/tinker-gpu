#pragma once
#include "ff/colvar.h"
#include "ff/image.h"
#include "math/const.h"
#include "math/libfunc.h"
#include "seq/add.h"
#include "seq/colvarfit.h"

namespace tinker {
/// \ingroup ff
/// Offset of atom \c k from atom \c k1. An atom in a molecule other than that
/// of \c k1 is imaged next to it, since the atoms of a set need not share a
/// molecule; a molecule is kept whole.
#pragma acc routine seq
SEQ_ROUTINE
inline void colvarOffset(real& restrict dx,
                         real& restrict dy,
                         real& restrict dz,
                         int k,
                         int k1,
                         const real* restrict x,
                         const real* restrict y,
                         const real* restrict z,
                         const int* restrict molec,
                         TINKER_IMAGE_PARAMS)
{
   dx = x[k] - x[k1];
   dy = y[k] - y[k1];
   dz = z[k] - z[k1];
   if (molec[k1] != molec[k])
      image(dx, dy, dz);
}

/// \ingroup ff
/// Entry \c e of #Colvar::mcatom: its row \c r and its share \c v of the
/// center of the molecule of the row, `(m/M) (x - x1)` with x1 the first atom
/// of the row; a molecule is whole, so the offsets are not imaged. A molecule
/// with no mass has \c mcminv 0, so its center is x1.
#pragma acc routine seq
SEQ_ROUTINE
inline void colvarMolTerm(int& restrict r,
                          real* restrict v,
                          int e,
                          const int* restrict mcatom,
                          const int* restrict mcown,
                          const int* restrict mcref,
                          const real* restrict mcminv,
                          const real* restrict x,
                          const real* restrict y,
                          const real* restrict z,
                          const double* restrict mass)
{
   r = mcown[e];
   const int k = mcatom[e], k1 = mcref[r];
   const real wm = (real)mass[k] * mcminv[r];
   v[0] = wm * (x[k] - x[k1]);
   v[1] = wm * (y[k] - y[k1]);
   v[2] = wm * (z[k] - z[k1]);
}

/// \ingroup ff
/// Offset \c p of atom \c k, in the molecule of row \c rm, from atom \c k1,
/// with the molecule placed whole: its center at the copy nearest the center
/// of the molecule of row \c ra (which holds k1), or with ra < 0 nearest
/// `k1 + xc`, xc = (xc0, xc1, xc2). Each part of the sum is within one
/// molecule or imaged, so no large offsets cancel; the image moves the molecule
/// by a lattice vector, so dp/dx of atom k is still the identity. A center
/// placed farther than \c rlim stores `k + 1` in \c wrapflag
/// (#colvarCheckWrap). xc goes by value: a pointer that may be null makes
/// nvc++ copy it in at each OpenACC loop.
#pragma acc routine seq
SEQ_ROUTINE
inline void colvarPlace(real* restrict p,
                        int k,
                        int k1,
                        int rm,
                        int ra,
                        real xc0,
                        real xc1,
                        real xc2,
                        const int* restrict mcref,
                        const grad_prec (*restrict mcsum)[3],
                        real rlim,
                        int* restrict wrapflag,
                        const real* restrict x,
                        const real* restrict y,
                        const real* restrict z,
                        TINKER_IMAGE_PARAMS)
{
   const int km = mcref[rm];
   const real um[3] = {toFloatGrad<real>(mcsum[rm][0]), toFloatGrad<real>(mcsum[rm][1]), toFloatGrad<real>(mcsum[rm][2])};
   // d: the center of the molecule from the point it is placed against; o: that point from k1
   real d[3], o[3];
   if (ra >= 0) {
      const int ka = mcref[ra];
      const real ua[3] = {toFloatGrad<real>(mcsum[ra][0]), toFloatGrad<real>(mcsum[ra][1]), toFloatGrad<real>(mcsum[ra][2])};
      d[0] = (x[km] - x[ka]) + (um[0] - ua[0]);
      d[1] = (y[km] - y[ka]) + (um[1] - ua[1]);
      d[2] = (z[km] - z[ka]) + (um[2] - ua[2]);
      o[0] = (x[ka] - x[k1]) + ua[0];
      o[1] = (y[ka] - y[k1]) + ua[1];
      o[2] = (z[ka] - z[k1]) + ua[2];
   } else {
      d[0] = (x[km] - x[k1]) + (um[0] - xc0);
      d[1] = (y[km] - y[k1]) + (um[1] - xc1);
      d[2] = (z[km] - z[k1]) + (um[2] - xc2);
      o[0] = xc0, o[1] = xc1, o[2] = xc2;
   }
   image(d[0], d[1], d[2]);
   if (d[0] * d[0] + d[1] * d[1] + d[2] * d[2] > rlim * rlim)
      wrapflag[0] = k + 1;
   p[0] = ((x[k] - x[km]) - um[0]) + d[0] + o[0];
   p[1] = ((y[k] - y[km]) - um[1]) + d[1] + o[1];
   p[2] = ((z[k] - z[km]) - um[2]) + d[2] + o[2];
}

/// \ingroup ff
/// Entry \c j of #Colvar::satom: its set \c s, the offset \c p of its atom
/// from the first atom of the set (#colvarOffset), zero for the first atom
/// itself, and the mass weight \c wm of the atom in the set; `wm p` is its
/// share of the center of the set, and the fit records of the set take their
/// sums from \c p. An atom in the molecule of the first atom is not imaged;
/// with a set that spans molecules in a periodic box, #colvarSetPlace then
/// places the atoms of the other molecules.
#pragma acc routine seq
SEQ_ROUTINE
inline void colvarSetTerm(int& restrict s,
                          real* restrict p,
                          real& restrict wm,
                          int j,
                          const int* restrict sown,
                          const int (*restrict srange)[2],
                          const int* restrict satom,
                          const real* restrict sminv,
                          const real* restrict x,
                          const real* restrict y,
                          const real* restrict z,
                          const double* restrict mass,
                          const int* restrict molec,
                          TINKER_IMAGE_PARAMS)
{
   s = sown[j];
   const int j1 = srange[s][0];
   const int k = satom[j];
   wm = (real)mass[k] * sminv[s];
   p[0] = 0, p[1] = 0, p[2] = 0;
   if (j != j1)
      colvarOffset(p[0], p[1], p[2], k, satom[j1], x, y, z, molec, TINKER_IMAGE_ARGS);
}

/// \ingroup ff
/// Replaces the offset \c p of entry \c j of set \c s (#colvarSetTerm) when
/// its atom is in a molecule other than that of the first atom of the set:
/// the molecule placed whole (#colvarPlace). Apart from #colvarSetTerm so
/// that nvc++ inlines both: an out-of-line OpenACC routine call with this
/// many arguments lost its results in the mixed-precision build (nvc++ 24.5).
#pragma acc routine seq
SEQ_ROUTINE
inline void colvarSetPlace(real* restrict p,
                           int j,
                           int s,
                           const int (*restrict srange)[2],
                           const int* restrict satom,
                           const int* restrict sctr,
                           const int* restrict sanc,
                           const int* restrict mcref,
                           const grad_prec (*restrict mcsum)[3],
                           real rlim,
                           int* restrict wrapflag,
                           const real* restrict x,
                           const real* restrict y,
                           const real* restrict z,
                           TINKER_IMAGE_PARAMS)
{
   const int rm = sctr[j];
   if (rm >= 0)
      colvarPlace(p, satom[j], satom[srange[s][0]], rm, sanc[s], 0, 0, 0, mcref, mcsum, rlim, wrapflag, x, y, z, TINKER_IMAGE_ARGS);
}

/// \ingroup ff
/// Center of set \c s from the summed offsets of its atoms.
#pragma acc routine seq
SEQ_ROUTINE
inline void colvarSetCenter(real& restrict cx,
                            real& restrict cy,
                            real& restrict cz,
                            int s,
                            const grad_prec (*restrict ssum)[3],
                            const int (*restrict srange)[2],
                            const int* restrict satom,
                            const real* restrict x,
                            const real* restrict y,
                            const real* restrict z)
{
   const int k1 = satom[srange[s][0]];
   cx = x[k1] + toFloatGrad<real>(ssum[s][0]);
   cy = y[k1] + toFloatGrad<real>(ssum[s][1]);
   cz = z[k1] + toFloatGrad<real>(ssum[s][2]);
}

/// \ingroup ff
/// DISTANCE, slot \c g of CV \c i: the distance between the centers of sets A
/// and B, imaged if their first atoms are in different molecules. The slots
/// are the atoms of A, then the atoms of B; a zero distance has a zero
/// gradient. The first slot also writes q and W. Returns q and dq/dx of the
/// slot in \c q and \c gs.
#pragma acc routine seq
SEQ_ROUTINE
inline void colvarDistanceSlot(real& restrict q,
                               real& restrict gsx,
                               real& restrict gsy,
                               real& restrict gsz,
                               int g,
                               int i,
                               real* restrict val,
                               real (*restrict w)[9],
                               real (*restrict grad)[3],
                               const grad_prec (*restrict ssum)[3],
                               const int (*restrict iarg)[4],
                               const int (*restrict slot)[2],
                               const int (*restrict srange)[2],
                               const int* restrict satom,
                               const real* restrict sminv,
                               const real* restrict x,
                               const real* restrict y,
                               const real* restrict z,
                               const double* restrict mass,
                               const int* restrict molec,
                               TINKER_IMAGE_PARAMS)
{
   const int sa = iarg[i][0], sb = iarg[i][1];
   real xa, ya, za, xb, yb, zb;
   colvarSetCenter(xa, ya, za, sa, ssum, srange, satom, x, y, z);
   colvarSetCenter(xb, yb, zb, sb, ssum, srange, satom, x, y, z);
   real xr = xa - xb, yr = ya - yb, zr = za - zb;
   const int ja1 = srange[sa][0], ja2 = srange[sa][1], jb1 = srange[sb][0];
   if (molec[satom[ja1]] != molec[satom[jb1]])
      image(xr, yr, zr);
   const real r = REAL_SQRT(xr * xr + yr * yr + zr * zr);
   const real rinv = (r == 0 ? 0 : REAL_RECIP(r));
   const real ux = xr * rinv, uy = yr * rinv, uz = zr * rinv;

   const int g0 = slot[i][0];
   if (g == g0) {
      val[i] = r;
      w[i][0] = xr * ux, w[i][1] = xr * uy, w[i][2] = xr * uz;
      w[i][3] = yr * ux, w[i][4] = yr * uy, w[i][5] = yr * uz;
      w[i][6] = zr * ux, w[i][7] = zr * uy, w[i][8] = zr * uz;
   }

   const int local = g - g0;
   const int na = ja2 - ja1;
   const int j = (local < na ? ja1 + local : jb1 + local - na);
   const real wt = (real)mass[satom[j]] * (local < na ? sminv[sa] : -sminv[sb]);
   q = r;
   gsx = wt * ux;
   gsy = wt * uy;
   gsz = wt * uz;
   grad[g][0] = gsx;
   grad[g][1] = gsy;
   grad[g][2] = gsz;
}

/// \ingroup ff
/// POSITION, slot \c g of CV \c i: the distance from the center of set A to
/// the fixed point of the CV over the axes of its mask, d = center - point
/// with the other axes zeroed, then imaged in any periodic box, as Tinker
/// takes it for RESTRAIN-POSITION and RESTRAIN-PLANE. The slots are the atoms
/// of A, each with its mass weight in A times the unit vector, the axes the
/// mask leaves out zeroed (the exact derivative, even where the image moves d
/// off them); a zero distance has a zero gradient. The first slot also writes
/// q and W, d (x) dq/dx of the center.
#pragma acc routine seq
SEQ_ROUTINE
inline void colvarPositionSlot(real& restrict q,
                               real& restrict gsx,
                               real& restrict gsy,
                               real& restrict gsz,
                               int g,
                               int i,
                               real* restrict val,
                               real (*restrict w)[9],
                               real (*restrict grad)[3],
                               const grad_prec (*restrict ssum)[3],
                               const int (*restrict iarg)[4],
                               const int (*restrict slot)[2],
                               const int (*restrict srange)[2],
                               const int* restrict satom,
                               const real* restrict sminv,
                               const real* restrict x,
                               const real* restrict y,
                               const real* restrict z,
                               const double* restrict mass,
                               const real (*restrict cpoint)[3],
                               TINKER_IMAGE_PARAMS)
{
   const int sa = iarg[i][0], mask = iarg[i][1];
   real xa, ya, za;
   colvarSetCenter(xa, ya, za, sa, ssum, srange, satom, x, y, z);
   real xr = (mask & 1) ? xa - cpoint[i][0] : 0;
   real yr = (mask & 2) ? ya - cpoint[i][1] : 0;
   real zr = (mask & 4) ? za - cpoint[i][2] : 0;
   image(xr, yr, zr);
   const real r = REAL_SQRT(xr * xr + yr * yr + zr * zr);
   const real rinv = (r == 0 ? 0 : REAL_RECIP(r));
   // dq/dx of the center: the unit vector on the axes of the mask
   const real ux = (mask & 1) ? xr * rinv : 0;
   const real uy = (mask & 2) ? yr * rinv : 0;
   const real uz = (mask & 4) ? zr * rinv : 0;

   const int g0 = slot[i][0];
   if (g == g0) {
      val[i] = r;
      w[i][0] = xr * ux, w[i][1] = xr * uy, w[i][2] = xr * uz;
      w[i][3] = yr * ux, w[i][4] = yr * uy, w[i][5] = yr * uz;
      w[i][6] = zr * ux, w[i][7] = zr * uy, w[i][8] = zr * uz;
   }

   const real wt = (real)mass[satom[srange[sa][0] + g - g0]] * sminv[sa];
   q = r;
   gsx = wt * ux;
   gsy = wt * uy;
   gsz = wt * uz;
   grad[g][0] = gsx;
   grad[g][1] = gsy;
   grad[g][2] = gsz;
}

/// \ingroup ff
/// The vector from \c ca, the center of set \c sa, to \c cb, that of set
/// \c sb, imaged if the first atoms of the two sets are in different
/// molecules, as for a DISTANCE.
#pragma acc routine seq
SEQ_ROUTINE
inline void colvarBond(real* restrict r,
                       int sa,
                       int sb,
                       const real* restrict ca,
                       const real* restrict cb,
                       const int (*restrict srange)[2],
                       const int* restrict satom,
                       const int* restrict molec,
                       TINKER_IMAGE_PARAMS)
{
   r[0] = cb[0] - ca[0];
   r[1] = cb[1] - ca[1];
   r[2] = cb[2] - ca[2];
   if (molec[satom[srange[sa][0]]] != molec[satom[srange[sb][0]]])
      image(r[0], r[1], r[2]);
}

/// \ingroup ff
/// ANGLE and TORSION, slot \c g of CV \c i, in radians. ANGLE is the angle at
/// the center of set B between the centers of A and C, in [0, pi]; TORSION is
/// the torsion of the centers of A, B, C and D about B-C, in (-pi, pi], with
/// the sign convention of RESTRAIN-TORSION in Tinker (egeom1.f). Each bond
/// vector is imaged as for a DISTANCE. The slots are the atoms of A, then B, C
/// and D; a slot takes its mass weight in its set times dq/dx of the center of
/// the set. Collinear centers keep the floors of egeom1.f: an angle of 0 or
/// 180 has a zero gradient, and a torsion with A, B and C (or B, C and D)
/// collinear reads 0 and has no gradient from that side. The first slot also
/// writes q and W.
#pragma acc routine seq
SEQ_ROUTINE
inline void colvarGeomSlot(real& restrict q,
                           real& restrict gsx,
                           real& restrict gsy,
                           real& restrict gsz,
                           int g,
                           int i,
                           bool torsion,
                           real* restrict val,
                           real (*restrict w)[9],
                           real (*restrict grad)[3],
                           const grad_prec (*restrict ssum)[3],
                           const int (*restrict iarg)[4],
                           const int (*restrict slot)[2],
                           const int (*restrict srange)[2],
                           const int* restrict satom,
                           const real* restrict sminv,
                           const real* restrict x,
                           const real* restrict y,
                           const real* restrict z,
                           const double* restrict mass,
                           const int* restrict molec,
                           TINKER_IMAGE_PARAMS)
{
   const int ns = (torsion ? 4 : 3);
   real cen[4][3];
   for (int k = 0; k < ns; ++k)
      colvarSetCenter(cen[k][0], cen[k][1], cen[k][2], iarg[i][k], ssum, srange, satom, x, y, z);

   // dq/dx of the center of each set, and W from the bond vectors
   real gc[4][3], ww[9];
   if (torsion) {
      real ba[3], cb[3], dc[3];
      colvarBond(ba, iarg[i][0], iarg[i][1], cen[0], cen[1], srange, satom, molec, TINKER_IMAGE_ARGS);
      colvarBond(cb, iarg[i][1], iarg[i][2], cen[1], cen[2], srange, satom, molec, TINKER_IMAGE_ARGS);
      colvarBond(dc, iarg[i][2], iarg[i][3], cen[2], cen[3], srange, satom, molec, TINKER_IMAGE_ARGS);
      const real xt = ba[1] * cb[2] - cb[1] * ba[2];
      const real yt = ba[2] * cb[0] - cb[2] * ba[0];
      const real zt = ba[0] * cb[1] - cb[0] * ba[1];
      const real xu = cb[1] * dc[2] - dc[1] * cb[2];
      const real yu = cb[2] * dc[0] - dc[2] * cb[0];
      const real zu = cb[0] * dc[1] - dc[0] * cb[1];
      const real xtu = yt * zu - yu * zt;
      const real ytu = zt * xu - zu * xt;
      const real ztu = xt * yu - xu * yt;
      const real rt2 = REAL_MAX(xt * xt + yt * yt + zt * zt, (real)0.0001);
      const real ru2 = REAL_MAX(xu * xu + yu * yu + zu * zu, (real)0.0001);
      const real rcb = REAL_MAX(REAL_SQRT(cb[0] * cb[0] + cb[1] * cb[1] + cb[2] * cb[2]), (real)0.0001);
      const real cosine = xt * xu + yt * yu + zt * zu;
      const real sine = (cb[0] * xtu + cb[1] * ytu + cb[2] * ztu) * REAL_RECIP(rcb);
      // atan2 stays accurate near 0 and 180 degrees, where acos does not
      q = REAL_ATAN2(sine, cosine);

      const real rtinv = REAL_RECIP(rt2 * rcb), ruinv = REAL_RECIP(ru2 * rcb);
      const real dxt = (yt * cb[2] - cb[1] * zt) * rtinv;
      const real dyt = (zt * cb[0] - cb[2] * xt) * rtinv;
      const real dzt = (xt * cb[1] - cb[0] * yt) * rtinv;
      const real dxu = -(yu * cb[2] - cb[1] * zu) * ruinv;
      const real dyu = -(zu * cb[0] - cb[2] * xu) * ruinv;
      const real dzu = -(xu * cb[1] - cb[0] * yu) * ruinv;
      const real ca[3] = {ba[0] + cb[0], ba[1] + cb[1], ba[2] + cb[2]}; // c - a
      const real db[3] = {cb[0] + dc[0], cb[1] + dc[1], cb[2] + dc[2]}; // d - b
      gc[0][0] = cb[2] * dyt - cb[1] * dzt;
      gc[0][1] = cb[0] * dzt - cb[2] * dxt;
      gc[0][2] = cb[1] * dxt - cb[0] * dyt;
      gc[1][0] = ca[1] * dzt - ca[2] * dyt + dc[2] * dyu - dc[1] * dzu;
      gc[1][1] = ca[2] * dxt - ca[0] * dzt + dc[0] * dzu - dc[2] * dxu;
      gc[1][2] = ca[0] * dyt - ca[1] * dxt + dc[1] * dxu - dc[0] * dyu;
      gc[2][0] = ba[2] * dyt - ba[1] * dzt + db[1] * dzu - db[2] * dyu;
      gc[2][1] = ba[0] * dzt - ba[2] * dxt + db[2] * dxu - db[0] * dzu;
      gc[2][2] = ba[1] * dxt - ba[0] * dyt + db[0] * dyu - db[1] * dxu;
      gc[3][0] = cb[2] * dyu - cb[1] * dzu;
      gc[3][1] = cb[0] * dzu - cb[2] * dxu;
      gc[3][2] = cb[1] * dxu - cb[0] * dyu;
      // positions from the center of A: 0, ba, ba + cb, ba + cb + dc
      for (int a = 0; a < 3; ++a)
         for (int b = 0; b < 3; ++b)
            ww[3 * a + b] = -ba[a] * gc[0][b] + cb[a] * (gc[2][b] + gc[3][b]) + dc[a] * gc[3][b];
   } else {
      real u[3], v[3];
      colvarBond(u, iarg[i][1], iarg[i][0], cen[1], cen[0], srange, satom, molec, TINKER_IMAGE_ARGS); // A - B
      colvarBond(v, iarg[i][1], iarg[i][2], cen[1], cen[2], srange, satom, molec, TINKER_IMAGE_ARGS); // C - B
      const real xn = u[1] * v[2] - u[2] * v[1];
      const real yn = u[2] * v[0] - u[0] * v[2];
      const real zn = u[0] * v[1] - u[1] * v[0];
      const real rn = REAL_SQRT(xn * xn + yn * yn + zn * zn);
      const real dot = u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
      q = REAL_ATAN2(rn, dot);
      // dq/du = (u x n) / (u^2 |n|), dq/dv = (n x v) / (v^2 |n|)
      const real rp = REAL_MAX(rn, (real)0.0001);
      const real uu = REAL_MAX(u[0] * u[0] + u[1] * u[1] + u[2] * u[2], (real)0.0001);
      const real vv = REAL_MAX(v[0] * v[0] + v[1] * v[1] + v[2] * v[2], (real)0.0001);
      const real fu = REAL_RECIP(uu * rp), fv = REAL_RECIP(vv * rp);
      gc[0][0] = (u[1] * zn - u[2] * yn) * fu;
      gc[0][1] = (u[2] * xn - u[0] * zn) * fu;
      gc[0][2] = (u[0] * yn - u[1] * xn) * fu;
      gc[2][0] = (yn * v[2] - zn * v[1]) * fv;
      gc[2][1] = (zn * v[0] - xn * v[2]) * fv;
      gc[2][2] = (xn * v[1] - yn * v[0]) * fv;
      for (int b = 0; b < 3; ++b)
         gc[1][b] = -gc[0][b] - gc[2][b];
      // positions from the center of B: u, 0, v
      for (int a = 0; a < 3; ++a)
         for (int b = 0; b < 3; ++b)
            ww[3 * a + b] = u[a] * gc[0][b] + v[a] * gc[2][b];
   }

   const int g0 = slot[i][0];
   if (g == g0) {
      val[i] = q;
      for (int k = 0; k < 9; ++k)
         w[i][k] = ww[k];
   }

   // the set of the slot and the atom's entry in it
   int local = g - g0, k = 0;
   for (; k < ns - 1; ++k) {
      const int s = iarg[i][k];
      const int n = srange[s][1] - srange[s][0];
      if (local < n)
         break;
      local -= n;
   }
   const int s = iarg[i][k];
   const real wt = (real)mass[satom[srange[s][0] + local]] * sminv[s];
   gsx = wt * gc[k][0];
   gsy = wt * gc[k][1];
   gsz = wt * gc[k][2];
   grad[g][0] = gsx;
   grad[g][1] = gsy;
   grad[g][2] = gsz;
}

/// \ingroup ff
/// Position \c p of atom \c k, of RMSD slot \c g, as the RMSD CVs see it: its
/// offset from the anchor atom \c k0, not imaged within the molecule of k0,
/// otherwise placed with its molecule whole (#colvarPlace) as #Colvar::gplace
/// says, against the center of the molecule of another row or the fit center
/// xc of fit record \c f; or its absolute position with no anchor (k0 < 0, no
/// fit and no periodic box).
#pragma acc routine seq
SEQ_ROUTINE
inline void colvarRmsdPos(real* restrict p,
                          int g,
                          int k,
                          int k0,
                          int f,
                          const real (*restrict fcen)[3],
                          const int (*restrict gplace)[2],
                          const int* restrict mcref,
                          const grad_prec (*restrict mcsum)[3],
                          real rlim,
                          int* restrict wrapflag,
                          const real* restrict x,
                          const real* restrict y,
                          const real* restrict z,
                          const int* restrict molec,
                          TINKER_IMAGE_PARAMS)
{
   if (k0 < 0) {
      p[0] = x[k], p[1] = y[k], p[2] = z[k];
   } else if (gplace[g][0] < 0) {
      colvarOffset(p[0], p[1], p[2], k, k0, x, y, z, molec, TINKER_IMAGE_ARGS);
   } else {
      // against xc (gplace[g][1] = -2) only in an RMSD with a fit
      const int ra = gplace[g][1];
      real c[3] = {0, 0, 0};
      if (ra < 0)
         c[0] = fcen[f][0], c[1] = fcen[f][1], c[2] = fcen[f][2];
      colvarPlace(p, k, k0, gplace[g][0], ra, c[0], c[1], c[2], mcref, mcsum, rlim, wrapflag, x, y, z, TINKER_IMAGE_ARGS);
   }
}

/// \ingroup ff
/// The share of fit entry \c e in the sums of its record: `v[0..2]` = w p and
/// `v[3+3a+b]` = w p_a y_b, p the offset of the atom from the first atom of
/// the set (#colvarSetTerm) and y its centered reference position.
#pragma acc routine seq
SEQ_ROUTINE
inline void colvarFitTerm(real* restrict v,
                          int e,
                          const real* restrict p,
                          const real* restrict fwt,
                          const real (*restrict fyref)[3])
{
   const real w = fwt[e];
   for (int a = 0; a < 3; ++a) {
      v[a] = w * p[a];
      for (int b = 0; b < 3; ++b)
         v[3 + 3 * a + b] = w * p[a] * fyref[e][b];
   }
}

/// \ingroup ff
/// Fit record \c f from its summed terms: the weighted center, and the
/// rotation from the largest eigenvector of N(C) (#colvarHorn), which is
/// scaled to unit norm of C for the Jacobi rotations; the eigenvalues are
/// stored unscaled. A zero C (all the atoms at their center) leaves R = I.
#pragma acc routine seq
SEQ_ROUTINE
inline void colvarFitSolve(int f,
                           const grad_prec (*restrict fsum)[12],
                           real (*restrict frot)[9],
                           real (*restrict fcen)[3],
                           real (*restrict feval)[4],
                           real (*restrict fevec)[16])
{
   real c[9];
   real cc = 0;
   for (int a = 0; a < 3; ++a)
      fcen[f][a] = toFloatGrad<real>(fsum[f][a]);
   for (int a = 0; a < 9; ++a) {
      c[a] = toFloatGrad<real>(fsum[f][3 + a]);
      cc += c[a] * c[a];
   }
   real n[16], ev[4], evec[16];
   if (cc > 0) {
      const real scale = REAL_SQRT(cc);
      for (int a = 0; a < 9; ++a)
         c[a] /= scale;
      colvarHorn(n, c);
      colvarJacobi4(n, ev, evec);
      for (int k = 0; k < 4; ++k)
         ev[k] *= scale;
   } else {
      for (int k = 0; k < 16; ++k)
         evec[k] = (k % 5 == 0 ? 1 : 0);
      for (int k = 0; k < 4; ++k)
         ev[k] = 0;
   }
   colvarQuatRot(frot[f], evec);
   for (int k = 0; k < 4; ++k)
      feval[f][k] = ev[k];
   for (int k = 0; k < 16; ++k)
      fevec[f][k] = evec[k];
}

/// \ingroup ff
/// Residual of slot \c g, a slot of set A of RMSD CV \c i: res = R (p - xc) - y
/// with p the position of the atom (#colvarRmsdPos), xc and R of the fit
/// record, and y the reference of slot \c gr (g itself, or the slot whose
/// reference a CV-PERMUTE labelling gives it); with no fit, R = I and xc = 0.
/// With gr < 0 it returns R (p - xc), y = 0. Also returns dx = p - xc. (One
/// routine, not a rotation routine under it: nvc++ in mixed precision loses
/// results one call level deeper, see the doc of #colvarSetPlace.)
#pragma acc routine seq
SEQ_ROUTINE
inline void colvarRmsdResidual(real* restrict res,
                               real* restrict dx,
                               int g,
                               int gr,
                               int i,
                               const int (*restrict iarg)[4],
                               const int (*restrict srange)[2],
                               const int* restrict satom,
                               const int* restrict gatom,
                               const real (*restrict frot)[9],
                               const real (*restrict fcen)[3],
                               const real (*restrict sref)[3],
                               const real* restrict x,
                               const real* restrict y,
                               const real* restrict z,
                               const int* restrict molec,
                               TINKER_IMAGE_PARAMS,
                               const int (*restrict gplace)[2],
                               const int* restrict mcref,
                               const grad_prec (*restrict mcsum)[3],
                               real rlim,
                               int* restrict wrapflag)
{
   const int f = iarg[i][1], sk = iarg[i][2];
   const int k0 = (sk >= 0 ? satom[srange[sk][0]] : -1);
   real p[3];
   colvarRmsdPos(p, g, gatom[g], k0, f, fcen, gplace, mcref, mcsum, rlim, wrapflag, x, y, z, molec, TINKER_IMAGE_ARGS);
   real yr[3] = {0, 0, 0};
   if (gr >= 0)
      yr[0] = sref[gr][0], yr[1] = sref[gr][1], yr[2] = sref[gr][2];
   if (f >= 0) {
      for (int a = 0; a < 3; ++a)
         dx[a] = p[a] - fcen[f][a];
      for (int a = 0; a < 3; ++a)
         res[a] = frot[f][3 * a] * dx[0] + frot[f][3 * a + 1] * dx[1] + frot[f][3 * a + 2] * dx[2] - yr[a];
   } else {
      for (int a = 0; a < 3; ++a) {
         dx[a] = p[a];
         res[a] = p[a] - yr[a];
      }
   }
}

/// \ingroup ff
/// Number of labellings #colvarPermChoose scores per placement of each atom.
constexpr int kPermChunk = 4;

/// \ingroup ff
/// The labelling of CV-PERMUTE record \c r, of RMSD CV \c i, that fits best:
/// the first l with the lowest sum over the atoms k of the group of
/// w |rp_k - y_l,k|^2, rp_k = R (p_k - xc) (#colvarRmsdResidual with no
/// reference) and y_l,k the reference of slot
/// pmap[off + l n + k] (#Colvar::prow). Each atom is placed and rotated once
/// per chunk of #kPermChunk labellings, not once per labelling. Every slot of
/// the group finds the same l from the same arithmetic. Also returns rp and
/// dx of slot \c g, an atom of the group, so that its own residual needs no
/// second placement. Used by OpenACC only; CUDA picks the labelling with one
/// warp per record before the residual pass (colvarPick_cu1).
#pragma acc routine seq
SEQ_ROUTINE
inline int colvarPermChoose(real* restrict rpg,
                            real* restrict dxg,
                            int g,
                            int r,
                            int i,
                            const int (*restrict prow)[3],
                            const int* restrict pmap,
                            const int (*restrict iarg)[4],
                            const int (*restrict srange)[2],
                            const int* restrict satom,
                            const int* restrict gatom,
                            const real (*restrict frot)[9],
                            const real (*restrict fcen)[3],
                            const real (*restrict sref)[3],
                            const real* restrict gwt,
                            const real* restrict x,
                            const real* restrict y,
                            const real* restrict z,
                            const int* restrict molec,
                            TINKER_IMAGE_PARAMS,
                            const int (*restrict gplace)[2],
                            const int* restrict mcref,
                            const grad_prec (*restrict mcsum)[3],
                            real rlim,
                            int* restrict wrapflag)
{
   const int off = prow[r][0], na = prow[r][1], nl = prow[r][2];
   int best = 0;
   real cbest = 0;
   for (int l0 = 0; l0 < nl; l0 += kPermChunk) {
      real cost[kPermChunk];
      for (int j = 0; j < kPermChunk; ++j)
         cost[j] = 0;
      for (int k = 0; k < na; ++k) {
         const int gk = pmap[off + k];
         real rp[3], dx[3];
         colvarRmsdResidual(rp, dx, gk, -1, i, iarg, srange, satom, gatom, frot, fcen, sref, x, y, z, molec,
            TINKER_IMAGE_ARGS, gplace, mcref, mcsum, rlim, wrapflag);
         if (gk == g)
            for (int a = 0; a < 3; ++a)
               rpg[a] = rp[a], dxg[a] = dx[a];
         const real wk = gwt[gk];
         for (int j = 0; j < kPermChunk; ++j)
            if (l0 + j < nl) {
               const int gr = pmap[off + (l0 + j) * na + k];
               const real d0 = rp[0] - sref[gr][0], d1 = rp[1] - sref[gr][1], d2 = rp[2] - sref[gr][2];
               cost[j] += wk * (d0 * d0 + d1 * d1 + d2 * d2);
            }
      }
      for (int j = 0; j < kPermChunk; ++j)
         if (l0 + j < nl and (l0 + j == 0 or cost[j] < cbest)) {
            best = l0 + j;
            cbest = cost[j];
         }
   }
   return best;
}

/// \ingroup ff
/// The share of slot \c g in the residual sums of its RMSD CV: `v[0]` = w |res|^2,
/// `v[1..3]` = w res and `v[4+3a+b]` = w res_a dx_b (#colvarRmsdResidual).
/// Returns the CV in \c i, or -1 for a slot of another type or of the fit set.
/// A slot of set A takes the reference of slot gref[g] (g itself with gref
/// null, no CV-PERMUTE group), which holds g from setup and, for a slot of a
/// group, the slot the best labelling gives it. With gperm, prow and pmap
/// given (OpenACC) a slot of a group finds that labelling itself
/// (#colvarPermChoose) and writes gref[g] for the slot pass; with them null
/// (CUDA) the pick pass has written gref before this pass, which only reads it.
#pragma acc routine seq
SEQ_ROUTINE
inline void colvarResidTerm(int& restrict i,
                            real* restrict v,
                            int g,
                            const int* restrict gcv,
                            const int* restrict type,
                            const int (*restrict iarg)[4],
                            const int (*restrict slot)[2],
                            const int (*restrict srange)[2],
                            const int* restrict satom,
                            const int* restrict gatom,
                            const real (*restrict frot)[9],
                            const real (*restrict fcen)[3],
                            const real (*restrict sref)[3],
                            const real* restrict gwt,
                            const real* restrict x,
                            const real* restrict y,
                            const real* restrict z,
                            const int* restrict molec,
                            TINKER_IMAGE_PARAMS,
                            const int (*restrict gplace)[2],
                            const int* restrict mcref,
                            const grad_prec (*restrict mcsum)[3],
                            real rlim,
                            int* restrict wrapflag,
                            const int (*restrict gperm)[2],
                            const int (*restrict prow)[3],
                            const int* restrict pmap,
                            int* restrict gref)
{
   i = gcv[g];
   for (int k = 0; k < 13; ++k)
      v[k] = 0;
   if (type[i] != (int)ColvarType::RMSD) {
      i = -1;
      return;
   }
   const int sa = iarg[i][0];
   if (g - slot[i][0] >= srange[sa][1] - srange[sa][0]) {
      i = -1;
      return;
   }
   real res[3], dx[3];
   const int r = (gperm ? gperm[g][0] : -1);
   if (r >= 0) {
      // the group places this atom too: its residual from that rp
      const int l = colvarPermChoose(res, dx, g, r, i, prow, pmap, iarg, srange, satom, gatom, frot, fcen, sref, gwt,
         x, y, z, molec, TINKER_IMAGE_ARGS, gplace, mcref, mcsum, rlim, wrapflag);
      const int gr = pmap[prow[r][0] + l * prow[r][1] + gperm[g][1]];
      for (int a = 0; a < 3; ++a)
         res[a] -= sref[gr][a];
      gref[g] = gr;
   } else {
      const int gr = (gref ? gref[g] : g);
      colvarRmsdResidual(res, dx, g, gr, i, iarg, srange, satom, gatom, frot, fcen, sref, x, y, z, molec, TINKER_IMAGE_ARGS, gplace, mcref, mcsum, rlim, wrapflag);
   }
   const real w = gwt[g];
   v[0] = w * (res[0] * res[0] + res[1] * res[1] + res[2] * res[2]);
   for (int a = 0; a < 3; ++a) {
      v[1 + a] = w * res[a];
      for (int b = 0; b < 3; ++b)
         v[4 + 3 * a + b] = w * res[a] * dx[b];
   }
}

/// \ingroup ff
/// RMSD, slot \c g of CV \c i: d = sqrt(sum over A of w |res|^2) from the
/// residual sums. A slot of set A has dd/dx = w R^T res / d. With a fit set
/// other than A, a slot of the fit set has dd/dx = w (B y - t), where
/// t = R^T (sum of w res) / d and B = dd/dC from the derivative of the fit
/// (#colvarFitAdjoint) with dd/dR = (sum of w res dx^T) / d; for a self-fit
/// both vanish at the optimum, and A has no other slots. The first slot also
/// writes q and W, from the sums: W_A = (sum of w x res^T) R / d, and for the
/// fit set W_F = C B^T - xc t^T. A zero d has a zero gradient. A slot of A
/// takes the reference of slot gref[g], as the residual pass chose it
/// (#colvarResidTerm), or its own with gref null (no CV-PERMUTE group), so
/// the sums, the gradient and W are those of one labelling.
#pragma acc routine seq
SEQ_ROUTINE
inline void colvarRmsdSlot(real& restrict q,
                           real& restrict gsx,
                           real& restrict gsy,
                           real& restrict gsz,
                           int g,
                           int i,
                           real* restrict val,
                           real (*restrict w)[9],
                           real (*restrict grad)[3],
                           const int (*restrict iarg)[4],
                           const int (*restrict slot)[2],
                           const int (*restrict srange)[2],
                           const int* restrict satom,
                           const int* restrict gatom,
                           const grad_prec (*restrict fsum)[12],
                           const real (*restrict frot)[9],
                           const real (*restrict fcen)[3],
                           const real (*restrict feval)[4],
                           const real (*restrict fevec)[16],
                           const grad_prec (*restrict csum)[13],
                           const real (*restrict sref)[3],
                           const real* restrict gwt,
                           const real* restrict x,
                           const real* restrict y,
                           const real* restrict z,
                           const int* restrict molec,
                           TINKER_IMAGE_PARAMS,
                           const int (*restrict gplace)[2],
                           const int* restrict mcref,
                           const grad_prec (*restrict mcsum)[3],
                           real rlim,
                           int* restrict wrapflag,
                           const int* restrict gref)
{
   const int sa = iarg[i][0], f = iarg[i][1];
   const bool fitted = (f >= 0 and iarg[i][3] == 0);
   real cs[13];
   for (int k = 0; k < 13; ++k)
      cs[k] = toFloatGrad<real>(csum[i][k]);
   const real d = REAL_SQRT(cs[0] > 0 ? cs[0] : 0);
   const real dinv = (d > 0 ? 1 / d : 0);
   real r[9], xc[3];
   for (int k = 0; k < 9; ++k)
      r[k] = (f >= 0 ? frot[f][k] : (k % 4 == 0 ? 1 : 0));
   for (int a = 0; a < 3; ++a)
      xc[a] = (f >= 0 ? fcen[f][a] : 0);

   // dd/dC and the translation term of the fit set, for the slots of the
   // fit set and for W at the first slot
   const int g0 = slot[i][0];
   const int na = srange[sa][1] - srange[sa][0];
   const bool ina = (g - g0 < na);
   real bm[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, t[3] = {0, 0, 0};
   if (fitted and (not ina or g == g0)) {
      real gm[9];
      for (int k = 0; k < 9; ++k)
         gm[k] = cs[4 + k] * dinv;
      colvarFitAdjoint(bm, gm, feval[f], fevec[f]);
      for (int a = 0; a < 3; ++a)
         t[a] = (r[a] * cs[1] + r[3 + a] * cs[2] + r[6 + a] * cs[3]) * dinv;
   }

   real gs[3];
   if (ina) {
      real res[3], dx[3];
      colvarRmsdResidual(res, dx, g, (gref ? gref[g] : g), i, iarg, srange, satom, gatom, frot, fcen, sref, x, y, z, molec, TINKER_IMAGE_ARGS, gplace, mcref, mcsum, rlim, wrapflag);
      const real wd = gwt[g] * dinv;
      for (int b = 0; b < 3; ++b)
         gs[b] = wd * (r[b] * res[0] + r[3 + b] * res[1] + r[6 + b] * res[2]);
   } else {
      const real wt = gwt[g];
      for (int a = 0; a < 3; ++a)
         gs[a] = wt * (bm[3 * a] * sref[g][0] + bm[3 * a + 1] * sref[g][1] + bm[3 * a + 2] * sref[g][2] - t[a]);
   }

   if (g == g0) {
      val[i] = d;
      for (int a = 0; a < 3; ++a) {
         // sum of w x_a res_c, x the position of the atom from the anchor
         real xr[3];
         for (int c = 0; c < 3; ++c)
            xr[c] = cs[4 + 3 * c + a] + xc[a] * cs[1 + c];
         for (int b = 0; b < 3; ++b)
            w[i][3 * a + b] = (xr[0] * r[b] + xr[1] * r[3 + b] + xr[2] * r[6 + b]) * dinv;
      }
      if (fitted) {
         for (int a = 0; a < 3; ++a) {
            real ca[3];
            for (int c = 0; c < 3; ++c)
               ca[c] = toFloatGrad<real>(fsum[f][3 + 3 * a + c]);
            for (int b = 0; b < 3; ++b)
               w[i][3 * a + b] += ca[0] * bm[3 * b] + ca[1] * bm[3 * b + 1] + ca[2] * bm[3 * b + 2] - xc[a] * t[b];
         }
      }
   }

   q = d;
   gsx = gs[0], gsy = gs[1], gsz = gs[2];
   grad[g][0] = gsx;
   grad[g][1] = gsy;
   grad[g][2] = gsz;
}

/// \ingroup ff
/// Gradient slot \c g, by the type of its CV; returns q of the CV and dq/dx of
/// the slot. Only \c MORE compiles in the types other than DISTANCE and
/// POSITION.
#pragma acc routine seq
template <bool MORE>
SEQ_CUDA
void colvarSlot1(real& restrict q,
                 real& restrict gsx,
                 real& restrict gsy,
                 real& restrict gsz,
                 int g,
                 const int* restrict gcv,
                 const int* restrict type,
                 real* restrict val,
                 real (*restrict w)[9],
                 real (*restrict grad)[3],
                 const grad_prec (*restrict ssum)[3],
                 const int (*restrict iarg)[4],
                 const int (*restrict slot)[2],
                 const int (*restrict srange)[2],
                 const int* restrict satom,
                 const real* restrict sminv,
                 const real* restrict x,
                 const real* restrict y,
                 const real* restrict z,
                 const double* restrict mass,
                 const int* restrict molec,
                 TINKER_IMAGE_PARAMS,
                 const int* restrict gatom,
                 const grad_prec (*restrict fsum)[12],
                 const real (*restrict frot)[9],
                 const real (*restrict fcen)[3],
                 const real (*restrict feval)[4],
                 const real (*restrict fevec)[16],
                 const grad_prec (*restrict csum)[13],
                 const real (*restrict sref)[3],
                 const real* restrict gwt,
                 const int (*restrict gplace)[2],
                 const int* restrict mcref,
                 const grad_prec (*restrict mcsum)[3],
                 real rlim,
                 int* restrict wrapflag,
                 const int* restrict gref,
                 const real (*restrict cpoint)[3])
{
   const int i = gcv[g];
   q = 0, gsx = 0, gsy = 0, gsz = 0;
   if (type[i] == (int)ColvarType::DISTANCE)
      colvarDistanceSlot(q, gsx, gsy, gsz, g, i, val, w, grad, ssum, iarg, slot, srange, satom, sminv, x, y, z, mass, molec, TINKER_IMAGE_ARGS);
   if (type[i] == (int)ColvarType::POSITION)
      colvarPositionSlot(q, gsx, gsy, gsz, g, i, val, w, grad, ssum, iarg, slot, srange, satom, sminv, x, y, z, mass,
         cpoint, TINKER_IMAGE_ARGS);
   if CONSTEXPR (MORE) {
      if (type[i] == (int)ColvarType::RMSD)
         colvarRmsdSlot(q, gsx, gsy, gsz, g, i, val, w, grad, iarg, slot, srange, satom, gatom, fsum, frot, fcen, feval,
            fevec, csum, sref, gwt, x, y, z, molec, TINKER_IMAGE_ARGS, gplace, mcref, mcsum, rlim, wrapflag, gref);
      if (type[i] == (int)ColvarType::ANGLE or type[i] == (int)ColvarType::TORSION)
         colvarGeomSlot(q, gsx, gsy, gsz, g, i, type[i] == (int)ColvarType::TORSION, val, w, grad, ssum, iarg, slot,
            srange, satom, sminv, x, y, z, mass, molec, TINKER_IMAGE_ARGS);
   }
}

/// \ingroup ff
/// Angle \c d in radians wrapped into [-pi, pi).
#pragma acc routine seq
SEQ_ROUTINE
inline real colvarWrap(real d)
{
   const real twopi = 2 * pi;
   return d - twopi * REAL_FLOOR((d + pi) * (1 / twopi));
}

/// \ingroup ff
/// The RESTRAIN-CV restraint at q, from its row \c c of #Colvar::couple and the
/// sub-lambda g, g', g'' in \c lg, \c lg1, \c lg2: the energy \c e, dE/dq \c de,
/// dE/dL \c dedl, d2E/dL2 \c d2edl2 and d(dE/dL)/dq \c fdl; c[3] is the form,
/// a #ColvarCouple.
///
/// - CENTER: E = K (q - q0)^2 with q0 = qmin + g dq.
/// - ON and OFF (switched flat bottom): E = s K f(q) with s = g, or 1 - g, and
///   f = (q - qhi)^2 above qhi, (qlo - q)^2 below qlo, and 0 between them;
///   s = s0 + ds g with s0 and ds in c[4] and c[5].
/// - FIXED: the same f at s = 1 (s0 = 1, ds = 0), with no lambda derivatives;
///   qlo = qhi is a harmonic restraint about one point.
/// - WINDOW (moving flat bottom): E = K f(q) at full strength, with walls
///   qlo + g dlo and qhi + g dhi (dlo and dhi in c[4] and c[5]); a distance
///   dev past a wall moving by dw from lambda 0 to 1 gives
///   dE/dL = -2K dev dw g' and d2E/dL2 = 2K (g' dw)^2 - 2K dev dw g''.
///
/// Inside a flat bottom, and exactly on one of its walls, where d(dE/dL)/dq
/// jumps, every derivative but that of the switched strength is 0; a window
/// of zero width at both ends is the moving center and keeps its move on the
/// point. For a \c periodic CV (TORSION, radians) every deviation is wrapped
/// into [-pi, pi). A switched flat bottom takes qlo > qhi as the arc through
/// pi, as does a fixed one, and outside the walls the nearer wall around the
/// circle applies, as for RESTRAIN-TORSION in Tinker. The walls of a window are
/// kept as written, up to whole turns; its deviation is that from the middle
/// of the window, wrapped, past half its width, the same nearer wall.
#pragma acc routine seq
SEQ_ROUTINE
inline void colvarRestraint(real q,
                            const real* restrict c,
                            bool periodic,
                            real lg,
                            real lg1,
                            real lg2,
                            real& restrict e,
                            real& restrict de,
                            real& restrict dedl,
                            real& restrict d2edl2,
                            real& restrict fdl)
{
   const real k = c[0];
   if (c[3] == (int)ColvarCouple::CENTER) {
      const real dq = c[2];
      real dev = q - (c[1] + lg * dq); // q - q0
      if (periodic)
         dev = colvarWrap(dev);
      const real dq0 = lg1 * dq;             // dq0/dL
      e = k * dev * dev;
      de = 2 * k * dev;
      fdl = -2 * k * dq0;
      dedl = fdl * dev;
      d2edl2 = 2 * k * dq0 * dq0 - de * lg2 * dq;
   } else if (c[3] == (int)ColvarCouple::WINDOW) {
      // moving flat bottom at full strength: walls qlo + g dlo and qhi + g dhi,
      // with hi kept from falling an ulp below lo where the window closes
      const real lo = c[1] + lg * c[4], hi = REAL_MAX(lo, c[2] + lg * c[5]);
      real dev;
      if (periodic) {
         // the nearer wall around the circle: the deviation from the middle of
         // the window, wrapped, past half its width
         const real hw = (hi - lo) / 2;
         const real d = colvarWrap(q - (lo + hi) / 2);
         dev = (d > hw ? d - hw : (d < -hw ? d + hw : 0));
      } else {
         dev = (q > hi ? q - hi : (q < lo ? q - lo : 0)); // past a wall
      }
      // the move of the wall pressed on, none inside the window; a window of
      // zero width is the moving center, with its one move even on the point
      const bool point = (c[1] == c[2] and c[4] == c[5]);
      const real dw = (point or dev < 0 ? c[4] : (dev > 0 ? c[5] : 0));
      const real dw1 = lg1 * dw; // d(wall)/dL
      e = k * dev * dev;
      de = 2 * k * dev;
      fdl = -2 * k * dw1;
      dedl = fdl * dev;
      d2edl2 = 2 * k * dw1 * dw1 - de * lg2 * dw;
   } else {
      // ON, OFF and FIXED: the strength s = s0 + ds g from c[4] and c[5]
      const real s = c[4] + c[5] * lg;              // strength
      const real s1 = c[5] * lg1, s2 = c[5] * lg2; // ds/dL, d2s/dL2
      real dev;
      if (periodic) {
         // inside the arc from qlo to qhi, or else the nearer wall
         const bool inside = (c[1] <= c[2] ? (q >= c[1] and q <= c[2]) : (q >= c[1] or q <= c[2]));
         const real dlo = colvarWrap(q - c[1]), dhi = colvarWrap(q - c[2]);
         dev = (inside ? 0 : (REAL_ABS(dlo) < REAL_ABS(dhi) ? dlo : dhi));
      } else {
         dev = (q > c[2] ? q - c[2] : (q < c[1] ? q - c[1] : 0)); // past a wall
      }
      const real kf = k * dev * dev, kf1 = 2 * k * dev;
      e = s * kf;
      de = s * kf1;
      dedl = s1 * kf;
      d2edl2 = s2 * kf;
      fdl = s1 * kf1;
   }
}

/// \ingroup ff
/// The RESTRAIN-CV restraint of the CV of slot \c g (#colvarRestraint): the slot
/// adds the gradient of its atom and the derivative of dE/dL over it; the
/// first slot of the CV adds the energy, the virial from W, dE/dL, d2E/dL2
/// and the lambda derivative of the virial. Only \c MORE has periodic CVs.
#pragma acc routine seq
template <class Ver, bool MORE>
SEQ_CUDA
void colvarCouple(int g,
                  size_t offset,
                  real q,
                  real gsx,
                  real gsy,
                  real gsz,
                  const int* restrict gcv,
                  const int* restrict type,
                  const int (*restrict slot)[2],
                  const int* restrict gatom,
                  const real (*restrict couple)[6],
                  const real (*restrict w)[9],
                  real lg,
                  real lg1,
                  real lg2,
                  EnergyBuffer restrict eg,
                  VirialBuffer restrict vir_eg,
                  grad_prec* restrict degx,
                  grad_prec* restrict degy,
                  grad_prec* restrict degz,
                  EnergyBuffer restrict dl1,
                  EnergyBuffer restrict dl2,
                  VirialBuffer restrict dvirdl,
                  grad_prec* restrict dfdlx,
                  grad_prec* restrict dfdly,
                  grad_prec* restrict dfdlz)
{
   const int i = gcv[g];
   real e, de, dedl, d2edl2, fdl;
   const bool periodic = (MORE and type[i] == (int)ColvarType::TORSION);
   colvarRestraint(q, couple[i], periodic, lg, lg1, lg2, e, de, dedl, d2edl2, fdl);

   if CONSTEXPR (Ver::g) {
      const int ka = gatom[g];
      atomic_add(de * gsx, degx, ka);
      atomic_add(de * gsy, degy, ka);
      atomic_add(de * gsz, degz, ka);
      if CONSTEXPR (Ver::g_dlmda) {
         atomic_add(fdl * gsx, dfdlx, ka);
         atomic_add(fdl * gsy, dfdly, ka);
         atomic_add(fdl * gsz, dfdlz, ka);
      }
   }

   if (g != slot[i][0])
      return;
   if CONSTEXPR (Ver::e)
      atomic_add(e, eg, offset);
   if CONSTEXPR (Ver::v)
      atomic_add(de * w[i][0], de * w[i][3], de * w[i][6], de * w[i][4], de * w[i][7], de * w[i][8], vir_eg, offset);
   if CONSTEXPR (Ver::e_dlmda1)
      atomic_add(dedl, dl1, offset);
   if CONSTEXPR (Ver::e_dlmda2)
      atomic_add(d2edl2, dl2, offset);
   if CONSTEXPR (Ver::v_dlmda)
      atomic_add(fdl * w[i][0], fdl * w[i][3], fdl * w[i][6], fdl * w[i][4], fdl * w[i][7], fdl * w[i][8], dvirdl, offset);
}
}
