#pragma once
#include "math/libfunc.h"
#include "seq/seq.h"

namespace tinker {
/// \ingroup ff
/// The 4x4 symmetric matrix N(C) of the quaternion fit (Horn 1987), from the
/// correlation `C[3*a+b]` = sum of w x_a y_b of the centered coordinates x
/// and their centered reference y. The eigenvector of the largest eigenvalue
/// of N is the quaternion of the rotation R that best takes x onto y.
#pragma acc routine seq
SEQ_ROUTINE
inline void colvarHorn(real* restrict n, const real* restrict c)
{
   const real xx = c[0], xy = c[1], xz = c[2];
   const real yx = c[3], yy = c[4], yz = c[5];
   const real zx = c[6], zy = c[7], zz = c[8];
   n[0] = xx + yy + zz, n[1] = yz - zy, n[2] = zx - xz, n[3] = xy - yx;
   n[5] = xx - yy - zz, n[6] = xy + yx, n[7] = zx + xz;
   n[10] = -xx + yy - zz, n[11] = yz + zy;
   n[15] = -xx - yy + zz;
   n[4] = n[1], n[8] = n[2], n[12] = n[3];
   n[9] = n[6], n[13] = n[7], n[14] = n[11];
}

/// \ingroup ff
/// Eigenvalues and eigenvectors of the symmetric 4x4 matrix \c a (overwritten)
/// by cyclic Jacobi rotations: \c ev in descending order, and eigenvector k in
/// `evec[4*k]` to `evec[4*k+3]`.
#pragma acc routine seq
SEQ_ROUTINE
inline void colvarJacobi4(real* restrict a, real* restrict ev, real* restrict evec)
{
   real v[16];
   for (int i = 0; i < 16; ++i)
      v[i] = (i % 5 == 0 ? 1 : 0);
   // an off-diagonal element a_pq shifts the eigenvalues by about
   // a_pq^2 / (a_pp - a_qq), so one this small next to its diagonal pair moves
   // them by less than the precision
   const real tol = (sizeof(real) == 4 ? (real)1.0e-8 : (real)1.0e-13);
   for (int sweep = 0; sweep < 12; ++sweep) {
      bool rotated = false;
      for (int p = 0; p < 3; ++p) {
         for (int q = p + 1; q < 4; ++q) {
            const real apq = a[4 * p + q];
            const real app = a[5 * p], aqq = a[5 * q];
            if (REAL_ABS(apq) <= tol * (REAL_ABS(app) + REAL_ABS(aqq))) {
               a[4 * p + q] = 0, a[4 * q + p] = 0;
               continue;
            }
            rotated = true;
            const real theta = (aqq - app) / (2 * apq);
            const real at = REAL_ABS(theta);
            real t = (at > (real)1.0e7 ? (real)0.5 / at : 1 / (at + REAL_SQRT(theta * theta + 1)));
            if (theta < 0)
               t = -t;
            const real c = 1 / REAL_SQRT(t * t + 1), s = t * c;
            for (int k = 0; k < 4; ++k) {
               const real akp = a[4 * k + p], akq = a[4 * k + q];
               a[4 * k + p] = c * akp - s * akq;
               a[4 * k + q] = s * akp + c * akq;
            }
            for (int k = 0; k < 4; ++k) {
               const real apk = a[4 * p + k], aqk = a[4 * q + k];
               a[4 * p + k] = c * apk - s * aqk;
               a[4 * q + k] = s * apk + c * aqk;
            }
            for (int k = 0; k < 4; ++k) {
               const real vkp = v[4 * k + p], vkq = v[4 * k + q];
               v[4 * k + p] = c * vkp - s * vkq;
               v[4 * k + q] = s * vkp + c * vkq;
            }
         }
      }
      if (not rotated)
         break;
   }

   // sort by eigenvalue, largest first; column j of v is the vector of a[5j]
   int order[4] = {0, 1, 2, 3};
   for (int i = 1; i < 4; ++i)
      for (int j = i; j > 0 and a[5 * order[j]] > a[5 * order[j - 1]]; --j) {
         const int o = order[j];
         order[j] = order[j - 1];
         order[j - 1] = o;
      }
   for (int k = 0; k < 4; ++k) {
      const int j = order[k];
      ev[k] = a[5 * j];
      for (int i = 0; i < 4; ++i)
         evec[4 * k + i] = v[4 * i + j];
   }
}

/// \ingroup ff
/// Rotation matrix `R[3*a+b]` of the unit quaternion \c q.
#pragma acc routine seq
SEQ_ROUTINE
inline void colvarQuatRot(real* restrict r, const real* restrict q)
{
   const real a = q[0], b = q[1], c = q[2], d = q[3];
   r[0] = a * a + b * b - c * c - d * d, r[1] = 2 * (b * c - a * d), r[2] = 2 * (b * d + a * c);
   r[3] = 2 * (b * c + a * d), r[4] = a * a - b * b + c * c - d * d, r[5] = 2 * (c * d - a * b);
   r[6] = 2 * (b * d - a * c), r[7] = 2 * (c * d + a * b), r[8] = a * a - b * b - c * c + d * d;
}

/// \ingroup ff
/// Reverse-mode derivative through the quaternion fit: given `G[3*a+b]` =
/// dq/dR_ab of a CV that sees the fit only through R, the eigenvalues \c ev
/// and eigenvectors \c evec of N (#colvarJacobi4), returns `B[3*a+b]` = dq/dC_ab.
/// The first-order change of the top eigenvector is
/// dq = sum over k > 0 of e_k (e_k . dN q) / (ev_0 - ev_k), so dq/dN_ij = v_i q_j
/// with v = sum over k > 0 of e_k (e_k . g) / (ev_0 - ev_k), g = dCV/dq; B then
/// follows from the linear map N(C) of #colvarHorn. An eigenvalue within 1e-6
/// (1e-12 in double) of the largest, relative to it, adds nothing: two
/// rotations that fit about equally well have no usable derivative, and the
/// division would only amplify the round-off.
#pragma acc routine seq
SEQ_ROUTINE
inline void colvarFitAdjoint(real* restrict bm, const real* restrict gm, const real* restrict ev,
   const real* restrict evec)
{
   const real a = evec[0], b = evec[1], c = evec[2], d = evec[3];
   // g = sum over ab of G_ab dR_ab/dq
   real g[4];
   g[0] = 2 * (gm[0] * a - gm[1] * d + gm[2] * c + gm[3] * d + gm[4] * a - gm[5] * b - gm[6] * c + gm[7] * b + gm[8] * a);
   g[1] = 2 * (gm[0] * b + gm[1] * c + gm[2] * d + gm[3] * c - gm[4] * b - gm[5] * a + gm[6] * d + gm[7] * a - gm[8] * b);
   g[2] = 2 * (-gm[0] * c + gm[1] * b + gm[2] * a + gm[3] * b + gm[4] * c + gm[5] * d - gm[6] * a + gm[7] * d - gm[8] * c);
   g[3] = 2 * (-gm[0] * d - gm[1] * a + gm[2] * b + gm[3] * a - gm[4] * d + gm[5] * c + gm[6] * b + gm[7] * c + gm[8] * d);

   const real gapmin = (sizeof(real) == 4 ? (real)1.0e-6 : (real)1.0e-12) * REAL_ABS(ev[0]);
   real v[4] = {0, 0, 0, 0};
   for (int k = 1; k < 4; ++k) {
      const real gap = ev[0] - ev[k];
      if (gap > gapmin) {
         const real* e = &evec[4 * k];
         const real f = (e[0] * g[0] + e[1] * g[1] + e[2] * g[2] + e[3] * g[3]) / gap;
         for (int i = 0; i < 4; ++i)
            v[i] += f * e[i];
      }
   }

   // P = v q^T, then B_ab = sum over ij of P_ij dN_ij/dC_ab
   real p[16];
   for (int i = 0; i < 4; ++i)
      for (int j = 0; j < 4; ++j)
         p[4 * i + j] = v[i] * evec[j];
   const real s01 = p[1] + p[4], s02 = p[2] + p[8], s03 = p[3] + p[12];
   const real s12 = p[6] + p[9], s13 = p[7] + p[13], s23 = p[11] + p[14];
   bm[0] = p[0] + p[5] - p[10] - p[15];
   bm[4] = p[0] - p[5] + p[10] - p[15];
   bm[8] = p[0] - p[5] - p[10] + p[15];
   bm[5] = s01 + s23, bm[7] = -s01 + s23;
   bm[6] = s02 + s13, bm[2] = -s02 + s13;
   bm[1] = s03 + s12, bm[3] = -s03 + s12;
}
}
