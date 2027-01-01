#pragma once
#include "math/const.h"
#include "math/libfunc.h"
#include "seq/prolate.h"
#include "seq/seq.h"

namespace tinker {
// pgamma is the pair Thole value thlval[jpolar[i]][jpolar[k]], which already
// carries the combining rule and any POLPAIR override (Tinker fc78e50b).
// A pair with no damping width (pdi * pdk == 0) or no Thole value (pgamma == 0)
// is undamped, as in dampthole (damping.f). A Thole value of 0 is Tinker's way
// of specifying no damping; it is not the a -> 0 limit, which damps fully.

// ufield, PCG
SEQ_ROUTINE
inline void dmpthole2_a(real r, real pgamma, real pdi, real pdk, real& restrict scale3, real& restrict scale5)
{
   real damp = pdi * pdk;
   real ratio = r * REAL_RECIP(damp);
   damp = (damp == 0 or pgamma == 0 ? ((real)-1.0e16) : -pgamma * ratio * ratio * ratio);
   real expdamp = REAL_EXP(damp);
   scale3 = 1 - expdamp;
   scale5 = 1 - expdamp * (1 - damp);
}

// dfield
SEQ_ROUTINE
inline void dmpthole3_a(real r, real pgamma, real pdi, real pdk, real& restrict scale3, real& restrict scale5, real& restrict scale7)
{
   real damp = pdi * pdk;
   real ratio = r * REAL_RECIP(damp);
   damp = (damp == 0 or pgamma == 0 ? ((real)-1.0e16) : -pgamma * ratio * ratio * ratio);
   real expdamp = REAL_EXP(damp);
   scale3 = 1 - expdamp;
   scale5 = 1 - expdamp * (1 - damp);
   scale7 = 1 - expdamp * (1 - damp + (real)0.6 * damp * damp);
}

/// 1 minus the damping factors, and rc3, rc5, rc7, whose products with a component of the separation are the slopes of
/// the factors.
SEQ_ROUTINE
inline void dmpthole3r_a(real r, real rr2, real pgamma, real pdi, real pdk, real& restrict ex3, real& restrict ex5,
   real& restrict ex7, real& restrict rc3, real& restrict rc5, real& restrict rc7)
{
   real damp = pdi * pdk;
   real ratio = r * REAL_RECIP(damp);
   damp = (damp == 0 or pgamma == 0 ? ((real)1.0e16) : pgamma * ratio * ratio * ratio);
   ex3 = REAL_EXP(-damp);
   ex5 = ex3 * (1 + damp);
   ex7 = ex3 * (1 + damp + (real)0.6 * damp * damp);
   rc3 = 3 * damp * ex3 * rr2;
   rc5 = rc3 * damp;
   rc7 = rc5 * ((real)-0.2 + (real)0.6 * damp);
}

SEQ_ROUTINE
inline void dmpthole3g_a(real r,
                         real rr2,
                         real xr,
                         real yr,
                         real zr,
                         real pgamma,
                         real pdi,
                         real pdk,
                         real& restrict scale31,
                         real& restrict scale51,
                         real& restrict scale71,
                         real& restrict rc31,
                         real& restrict rc32,
                         real& restrict rc33,
                         real& restrict rc51,
                         real& restrict rc52,
                         real& restrict rc53,
                         real& restrict rc71,
                         real& restrict rc72,
                         real& restrict rc73)
{
   real rc3, rc5, rc7;
   dmpthole3r_a(r, rr2, pgamma, pdi, pdk, scale31, scale51, scale71, rc3, rc5, rc7);
   rc31 = xr * rc3;
   rc32 = yr * rc3;
   rc33 = zr * rc3;
   rc51 = xr * rc5;
   rc52 = yr * rc5;
   rc53 = zr * rc5;
   rc71 = xr * rc7;
   rc72 = yr * rc7;
   rc73 = zr * rc7;
}

SEQ_ROUTINE
inline void dmpthole4_a(real r, real pgamma, real pdi, real pdk, real& restrict ex3, real& restrict ex5, real& restrict ex7, real& restrict ex9)
{
   real damp = pdi * pdk;
   // Undamped. The 1e16 stand-in used elsewhere would overflow ex9 in single
   // precision and give 0 * inf.
   if (damp == 0 or pgamma == 0) {
      ex3 = 0;
      ex5 = 0;
      ex7 = 0;
      ex9 = 0;
      return;
   }
   real ratio = r * REAL_RECIP(damp);
   damp = pgamma * ratio * ratio * ratio;
   ex3 = REAL_EXP(-damp);
   ex5 = ex3 * (1 + damp);
   ex7 = ex3 * (1 + damp + (real)0.6 * damp * damp);
   constexpr real coef1 = ((real)18) / ((real)35);
   constexpr real coef2 = ((real)9) / ((real)35);
   ex9 = ex3 * (1 + damp * (1 + damp * (coef1 + coef2 * damp)));
}

#pragma acc routine seq
template <int order>
SEQ_CUDA
inline void damp_ewald(real* restrict bn, real r, real rinv, real rr2, real aewald)
{
#ifdef __CUDACC__
   if (prolate_dev.use) {
      damp_prolate<order, false>(bn, r, rinv, rr2);
      return;
   }
#endif
   real ralpha = aewald * r;
   bn[0] = REAL_ERFC(ralpha) * rinv;
   real alsq2 = 2 * aewald * aewald;
   real alsq2n = REAL_RECIP(sqrtpi * aewald);
   real exp2a = REAL_EXP(-ralpha * ralpha);
   #pragma unroll
   for (int j = 1; j < order; ++j) {
      alsq2n *= alsq2;
      bn[j] = ((j + j - 1) * bn[j - 1] + alsq2n * exp2a) * rr2;
   }
}

/// The terms of damp_ewald() less the plain Coulomb ones, \f$ (2j-1)!!/r^{2j+1} \f$: what is left of an excluded pair,
/// since the mesh has it in full. At short distances the two nearly cancel, so the difference comes from the Boys
/// functions, \f$ -(2\alpha/\sqrt{\pi}) (2\alpha^2)^j F_j(\alpha^2 r^2) \f$. The first is -erf/r itself: rounded, the
/// constant of the others would put the charge energies of all pairs off to the same side.
#pragma acc routine seq
template <int order>
SEQ_CUDA
inline void damp_ewald_less_coulomb(real* restrict bn, real r, real rinv, real rr2, real aewald)
{
#ifdef __CUDACC__
   if (prolate_dev.use) {
      damp_prolate<order, true>(bn, r, rinv, rr2);
      return;
   }
#endif
   const real x = (aewald * r) * (aewald * r);
   if (x < 1) {
      constexpr int nterm = sizeof(real) == sizeof(float) ? 8 : 16;
      const real exp2a = REAL_EXP(-x);
      // the highest from its series, whose terms have one sign, and the others from it
      real term = REAL_RECIP((real)(2 * order - 1)), sum = term;
      #pragma unroll
      for (int k = 1; k < nterm; ++k) {
         term *= 2 * x * REAL_RECIP((real)(2 * (order + k) - 1));
         sum += term;
      }
      bn[order - 1] = exp2a * sum;
      #pragma unroll
      for (int j = order - 2; j >= 0; --j)
         bn[j] = (2 * x * bn[j + 1] + exp2a) * REAL_RECIP((real)(2 * j + 1));
      real c = -2 * aewald * REAL_RECIP(sqrtpi);
      #pragma unroll
      for (int j = 0; j < order; ++j) {
         bn[j] *= c;
         c *= 2 * aewald * aewald;
      }
   } else {
      damp_ewald<order>(bn, r, rinv, rr2, aewald);
      real rr = rinv;
      #pragma unroll
      for (int j = 0; j < order; ++j) {
         bn[j] -= rr;
         rr *= (2 * j + 1) * rr2;
      }
   }
   bn[0] = -REAL_ERF(aewald * r) * rinv;
}

/// The Ewald real space term less the plain Coulomb one. It is not scaled, so a scaled pair is this at full strength
/// and a scaled NON_EWALD one, with nothing large to cancel.
struct EWALD_LESS_COULOMB
{};

/// damp_ewald(), or damp_ewald_less_coulomb() for a scaled pair.
/// \return How much of the plain Coulomb terms rr is in the bn, 1 or 0. A term at the scale s is bn - (this - s) rr,
/// with nothing large to cancel in a scaled pair.
#pragma acc routine seq
template <int order>
SEQ_CUDA
inline real damp_ewald_pair(real* restrict bn, real r, real rinv, real rr2, real aewald, bool scaled)
{
   if (scaled) {
      damp_ewald_less_coulomb<order>(bn, r, rinv, rr2, aewald);
      return 0;
   }
   damp_ewald<order>(bn, r, rinv, rr2, aewald);
   return 1;
}

#ifdef __CUDACC__
/// Whether the loop over the scaled pairs takes one with the squared distance \c r2. The mesh has them at full strength
/// however long they are, and two atoms of a polarization group may be farther apart than the short cutoff of the
/// prolate split, as at the ends of a tryptophan side chain. Past the cutoff, damp_prolate() has the plain Coulomb terms
/// that take them out of the mesh. The Gaussian split leaves them in there, as Tinker does.
template <class ETYP>
__device__
inline bool scaledPairWithin(real r2, real off)
{
   if CONSTEXPR (eq<ETYP, EWALD>())
      if (prolate_dev.use)
         return true;
   if CONSTEXPR (eq<ETYP, DEWALD>())
      if (prolate_disp_dev.use)
         return true;
   return r2 <= off * off;
}
#endif
}
