#pragma once
#include "ff/prolate.h"
#include "math/libfunc.h"
#include "seq/seq.h"

#ifdef __CUDACC__
namespace tinker {
/// \addtogroup pme
/// \{
extern __constant__ Prolate prolate_dev;
extern __constant__ ProlateDisp prolate_disp_dev;

/// \brief The value of a polynomial with the coefficients \c coef at \c v.
template <int NCOEF>
__device__
inline real prolate_poly(const real* coef, real v)
{
   real sum = coef[NCOEF - 1];
   #pragma unroll
   for (int i = NCOEF - 2; i >= 0; --i)
      sum = coef[i] + v * sum;
   return sum;
}

/// \brief The variable of the polynomials in real space.
__device__
inline real prolate_var(real r2)
{
   return 2 * (r2 * prolate_dev.rc2inv) - 1;
}

/// \brief The terms of damp_ewald() with the prolate split, \f$ (2j-1)!!/r^{2j+1} - L_j \f$, or, with
/// \c LESS_COULOMB, those of damp_ewald_less_coulomb(), \f$ -L_j \f$. Past the cutoff, where the polynomials end,
/// \f$ L_j \f$ is the Coulomb term itself.
template <int order, bool LESS_COULOMB>
__device__
inline void damp_prolate(real* restrict bn, real r, real rinv, real rr2)
{
   static_assert(order <= 6, "");
   const real v = prolate_var(r * r);
   real rr = rinv;
   if (v > 1) {
      #pragma unroll
      for (int j = 0; j < order; ++j) {
         bn[j] = LESS_COULOMB ? -rr : 0;
         rr *= (2 * j + 1) * rr2;
      }
      return;
   }
   #pragma unroll
   for (int j = 0; j < order; ++j) {
      const real pot = prolate_poly<Prolate::NPOT>(prolate_dev.pot[j], v);
      if CONSTEXPR (LESS_COULOMB) {
         bn[j] = -pot;
      } else {
         bn[j] = rr - pot;
         rr *= (2 * j + 1) * rr2;
      }
   }
}

/// \brief The part \f$ 1-rL_0 \f$ of a Coulomb energy that is left in real space, and \c dens, \f$ d(rL_0)/dr \f$.
__device__
inline real prolate_screen(real r, real& restrict dens)
{
   const real r2 = r * r;
   const real v = prolate_var(r2);
   const real pot = prolate_poly<Prolate::NPOT>(prolate_dev.pot[0], v);
   dens = pot - r2 * prolate_poly<Prolate::NPOT>(prolate_dev.pot[1], v);
   return 1 - r * pot;
}

/// \brief The influence function at the squared length \c hsq of a wave vector, without \f$ 1/h^2 \f$, and \c term,
/// \f$ d\ln\chi/d\ln h^2 \f$, for the virial.
/// \return  Whether the wave vector is within the reach of the function.
__device__
inline bool prolate_chi(real hsq, real& restrict chi, real& restrict term)
{
   const real h2 = hsq * prolate_dev.h2cutinv;
   chi = 0;
   term = 0;
   if (h2 >= (real)0.9999)
      return false;
   const real v = 2 * h2 - 1;
   chi = prolate_poly<Prolate::NCHI>(prolate_dev.chi, v);
   // It changes sign near the end. Only the product of the two matters there.
   if (chi == 0)
      chi = (real)1e-20;
   term = 2 * h2 * prolate_poly<Prolate::NCHI>(prolate_dev.dchi, v) * REAL_RECIP(chi);
   return true;
}

/// \brief prolate_chi() of the split in use, with \c pterm the ewaldRecipFactor() of the Gaussian.
__device__
inline bool ewald_chi(real hsq, real pterm, real& restrict chi, real& restrict term)
{
   if (prolate_dev.use)
      return prolate_chi(hsq, chi, term);
   term = -pterm * hsq;
   const bool inside = term > -50;
   chi = inside ? REAL_EXP(term) : 0;
   return inside;
}

/// \brief The part \f$ -L \f$ that is left of a full dispersion pair in real space, without \f$ 1/r^6 \f$, and its
/// distance derivative \c dg. Past the cutoff, where the polynomials end, L is \f$ 1/r^6 \f$ itself.
template <bool DO_G>
__device__
inline void prolate_dsp(real r, real rr1, real rr6, real& restrict g, real& restrict dg)
{
   const real v = 2 * (r * r * prolate_disp_dev.rc2inv) - 1;
   if (v > 1) {
      g = -rr6;
      if CONSTEXPR (DO_G)
         dg = 6 * rr6 * rr1;
      return;
   }
   // Rounding must not cancel a pair just inside of the cutoff, which would go uncounted.
   constexpr real most = sizeof(real) == sizeof(float) ? 1 - 1.0e-6 : 1 - 1.0e-14;
   g = -REAL_MIN(prolate_poly<ProlateDisp::NPOT>(prolate_disp_dev.pot, v), most * rr6);
   if CONSTEXPR (DO_G)
      dg = -r * prolate_poly<ProlateDisp::NPOT>(prolate_disp_dev.dpot, v);
}

/// \brief The influence function \c chi of dispersion at the length \c h of a wave vector and its factor \c vx of the
/// virial, as in dspChi().
/// \return  Whether the wave vector is within the reach of the function.
__device__
inline bool prolate_dspchi(real h, real& restrict chi, real& restrict vx)
{
   const real v = 2 * (h * prolate_disp_dev.hcutinv) - 1;
   if (v >= (real)0.9999)
      return false;
   chi = prolate_poly<ProlateDisp::NCHI>(prolate_disp_dev.chi, v);
   vx = prolate_poly<ProlateDisp::NCHI>(prolate_disp_dev.dchi, v);
   return true;
}
/// \}
}
#endif
