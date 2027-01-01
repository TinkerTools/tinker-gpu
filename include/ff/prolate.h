#pragma once
#include "ff/pme.h"
#include "ff/precision.h"
#include "tool/rcman.h"

namespace tinker {
/// \addtogroup pme
/// \{

/// \brief Ewald summation with prolate spheroidal wave functions (EWALD-SPLIT PROLATE), after the ESP method.
///
/// The density that splits the Coulomb potential is zero beyond the cutoff, where a Gaussian must be cut off, and has
/// next to no Fourier components beyond the ones of the grid; the window that spreads a site over the grid is made the
/// same way. So the same accuracy takes a shorter cutoff and a coarser grid.
///
/// With \f$ \psi \f$ the split density on [-1,1], \f$ L_0(r) = \Phi(r/r_c)/r \f$ is the potential that the grid has,
/// and \f$ L_j = (-\frac{1}{r}\frac{d}{dr})^j L_0 \f$ are its derivatives. All are entire functions of \f$ r^2 \f$ and
/// are evaluated as polynomials, as are the influence function, in the square of the wave vector, and the window.
struct Prolate
{
   static constexpr int NPOT = sizeof(real) == 4 ? 12 : 16; ///< Number of coefficients of \f$ L_j \f$.
   static constexpr int NCHI = 22;                          ///< Number of coefficients of the influence function.

   int use;           ///< Whether the split is in use.
   real rc2inv;       ///< Inverse square of the cutoff.
   real h2cutinv;     ///< The influence function is 0 from the inverse of this squared length of the wave vector.
   real pot[6][NPOT]; ///< \f$ L_j \f$ in powers of \f$ 2r^2/r_c^2-1 \f$.
   real chi[NCHI];    ///< The influence function in powers of \f$ 2h^2/h_c^2-1 \f$.
   real dchi[NCHI];   ///< The derivative of the influence function.
};

/// \brief The prolate split of Ewald dispersion.
///
/// With \f$ S(x) = \int_x^1 t^5 \psi dt / \int_0^1 t^5 \psi dt \f$, the real space has the fraction \f$ S(r/r_c) \f$ of
/// \f$ 1/r^6 \f$, none of it beyond the cutoff, and the grid has the rest, \f$ L(r) = (1-S(r/r_c))/r^6 \f$, an entire
/// function of \f$ r^2 \f$. The transform of \f$ L \f$ is \f$ \pi^2 k^3/12 \f$ and an even power series in the wave
/// number k. The sites are spread by B-splines.
struct ProlateDisp
{
   static constexpr int NPOT = Prolate::NPOT;               ///< Number of coefficients of L.
   static constexpr int NCHI = sizeof(real) == 4 ? 24 : 28; ///< Number of coefficients of the influence function.

   int use;         ///< Whether the split is in use.
   real rc2inv;     ///< Inverse square of the cutoff.
   real hcutinv;    ///< The influence function is 0 from the inverse of this length of the wave vector.
   real pot[NPOT];  ///< L in powers of \f$ 2r^2/r_c^2-1 \f$.
   real dpot[NPOT]; ///< \f$ \frac{1}{r}\frac{dL}{dr} \f$.
   real chi[NCHI];  ///< The influence function of dspInfluence() in powers of \f$ 2h/h_c-1 \f$.
   real dchi[NCHI]; ///< Its factor of the virial.
};

/// \brief The windows that spread a site over the grid: the B-splines, and the prolate one in use.
///
/// They have derivative l (0 to 3) at grid point k of the first half of the stencil, the middle one included, in powers
/// of 2w-1 for a site that is a fraction w past a grid point.
struct MeshWindow
{
   static constexpr int MINORDER = 4;
   static constexpr int MAXORDER = 8;
   static constexpr int NWIN = sizeof(real) == 4 ? 9 : 12; ///< Number of coefficients of the prolate window.

   real spline[MAXORDER - MINORDER + 1][4][MAXORDER / 2][MAXORDER]; ///< By order-MINORDER, l, and k.
   real prolate[4][MAXORDER / 2][NWIN];                             ///< By l and k.
};

/// \brief Whether the Ewald sums of the charges and multipoles use the prolate split.
bool useProlate();

/// \brief Whether that of dispersion does.
bool useProlateDisp();

/// \brief Reads EWALD-SPLIT and decides on the split.
///
/// The prolate one, the default, sets the cutoff, the grid, and the points of the window that the key file does not
/// set. Where it is not supported, or cannot meet the settings, the Gaussian takes its place, unless the key file asks
/// for it. Also sets up the coefficients of the split and of the windows.
void prolateData(RcOp);

/// \brief The squares of the discrete Fourier transform of the window on \c nfft grid points, for pmeConv().
void prolateModuli(int nfft, double* bsmod);

/// \brief The self terms of the grid in the current box, averaged over the positions of a site between grid points. The
/// ones of the exact split would leave several kcal/mol that change with the volume. The virial leaves out the change of
/// these terms with the box, as it does the error of the B-splines with the Gaussian.
const EwaldSelf& prolateSelf();

/// \brief What the reciprocal space of dispersion has besides the wave vectors other than zero: the self energy of a site
/// per squared C6, and the energy of the zero wave vector, times the volume, per squared sum of C6, which is subtracted.
struct EwaldDispSelf
{
   double self, zero;
};

/// \brief EwaldDispSelf of the split in use; \c aewald is the coefficient of the Gaussian.
EwaldDispSelf ewaldDispSelf(double aewald);

/// \brief Whether an axis of \c nfft grid points can be divided into bricks for a window of \c bsorder points: at least
/// two, each with bsorder-1 to bsorder+1 points.
inline bool meshFits(int nfft, int bsorder)
{
   const int nbrick = (nfft + bsorder) / (bsorder + 1);
   return nbrick >= 2 and nfft / nbrick >= bsorder - 1;
}
/// \}
}
