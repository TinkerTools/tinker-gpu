#pragma once
#include "ff/dlmda.h"
#include "ff/elec.h"
#include "ff/energybuffer.h"
#include "ff/switch.h"
#include "math/realn.h"
#include "seq/seq.h"
#include "tool/fft.h"
#include "tool/genunit.h"
#include "tool/rcman.h"
#include <cmath>
#include <type_traits>

namespace tinker {
/// \ingroup pme
/// \brief Particle mesh ewald girds and parameters.
///
/// \code{.f}
/// !! In Tinker:
/// allocate (qfac(nfft1,nfft2,nfft3))
/// allocate (bsmod1(nfft1))
/// allocate (bsmod2(nfft2))
/// allocate (bsmod3(nfft3))
/// allocate (qgrid(2,nfft1,nfft2,nfft3))
/// \endcode
struct PME
{
   real aewald;
   int nfft1, nfft2, nfft3;
   int bsorder;  ///< Points of the window along each axis.
   bool prolate; ///< Whether the window is the prolate one, not a B-spline.
   real *bsmod1, *bsmod2, *bsmod3;
   real* qgrid;
   bool unique = false; ///< Whether the grid is kept from every other request.

   struct Params
   {
      real aewald;
      int nfft1, nfft2, nfft3, bsorder;
      bool prolate;
      bool operator==(const Params& st) const;
      Params(real a, int n1, int n2, int n3, int o, bool pro = false);
   };
   void setParams(const Params& p);
   PME::Params getParams() const;
   bool operator==(const Params& p) const;

   ~PME();
};

/// \ingroup pme
using PMEUnit = GenericUnit<PME, GenericUnitVersion::ENABLE_ON_DEVICE>;

/// \ingroup pme
/// \brief The cutoff of the pairs of an electrostatic term, and their Ewald coefficient, which is 0 unless \c ETYP is
/// #EWALD.
template <class ETYP>
struct RealSpace
{
   real off, aewald;

   RealSpace(PMEUnit u)
   {
      constexpr bool ewald = std::is_same<ETYP, EWALD>::value;
      off = switchOff(ewald ? Switch::EWALD : Switch::MPOLE);
      aewald = ewald ? u->aewald : 0;
   }
};

/// \ingroup pme
/// \brief The factor of the Ewald self energy, \f$ -f\alpha/\sqrt{\pi} \f$. Every atom takes it, so its rounding error
/// adds up over them: it is found in double precision and rounded once.
SEQ_ROUTINE
inline real ewaldSelfFactor(real f, real aewald)
{
   return (real)(-0.5 * M_2_SQRTPI * (double)f * (double)aewald);
}

/// \ingroup pme
/// \brief The factor of the squared wave vectors in the Ewald convolution, \f$ (\pi/\alpha)^2 \f$, rounded once as
/// ewaldSelfFactor() is.
inline real ewaldRecipFactor(real aewald)
{
   const double p = M_PI / (double)aewald;
   return (real)(p * p);
}

/// \ingroup pme
/// \brief The interaction of a site with its own density in reciprocal space, per squared charge, squared dipole and
/// squared quadrupole: \f$ S_0, S_1, S_2 \f$ of the energy \f$ -\frac{f}{2}(S_0 q^2 + S_1 \mu^2 + 2 S_2 Q^2) \f$.
struct EwaldSelf
{
   double s0, s1, s2;
};

/// \ingroup pme
/// \brief The self terms of the split in use: of the Gaussian with the coefficient \c aewald, or prolateSelf().
EwaldSelf ewaldSelf(real aewald);

/// \ingroup pme
/// \brief The factors of the squared moments in the self energy of a site, for empoleSelfEnergyAtomI().
real3 empoleSelfFactors(real f, real aewald);
}

namespace tinker {
/// \ingroup pme
void pmeData(RcOp);
/// \ingroup pme
/// \note This function must be called after pmeData has been called because
/// it needs to know the number of pme objects created.
void fftData(RcOp);
/// \ingroup pme
void fftfront(PMEUnit);
/// \ingroup pme
void fftback(PMEUnit);
/// \ingroup pme
/// In-place real-to-complex FFT of the grid of gridCuind of one set or gridPchgOneSet,
/// or of \c grid, another real grid of the unit's padded layout. The plan is
/// made on the unit's own grid, so \c grid must share its alignment: FFTW runs
/// a plan on a new array only at the planned alignment, which a start on a
/// whole 128-byte line keeps.
void fftfrontOneSet(PMEUnit, real* grid = nullptr);
/// \ingroup pme
/// In-place complex-to-real FFT of the half spectrum of fftfrontOneSet.
void fftbackOneSet(PMEUnit, real* grid = nullptr);
/// \ingroup pme
/// fftfrontOneSet of the \c nset real grids from \c grids, \c stride reals
/// apart, a whole number of 128-byte lines, in one batch where the backend
/// can.
void fftfrontOneSet(PMEUnit, real* grids, int nset, int stride);
/// \ingroup pme
/// fftbackOneSet of the \c nset half spectra of fftfrontOneSet(PMEUnit, real*,
/// int, int).
void fftbackOneSet(PMEUnit, real* grids, int nset, int stride);
}

namespace tinker {
/// \ingroup pme
/// \{
/// (OpenACC and host only; CUDA spreads the charges with gridPchgOneSet.)
void gridPchg(PMEUnit, real* pchg);
/// Spreads the partial charges into the grid as a real grid for
/// fftfrontOneSet (CUDA only), or into \c grid, another real grid of the
/// unit's padded layout.
void gridPchgOneSet(PMEUnit, real* pchg, real* grid = nullptr);
/// Spreads the C6 of each site into the complex grid of the plain dispersion
/// sum (pmestuf.f:grid_disp). (OpenACC and host only; CUDA takes one slot.)
void gridDisp(PMEUnit, real* csix);
/// Spreads the C6 of each site into the real grid of its slot (edisp.f:dspslot),
/// in the padded layout of fftfrontOneSet; the grid of slot s starts \c s*stride
/// reals into \c grids, and \c offset[i] is where that of site i does, or -1 to
/// leave it out. With \c offset null all sites are in the one slot (CUDA only).
void gridDispSlots(PMEUnit, real* csix, const int* offset, int nslot, int stride, real* grids);
void gridMpole(PMEUnit, real (*fmp)[10]);
/// Spreads the Cartesian dipoles \c cind and \c cinp into the real and imaginary
/// parts of the grid, or, with \c cinp null, the one induced-dipole set of HIPPO
/// and AMOEBA+ into the real grid for fftfrontOneSet. Without CUDA their
/// fractional ones are left in fuind and fuinp; with it, uindPotential() takes its
/// place, and only a test calls it.
void gridCuind(PMEUnit, const real (*cind)[3], const real (*cinp)[3]);

void pmeConv(PMEUnit);                 // update grid
void pmeConv(PMEUnit, VirialBuffer v); // update grid and accumulate vterm
void pmeConv(PMEUnit, EnergyBuffer e); // update grid and accumulate eterm
void pmeConv(PMEUnit, EnergyBuffer e, VirialBuffer v);
void pmeConvDlmda(PMEUnit, PMEUnit, VirialBuffer, VirialBuffer, real wdv);
/// pmeConv(PMEUnit) on the half spectrum of fftfrontOneSet.
void pmeConvOneSet(PMEUnit);
/// pmeConv(PMEUnit, EnergyBuffer, VirialBuffer) on the half spectrum of
/// fftfrontOneSet; either buffer may be null (CUDA only).
void pmeConvOneSet(PMEUnit, EnergyBuffer e, VirialBuffer v);
/// pmeConvOneSet that also convolves \c dlgrid, the half spectrum of the
/// lambda derivatives of the charges, and adds \c wdv times the lambda
/// derivative of the virial, from the cross structure factor of the two
/// grids, to \c dlv; any buffer may be null (echarge1.f:ecrecip1).
void pmeConvOneSetDlmda(PMEUnit, real* dlgrid, EnergyBuffer e, VirialBuffer v, VirialBuffer dlv, real wdv);

void fphiMpole(PMEUnit, real (*out_fphi)[20]);
/// The potentials of the dipoles spread by gridCuind. With \c fdip_phi2 null, for
/// the one set, \c fdip_sum_phi is the d+p sum with p = d, i.e. twice the potential
/// and its higher derivatives.
void fphiUind(PMEUnit, real (*fdip_phi1)[10], real (*fdip_phi2)[10], real (*fdip_sum_phi)[20]);
/// Sets the fields to the reciprocal space and self fields of the dipoles spread by
/// gridCuind; the second dipoles and field are null for the one set.
void ufieldEwaldFphi(PMEUnit, const real (*uind)[3], const real (*uinp)[3], real (*field)[3], real (*fieldp)[3]);

/// The transforms and pmeConv() for a complex grid of two sets, or the \c OneSet ones for the real grid of one.
void pmeConvolveFft(PMEUnit, int nset);
/// Leaves in the grid of the unit the potential of the dipoles that gridCuind takes: gridCuind, the transforms and
/// pmeConv, or on the CUDA platform one kernel for several of them (pmemesh.cu).
void uindPotential(PMEUnit, const real (*cind)[3], const real (*cinp)[3]);
/// Whether the grid of the unit is small enough for those kernels.
bool meshSupported_cu(PMEUnit, int nset);
/// The potential of the multipoles: gridMpole, the transforms, pmeConv without energy or virial, and fphiMpole.
void mpolePotential(PMEUnit, real (*fmp)[10], real (*fphi)[20]);

void rpoleToCmp();
/// Lambda-scaled cmp, and with \c build_dl its lambda derivative dlcmp.
void rpoleToCmpDlmda(bool build_dl);
void cmpToFmp(PMEUnit, const real (*cmp)[10], real (*fmp)[10]);
/// With \c cinp and \c fuinp null, converts the one set \c cind.
void cuindToFuind(PMEUnit,
                  const real (*cind)[3],
                  const real (*cinp)[3], //
                  real (*fuind)[3],
                  real (*fuinp)[3]);
void fphiToCphi(PMEUnit, const real (*fphi)[20], real (*cphi)[10]);
/// \}
}

//====================================================================//
//                                                                    //
//                          Global Variables                          //
//                                                                    //
//====================================================================//

namespace tinker {
/// \ingroup pme
/// \{
TINKER_EXTERN PMEUnit epme_unit;  // electrostatic
TINKER_EXTERN PMEUnit ppme_unit;  // polarization
TINKER_EXTERN PMEUnit pvpme_unit; // polarization virial
TINKER_EXTERN PMEUnit dpme_unit;  // dispersion
TINKER_EXTERN PMEUnit dlpme_unit; // multipole lambda derivative

TINKER_EXTERN real (*cmp)[10];
TINKER_EXTERN real (*fmp)[10];
TINKER_EXTERN real (*cphi)[10];
TINKER_EXTERN real (*fphi)[20];

TINKER_EXTERN real (*fuind)[3];
TINKER_EXTERN real (*fuinp)[3];
TINKER_EXTERN real (*fdip_phi1)[10];
TINKER_EXTERN real (*fdip_phi2)[10];
TINKER_EXTERN real (*cphidp)[10];
TINKER_EXTERN real (*fphidp)[20];

TINKER_EXTERN VirialBuffer vir_m;

/// \}
}
