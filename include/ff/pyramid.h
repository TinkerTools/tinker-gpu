#pragma once
#include "ff/amoeba/mpole.h"
#include "ff/dlmda.h"
#include "ff/energybuffer.h"
#include "ff/precision.h"
#include "tool/macro.h"
#include "tool/rcman.h"
#include <type_traits>

namespace tinker {
/// \ingroup mpole
/// \brief Pyramidality measures of a pyramid site (pyramid.f).
enum
{
   PYR_V = 0, ///< Volume of the unit vector triple.
   PYR_H = 1, ///< Height of the center above the plane of the unit vector tips.
   PYR_A = 2, ///< Mean improper torsion from planar.
};

/// \ingroup mpole
/// \brief One pyramid multipole site (pyramid.f), with atoms counted from 0.
///
/// The frame atoms of torque.f are the triple: a center has its z-, x- and
/// y-axis atoms in tri, and a neighbor site, whose first triple atom is
/// itself, has its center on the z-axis instead.
struct PyrSite
{
   int atom;   ///< The site atom.
   int cen;    ///< Center atom of the site.
   int tri[3]; ///< Ordered triple atoms whose plane defines the frame.
   int meas;   ///< Pyramidality measure, PYR_V, PYR_H or PYR_A.
   int bnd;    ///< 1 for a neighbor site in the bond frame.
   real qref;  ///< Measure value giving u = 1 (radians for PYR_A).
   real udel;  ///< Offset added to u (testing only).
};

/// \ingroup mpole
/// \brief Frame and pyramidality of a pyramid site at the current coordinates.
struct PyrGeo
{
   real a[3][3];    ///< Frame axes x, y and z in rows, as rotpoleAtomI builds them.
   real u;          ///< Pyramidality u = q/qref + udel.
   real dudr[4][3]; ///< Derivative of u for the triple atoms and the center.
};

/// \ingroup mpole
/// \{
TINKER_EXTERN int npyrsite;              ///< Number of pyramid sites.
TINKER_EXTERN PyrSite* pyrsite;          ///< The pyramid sites.
TINKER_EXTERN int* pyrslot;              ///< Site of each atom, or -1.
TINKER_EXTERN real (*pyrc)[MPL_TOTAL];   ///< Local even correction at each site.
TINKER_EXTERN real* pyrsc;               ///< Scale of the even correction (mutation).
TINKER_EXTERN PyrGeo* pyrgeo;            ///< Cached frame and pyramidality.
TINKER_EXTERN real (*pyrdm)[MPL_TOTAL];  ///< Global dM/du of the multipoles.
TINKER_EXTERN real (*pyrdmr)[MPL_TOTAL]; ///< Global dM/du of the repulsion multipoles.
TINKER_EXTERN real* pyrdedu;             ///< dE/du of the current term at each atom.
/// dE/du of its lambda derivative; allocated with the lambda torques, null
/// without them.
TINKER_EXTERN real* pyrdldedu;
/// Set to 1 by the geometry kernel when a center has a degenerate triple for
/// its measure, else 0; which center is found on the host (pyramidCheckBad).
TINKER_EXTERN int* pyrbad;
/// \}

/// \ingroup mpole
/// \{
/// Whether the system has pyramid multipole sites.
bool pyramidOn();
void pyramidData(RcOp);
/// Pyramid site \c i (atoms from 0) from the Fortran module, as the device
/// copy holds it.
PyrSite pyramidSiteFromFortran(int i);
/// Copies the testing offsets of u from the Fortran module again.
void pyramidUdelChanged();
/// Zeroes the derivatives with u, along with the torques they follow.
void pyramidZero(bool dl);
/// Turns the torques \c tq at the sites and their dE/du into forces on the
/// triple atoms and the center, with the virial if \c vir; \c dl for the
/// lambda derivative torques and #pyrdldedu.
void pyramidForce(int vers, bool dl, grad_prec* gx, grad_prec* gy, grad_prec* gz, const real* tqx, const real* tqy,
   const real* tqz, VirialBuffer vir);
/// Stops with the message of pyrchk at the first degenerate center, in
/// the order of the sites, if \c bad, the copy of #pyrbad read back with the
/// energies, is set.
void pyramidCheckBad(int bad);
/// The address of #pyrbad, or a null pointer without pyramid sites.
const int* pyramidBadFlag();
/// \}

/// \ingroup mpole
/// \brief The multipoles pyramidRotate() starts from.
enum class PyrSrc
{
   POLE,   ///< pole, scaled by the mutation (rotpole).
   ORIG,   ///< poleorig with the charge flux change (rotpole from poleorig).
   MASKED, ///< poleorig with the flux change, for the active groups only (rotpoleState).
   REPEL,  ///< repole to rrepole and #pyrdmr (rotrepole).
};

/// \ingroup mpole
/// \brief Sources of dE/du that a per-site kernel contracts with dM/du.
enum class PyrField
{
   UFLD, ///< Field ufld[3] and field gradient dufld[6] of the induced dipoles.
   PHI,  ///< A reciprocal potential in the cphi order, such as cphi or cphidp.
};

/// \ingroup mpole
/// \{
/// Builds M(u) and dM/du at the sites after a rotation of the multipoles;
/// \c group and \c mask for PyrSrc::MASKED.
void pyramidRotate(PyrSrc src, const int* group = nullptr, RdtMask mask = RdtMask::ALL);
/// Scales the even corrections of the sites in groups 1 and 2 with their
/// multipoles (mutate.f:altgrpsc).
void pyramidScale(const int* grp, real s1, real s2);
/// Adds the contraction of a potential with dM/du at each site to #pyrdedu
/// times \c wa, and with \c dl to #pyrdldedu times \c wb.
void pyramidFieldDedu(PyrField kind, const real* phi, const real* dphi, real wa, real wb = 0, bool dl = false);
/// Adds the derivative of the Ewald self energy of the multipoles, with the
/// electric constant \c f and Ewald coefficient \c aewald.
void pyramidMpoleSelfDedu(real f, real aewald, real wa, real wb = 0, bool dl = false);
/// Adds the Ewald self energy derivative of the polarization.
void pyramidPolarSelfDedu(real term, const real (*uind)[3], const real (*uinp)[3], real wa, real wb = 0, bool dl = false);
/// Adds the derivative of the external field energy of the dipoles.
void pyramidExfieldDedu(real f, const double* field, real wa, real wb = 0, bool dl = false);

/// Weights of each lambda group for the derivatives with u of a term whose
/// sites are scaled by group: \c a for #pyrdedu, and \c b and \c c for
/// #pyrdldedu, \c c with the lambda derivative potential.
struct PyrGroupWeights
{
   real a[3], b[3], c[3];
};
/// The weights of a self term, each site scaled as a pair with itself: the
/// diagonal scale for #pyrdedu and its lambda derivative for #pyrdldedu.
PyrGroupWeights pyramidSelfWeights(const GrpSelfScale& ss);
/// The group weighted PyrField::PHI pyramidFieldDedu() of a lambda run:
/// a*phi to #pyrdedu, and b*phi + c*dlphi to #pyrdldedu with \c dl.
void pyramidFieldGroupDedu(const real* phi, const real* dlphi, const int* grp, const PyrGroupWeights& w, bool dl);
/// The group weighted pyramidMpoleSelfDedu() of a lambda run.
void pyramidMpoleSelfGroupDedu(real f, real aewald, const int* grp, const PyrGroupWeights& w, bool dl);
/// The group weighted pyramidExfieldDedu() of a lambda run.
void pyramidExfieldGroupDedu(real f, const double* field, const int* grp, const PyrGroupWeights& w, bool dl);

/// Calls \c launch with std::true_type for the pyramid variant of a pair
/// kernel, taken only for a gradient with pyramid sites, or with
/// std::false_type; returns whether it took the pyramid variant. A version
/// without a gradient never instantiates the pyramid variant, since `if
/// CONSTEXPR` may be a plain `if`.
template <class Ver, class F>
bool pyramidVariant(F&& launch)
{
   constexpr bool G = Ver::g;
   if (G and pyramidOn()) {
      launch(std::integral_constant<bool, G>{});
      return true;
   }
   launch(std::false_type{});
   return false;
}
/// \}
}
