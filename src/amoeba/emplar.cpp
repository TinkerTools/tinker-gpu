#include "ff/amoeba/emplar.h"
#include "ff/amoeba/emdt.h"
#include "ff/amoeba/empole.h"
#include "ff/amoeba/epolar.h"
#include "ff/amoeba/induce.h"
#include "ff/dlmda.h"
#include "ff/elec.h"
#include "ff/energy.h"
#include "ff/modamoeba.h"
#include "ff/nblist.h"
#include "ff/potent.h"
#include "ff/termbuf.h"
#include "math/zero.h"
#include "tool/error.h"
#include "tool/externfunc.h"
#include <tinker/detail/ewald.hh>
#include <tinker/detail/mplpot.hh>
#include <tinker/detail/pme.hh>

#include <cassert>

namespace tinker {
static int emplar_flag = -1;

bool emplarMayFuse()
{
   if (rc_flag & calc::analyz)
      return false;
   if (not(use(Potent::MPOLE) and use(Potent::POLAR)))
      return false;
   if (not(mlistVersion() & Nbl::SPATIAL))
      return false;

   // The fused kernels take the induced dipoles' reciprocal potential on the
   // multipole PME grid, so both need the same Ewald coefficient and B-spline
   // order (pmeData opens one unit for both only then).
   if (useEwald() and (ewald::aeewald != ewald::apewald or pme::bseorder != pme::bsporder))
      return false;

   // One lambda has to drive the multipoles and the polarization, and in the same
   // topology: both single, or both dual (emplarDt()).
   if (use_prst and not polTracksEle())
      return false;
   if (use_emast != use_epast or use_epdt != use_emdt)
      return false;

   return true;
}

void emplarCheckLambda()
{
   if ((use_emast or use_emdt) and not lmdaSameValue(elam, plam))
      TINKER_THROW("The electrostatic and polarization lambda values have drifted apart; "
                   "the multipole and polarization terms need them to be equal.");
}

static bool emplarDecide()
{
   if (mplpot::use_chgpen)
      return false;
   // The fused kernel neither applies the flux charges (no alterchg()) nor adds
   // the flux potential, so even its energy would leave flux out: flux runs
   // apart for every version, not only the gradient ones.
   if (use(Potent::CHGFLX))
      return false;

   return emplarMayFuse();
}

bool useEmplar()
{
   assert(emplar_flag >= 0);
   return emplar_flag == 1;
}

void emplarData(RcOp op)
{
   if (op & RcOp::ALLOC)
      emplar_flag = emplarDecide() ? 1 : 0;
}

bool emplarTakesPolarAst()
{
   return plam != 0;
}

TINKER_FVOID2(acc0, cu1, epolarAstDerivFused, EnergyBuffer, const real (*)[3], const real (*)[3], const real (*)[10],
   const real (*)[10]);
TINKER_FVOID2(acc0, cu1, emplar, int, const real (*)[3], const real (*)[3]);
void emplar(int vers)
{
   if (use_emdt) {
      emplarDt(vers);
      return;
   }

   emplarCheckLambda();

   const int dvers = use_emast ? lmdaDerivVers(vers, edlmdaActive()) : vers;
   // The solve sees multipoles scaled by plam and the permanent terms by elam;
   // only when the two are the same number is the solve's multipole potential
   // theirs too, and the scaled state left behind the one to restore.
   const bool same_state = not use_emast or elam == plam;

   zeroOnHost(energy_em, virial_em);
   zeroOnHost(energy_ep, virial_ep);

   // The state at lambda, and the solve. Without use_emast the multipoles and
   // the polarizabilities are the ones scaled at setup, unless free energy
   // perturbation moves lambda between the energy calls.
   if (use_emast)
      mpoleScale(plam);
   else
      mpoleEnsureElec();
   if (use_emast or (use_fep and use_prst))
      polarState(coupledMask(), emGroup(), plam);
   mpoleInit(vers, false);
   induce(uind, uinp);

   // While lambda drives the multipoles, the permanent terms and their lambda
   // derivative start from the unscaled ones, whose dlcmp is only built while
   // the map has slope. empoleEwaldRecip and exfield both decorate the version
   // themselves by edlmdaActive(), so they take the undecorated one.
   if (use_emast)
      mpoleUseOrig(dvers & calc::dlmda);
   TINKER_FCALL2(acc0, cu1, emplar, dvers, uind, uinp);
   if (useEwald()) {
      empoleEwaldBackground(vers, use_emast ? dvers : 0);
      empoleEwaldRecip(vers, same_state);
   }
   exfield(vers, 1);

   // Back to the lambda scaled state for the polarization reciprocal term, which
   // reads the permanent dipole straight out of rpole. Its version stays
   // undecorated too, but for the opposite reason: it has no lambda derivative
   // channel. Its energy is part of the dot product.
   // cmp is already the scaled one when the two lambdas agree, so only rpole is
   // rotated back.
   if (use_emast)
      mpoleUsePole(same_state);
   const int pvers = epolarVersNoDotProd(vers);
   if (useEwald() and pvers) {
      const AccumRef out = em_buf.ref();
      epolarEwaldRecipSelf(pvers, out.e, out.v, out.gx, out.gy, out.gz);
   }
   if (vers & calc::energy)
      epolar0Solved(em_buf.ref().e);
   if (use_emast and (lmdaDerivVers(vers, pdlmdaActive()) & calc::energy_dlmda1)) {
      if (emplarTakesPolarAst() and (dvers & calc::energy_dlmda1)) {
         // dlcmp is of this lambda since mpoleUseOrig(), and cphidp is from the
         // reciprocal term just above, which every version here has
         assert(pvers & calc::grad);
         const bool ew = useEwald();
         TINKER_FCALL2(acc0, cu1, epolarAstDerivFused, depdl_buf, uind, uinp, ew ? dlcmp : nullptr,
            ew ? cphidp : nullptr);
      } else {
         epolarAstDeriv();
      }
   }

   torque(vers, demx, demy, demz);
   if (vers & calc::virial)
      torqueVirial({virial_elec});
}
}
