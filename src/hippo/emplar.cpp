#include "ff/hippo/emplar.h"
#include "ff/amoeba/emplar.h"
#include "ff/amoeba/empole.h"
#include "ff/amoeba/epolar.h"
#include "ff/dlmda.h"
#include "ff/elec.h"
#include "ff/energy.h"
#include "ff/hippo/cflux.h"
#include "ff/hippo/empole.h"
#include "ff/hippo/expol.h"
#include "ff/hippo/induce.h"
#include "ff/modamoeba.h"
#include "ff/modhippo.h"
#include "ff/potent.h"
#include "ff/pyramid.h"
#include "math/zero.h"
#include "tool/externfunc.h"
#include "tool/iofortstr.h"
#include <tinker/detail/ctrpot.hh>
#include <tinker/detail/mplpot.hh>
#include <tinker/detail/mutant.hh>
#include <tinker/detail/polpot.hh>

#include <cassert>

namespace tinker {
static int emplar_flag = -1;

static bool emplarChgpenDecide()
{
   if (not mplpot::use_chgpen)
      return false;
   // The kernel has the damping functions of HIPPO, or those of AMOEBA+.
   const bool aplus = polpot::use_tholed;
   if (not(FstrView(mplpot::pentyp) == (aplus ? "GORDON2" : "GORDON1")))
      return false;
   if (use(Potent::CHGTRN) and not(FstrView(ctrpot::ctrntyp) == (aplus ? "COMBINED" : "SEPARATE")))
      return false;
   if (aplus and polpot::use_expol)
      return false;
   if (pyramidOn())
      return false;
   return emplarMayFuse();
}

bool useEmplarChgpen()
{
   assert(emplar_flag >= 0);
   return emplar_flag == 1;
}

void emplarChgpenData(RcOp op)
{
   if (op & RcOp::ALLOC)
      emplar_flag = emplarChgpenDecide() ? 1 : 0;
}

TINKER_FVOID2(acc0, cu1, emplarChgpen, int, int, const real (*)[3]);
TINKER_FVOID2(acc1, cu1, epolarChgpenEwaldRecipSelf, int, int, const real (*)[3]);
void emplarChgpen(int vers)
{
   emplarCheckLambda();

   const bool do_v = vers & calc::virial;
   const bool use_cf = use(Potent::CHGFLX);
   const bool use_cfgrad = use_cf and (vers & calc::grad);
   const int dvers = use_emast ? lmdaDerivVers(vers, edlmdaActive() or pdlmdaActive()) : vers;
   const bool do_dl = dvers & calc::energy_dlmda1;
   // whether the solve and the multipole terms scale the multipoles by the same number
   const bool same_state = elam == plam;

   zeroOnHost(energy_em, virial_em);
   zeroOnHost(energy_ep, virial_ep);
   zeroOnHost(energy_ect, virial_ect);

   // The state at lambda, and the solve.
   if (use_prst) {
      mpoleScale(plam, use_cf);
      polarState(coupledMask(), emGroup(), plam);
   } else {
      mpoleEnsureElec(use_cf);
   }
   if (use_cf)
      alterchg();
   mpoleInit(vers, false);
   if (use_cfgrad)
      cfluxZeroPot();
   // Before the solve, whose direct field takes the reciprocal potential of the multipoles from here.
   if (useEwald() and not use_emast) {
      empoleChgpenEwaldRecip(vers, use_cfgrad);
      empoleEwaldBackground(vers, 0, use_cf);
   }
   {
      ExpolMutpsc overlap(do_dl and polpot::use_expol);
      induce2(uind);
   }

   // While lambda drives the multipoles, their terms scale them on the fly, and take the reciprocal potential that the
   // direct field left.
   if (use_emast)
      mpoleUseOrig(do_dl);
   TINKER_FCALL2(acc0, cu1, emplarChgpen, dvers, use_cfgrad, uind);
   if (use_emast and useEwald()) {
      empoleEwaldBackground(vers, dvers, use_cf);
      empoleEwaldRecip(vers, same_state, use_cfgrad);
   }
   exfield(vers, 1);
   // back to the scaled multipoles, which cmp may hold already
   if (use_emast)
      mpoleUsePole(same_state);

   // The dot product has the energy of the induced dipoles.
   if (vers & calc::energy)
      epolar0DotProd(uind, udir, em);
   const int pvers = epolarVersNoDotProd(vers);
   if (useEwald() and pvers)
      TINKER_FCALL2(acc1, cu1, epolarChgpenEwaldRecipSelf, pvers, use_cfgrad, uind);

   torque(vers, demx, demy, demz);
   if (use_cfgrad)
      dcflux(vers, demx, demy, demz, vir_em);
   if (do_v)
      torqueVirial({virial_elec});
   if (do_dl)
      epolarAstDeriv();
}
}
