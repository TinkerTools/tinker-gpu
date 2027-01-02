#include "ff/amoeba/empole.h"
#include "ff/amoeba/emdt.h"
#include "ff/dlmda.h"
#include "ff/elec.h"
#include "ff/energy.h"
#include "ff/evdw.h"
#include "ff/hippo/cflux.h"
#include "ff/hippo/empole.h"
#include "ff/modamoeba.h"
#include "ff/nblist.h"
#include "ff/ost.h"
#include "ff/potent.h"
#include "ff/termbuf.h"
#include "math/zero.h"
#include "tool/darray.h"
#include "tool/error.h"
#include "tool/externfunc.h"
#include "tool/platform.h"
#include <tinker/detail/mplpot.hh>

#include <cassert>

namespace tinker {
void empoleData(RcOp op)
{
   if (not use(Potent::MPOLE))
      return;
   if (mplpot::use_chgpen)
      return;

   auto rc_a = rc_flag & calc::analyz;

   if (op & RcOp::DEALLOC) {
      if (rc_a)
         bufferDeallocate(rc_flag, nem);
      em_buf.manage(op, rc_flag, {}, {}, false);
      nem = nullptr;
   }

   if (op & RcOp::ALLOC) {
      nem = nullptr;
      em_buf.manage(op, rc_flag, {&em, &vir_em, &demx, &demy, &demz},
         {eng_buf_elec, vir_buf_elec, gx_elec, gy_elec, gz_elec}, rc_a, //
         {&energy_em, &virial_em}, {&energy_elec, &virial_elec});

      if (rc_a)
         bufferAllocate(rc_flag, &nem);
   }

   if (op & RcOp::INIT) {}
}
}

namespace tinker {
TINKER_FVOID2(acc1, cu1, empoleNonEwald, int, int);
static void empoleNonEwald(int vers, int use_cfgrad)
{
   TINKER_FCALL2(acc1, cu1, empoleNonEwald, lmdaDerivVers(vers, edlmdaActive()), use_cfgrad);
}
}

namespace tinker {
TINKER_FVOID2(acc1, cu1, empoleEwaldRealSelf, int, int);
static void empoleEwaldRealSelf(int vers, int use_cfgrad)
{
   TINKER_FCALL2(acc1, cu1, empoleEwaldRealSelf, lmdaDerivVers(vers, edlmdaActive()), use_cfgrad);
}

TINKER_FVOID2(acc0, cu1, empoleEwaldRecipDlmda, int, bool, int);
TINKER_FVOID2(acc0, cu1, empoleEwaldRecipReuse, int);
void empoleEwaldRecip(int vers, bool reuse_pot, int use_cfgrad)
{
   if (use_emast) {
      TINKER_FCALL2(acc0, cu1, empoleEwaldRecipDlmda, lmdaDerivVers(vers, edlmdaActive()), reuse_pot, use_cfgrad);
      return;
   }
   if (reuse_pot) {
      // without flux, which turns the fused AMOEBA kernel off
      assert(not use_cfgrad);
      TINKER_FCALL2(acc0, cu1, empoleEwaldRecipReuse, vers);
      return;
   }
   empoleChgpenEwaldRecip(vers, use_cfgrad);
}

// With charge flux the background term follows the flux charges.
static void empoleEwald(int vers, int use_cf, int use_cfgrad)
{
   empoleEwaldRealSelf(vers, use_cfgrad);
   empoleEwaldBackground(vers, lmdaDerivVers(vers, edlmdaActive()), use_cf);
   empoleEwaldRecip(vers, false, use_cfgrad);
}
}

namespace tinker {
void empoleZeroWork(int vers)
{
   auto rc_a = rc_flag & calc::analyz;
   auto do_a = vers & calc::analyz;
   if (rc_a and do_a)
      darray::zero(g::q0, bufferSize(), nem);
   em_buf.zero(vers);
}

void empoleBegin(int vers)
{
   zeroOnHost(energy_em, virial_em);
   empoleZeroWork(vers);
   lmdaChannel(LmdaTerm::ELEC).zero(vers);
}

static void empoleKernel(int vers, int use_cf, int use_cfgrad)
{
   if (useEwald())
      empoleEwald(vers, use_cf, use_cfgrad);
   else
      empoleNonEwald(vers, use_cfgrad);
}

void empoleState(int vers, RdtMask mask)
{
   // the plain kernels, whatever lambda derivatives the run takes
   assert(not use_emast);
   if (useEwald()) {
      TINKER_FCALL2(acc1, cu1, empoleEwaldRealSelf, vers, 0);
      empoleEwaldBackgroundState(vers, mask);
      empoleEwaldRecip(vers);
   } else {
      TINKER_FCALL2(acc1, cu1, empoleNonEwald, vers, 0);
   }
   exfield(vers, 1);
}

void empoleFinish(int vers)
{
   em_buf.flush(vers);
   lmdaChannel(LmdaTerm::ELEC).flush(vers);
}

void empole(int vers)
{
   if (use_emdt) {
      empoleDt(vers);
      return;
   }

   auto do_v = vers & calc::virial;
   const int use_cf = use(Potent::CHGFLX);
   const int use_cfgrad = use_cf and (vers & calc::grad);

   empoleBegin(vers);

   // With use_emast the multipoles are scaled on the fly from poleorig. The
   // flux charges follow these coordinates (empole1.f calls alterchg first).
   if (not use_emast)
      mpoleEnsureElec(use_cf);
   if (use_cf)
      alterchg();
   mpoleInit(vers, use_emast);
   if (use_cfgrad)
      cfluxZeroPot();
   empoleKernel(vers, use_cf, use_cfgrad);
   exfield(vers, 1);
   torque(vers, demx, demy, demz);
   const int dlvers = lmdaDerivVers(vers, edlmdaActive());
   if (dlvers & (calc::grad_dlmda | calc::virial_dlmda))
      torque(vers, dfdlx, dfdly, dfdlz, dltrqx, dltrqy, dltrqz, dvirdl_buf, true);
   // the flux chain rule, with its lambda derivative when the multipoles are
   // scaled on the fly (empole4.f:emflux4)
   if (use_cfgrad) {
      if (use_emast)
         dcfluxDlmda(vers, dlvers);
      else
         dcflux(vers, demx, demy, demz, vir_em);
   }
   if (do_v)
      torqueVirial({virial_em, virial_elec});

   empoleFinish(vers);
}
}
