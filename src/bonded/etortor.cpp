#include "ff/energy.h"
#include "ff/evalence.h"
#include "ff/potent.h"
#include "math/zero.h"
#include "tool/externfunc.h"
#include <tinker/detail/atomid.hh>
#include <tinker/detail/atoms.hh>
#include <tinker/detail/bitor.hh>
#include <tinker/detail/couple.hh>
#include <tinker/detail/torpot.hh>
#include <tinker/detail/tortor.hh>

#include <cstdlib>

namespace tinker {
// see also subroutine chkttor in etortor.f
int chkttorAtom(int ib, int ic, int id)
{
   if (couple::n12[ic] != 4)
      return -1;

   /*
    *  j    k
    *   \  /
    *    ic
    *   /  \
    * ib    id
    */
   int j = -1, k = -1;
   for (int i = 0; i < 4; ++i) {
      int m = couple::i12[ic][i] - 1;
      if (m != ib && m != id) {
         if (j == -1) // if j is uninitialized
            j = m;
         else // j has been initialized
            k = m;
      }
   }

   int ia = -1;
   if (atoms::type[j] > atoms::type[k])
      ia = j;
   if (atoms::type[k] > atoms::type[j])
      ia = k;
   // else ia is uninitialized
   if (atomid::atomic[j] > atomid::atomic[k])
      ia = j;
   if (atomid::atomic[k] > atomid::atomic[j])
      ia = k;
   // else ia is unchanged
   return ia;
}

void etortorData(RcOp op)
{
   if (not use(Potent::TORTOR))
      return;

   auto rc_a = rc_flag & calc::analyz;

   if (op & RcOp::DEALLOC) {
      darray::deallocate(ibitor, itt, tnx, tny, ttx, tty, tbf, tbx, tby, tbxy, chkttor_ia_);

      if (rc_a)
         bufferDeallocate(rc_flag, ett, vir_ett, dettx, detty, dettz);
      ett = nullptr;
      vir_ett = nullptr;
      dettx = nullptr;
      detty = nullptr;
      dettz = nullptr;
   }

   if (op & RcOp::ALLOC) {
      nbitor = bitor_::nbitor;
      darray::allocate(nbitor, &ibitor, &itt);

      darray::allocate(ktrtor::maxntt, &tnx, &tny, &ttx, &tty, &tbf, &tbx, &tby, &tbxy);

      ntortor = countBondedTerm(Potent::TORTOR);
      darray::allocate(ntortor, &chkttor_ia_);

      ett = eng_buf;
      vir_ett = vir_buf;
      dettx = gx;
      detty = gy;
      dettz = gz;
      if (rc_a)
         bufferAllocate(rc_flag, &ett, &vir_ett, &dettx, &detty, &dettz);
   }

   if (op & RcOp::INIT) {
      std::vector<int> ibuf;

      ibuf.resize(5 * nbitor);
      for (int i = 0; i < 5 * nbitor; ++i)
         ibuf[i] = bitor_::ibitor[i] - 1;
      darray::copyin(g::q0, nbitor, ibitor, ibuf.data());
      waitFor(g::q0);

      // the bitorsion and the parameter 0-based; the orientation is kept, 1
      // or -1 for a class parameter and 2 or -2 for an atom-specific one
      ibuf.resize(3 * nbitor);
      for (int i = 0; i < 3 * nbitor; ++i)
         ibuf[i] = (i % 3 == 2 ? tortor::itt[i] : tortor::itt[i] - 1);
      darray::copyin(g::q0, nbitor, itt, ibuf.data());
      waitFor(g::q0);

      ibuf.resize(ktrtor::maxntt);
      for (int i = 0; i < ktrtor::maxntt; ++i)
         ibuf[i] = ktrtor::tnx[i];
      darray::copyin(g::q0, ktrtor::maxntt, tnx, ibuf.data());
      waitFor(g::q0);
      for (int i = 0; i < ktrtor::maxntt; ++i)
         ibuf[i] = ktrtor::tny[i];
      darray::copyin(g::q0, ktrtor::maxntt, tny, ibuf.data());
      darray::copyin(g::q0, ktrtor::maxntt, ttx, &ktrtor::ttx[0]);
      darray::copyin(g::q0, ktrtor::maxntt, tty, &ktrtor::tty[0]);
      darray::copyin(g::q0, ktrtor::maxntt, tbf, &ktrtor::tbf[0]);
      darray::copyin(g::q0, ktrtor::maxntt, tbx, &ktrtor::tbx[0]);
      darray::copyin(g::q0, ktrtor::maxntt, tby, &ktrtor::tby[0]);
      darray::copyin(g::q0, ktrtor::maxntt, tbxy, &ktrtor::tbxy[0]);
      waitFor(g::q0);

      ttorunit = torpot::ttorunit;

      // the atom of the chirality check, which atom-specific parameters skip
      ibuf.resize(ntortor);
      for (int itortor = 0; itortor < ntortor; ++itortor) {
         const int* b = &bitor_::ibitor[5 * (tortor::itt[itortor * 3] - 1)];
         int flag = tortor::itt[itortor * 3 + 2];
         ibuf[itortor] = (std::abs(flag) == 2 ? -1 : chkttorAtom(b[1] - 1, b[2] - 1, b[3] - 1));
      }
      darray::copyin(g::q0, ntortor, chkttor_ia_, ibuf.data());
      waitFor(g::q0);
   }
}

TINKER_FVOID1(acc1, cu0, etortor, int);
void etortor(int vers)
{
   auto rc_a = rc_flag & calc::analyz;
   auto do_e = vers & calc::energy;
   auto do_v = vers & calc::virial;
   auto do_g = vers & calc::grad;

   if (rc_a) {
      zeroOnHost(energy_ett, virial_ett);
      auto bsize = bufferSize();
      if (do_e)
         darray::zero(g::q0, bsize, ett);
      if (do_v)
         darray::zero(g::q0, bsize, vir_ett);
      if (do_g)
         darray::zero(g::q0, n, dettx, detty, dettz);
   }

   TINKER_FCALL1(acc1, cu0, etortor, vers);

   if (rc_a) {
      if (do_e) {
         energy_ett = energyReduce(ett);
         energy_valence += energy_ett;
      }
      if (do_v) {
         virialReduce(virial_ett, vir_ett);
         for (int iv = 0; iv < 9; ++iv)
            virial_valence[iv] += virial_ett[iv];
      }
      if (do_g)
         sumGradient(gx, gy, gz, dettx, detty, dettz);
   }
}
}
