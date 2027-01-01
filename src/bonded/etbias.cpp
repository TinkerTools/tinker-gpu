#include "ff/tbias.h"
#include "ff/dlmda.h"
#include "ff/energy.h"
#include "ff/eost.h"
#include "ff/evalence.h"
#include "ff/potent.h"
#include "math/zero.h"
#include "tool/darray.h"
#include "tool/error.h"
#include "tool/externfunc.h"
#include <tinker/detail/tbias.hh>
#include <tinker/detail/torpot.hh>
#include <tinker/routines.h>

#include <algorithm>

namespace tinker {
// the samples taken since the last save handed them to Fortran
static std::vector<TbiasSample> tbias_pending;
// the energy buffer of the samples, kept apart from the buffers of the terms
static EnergyBuffer etbsamp = nullptr;

void etbiasData(RcOp op)
{
   // A run that sampled the bias leaves the Fortran flag set, which Fortran
   // final does not clear, so a later session would add to the samples and the
   // file of that run. The flag is Fortran state apart from the term, so it is
   // cleared ahead of the return below, whatever the term flag says by then.
   if (op & RcOp::DEALLOC) {
      tbias_pending.clear();
      tbias::tbiasrun = 0;
   }

   if (not use(Potent::TBIAS))
      return;

   auto rc_a = rc_flag & calc::analyz;

   if (op & RcOp::DEALLOC) {
      darray::deallocate(itbias, tbias1, tbias2, tbias3, tbias4, tbias5, tbias6);
      darray::deallocate(itgbias, tgnx, tgny, tgx, tgy, tgf, tgfx, tgfy, tgfxy);
      darray::deallocate(etbsamp);
      etbsamp = nullptr;

      if (rc_a)
         bufferDeallocate(rc_flag, etb, vir_etb, detbx, detby, detbz);
      etb = nullptr;
      vir_etb = nullptr;
      detbx = nullptr;
      detby = nullptr;
      detbz = nullptr;
   }

   if (op & RcOp::ALLOC) {
      ntbias = tbias::ntbias;
      darray::allocate(ntbias, &itbias, &tbias1, &tbias2, &tbias3, &tbias4, &tbias5, &tbias6);
      // Fortran keeps a grid for every TORTORS-BIAS line but not their
      // number; copy the grids up to the last one a biased bitorsion uses
      ntgbias = tbias::ntgbias;
      ntgrid = 0;
      for (int i = 0; i < ntgbias; ++i)
         ntgrid = std::max(ntgrid, tbias::itgbias[7 * i + 5]);
      darray::allocate(ntgbias, &itgbias);
      darray::allocate(ntgrid, &tgnx, &tgny, &tgx, &tgy, &tgf, &tgfx, &tgfy, &tgfxy);
      // only dynamics samples the bias
      if (rc_flag & calc::md)
         darray::allocate(bufferSize(), &etbsamp);

      etb = eng_buf;
      vir_etb = vir_buf;
      detbx = gx;
      detby = gy;
      detbz = gz;
      if (rc_a)
         bufferAllocate(rc_flag, &etb, &vir_etb, &detbx, &detby, &detbz);
   }

   if (op & RcOp::INIT) {
      std::vector<int> ibuf(4 * ntbias);
      for (int i = 0; i < 4 * ntbias; ++i) {
         ibuf[i] = tbias::itbias[i] - 1;
      }
      darray::copyin(g::q0, ntbias, itbias, ibuf.data());
      darray::copyin(g::q0, ntbias, tbias1, tbias::tbias1);
      darray::copyin(g::q0, ntbias, tbias2, tbias::tbias2);
      darray::copyin(g::q0, ntbias, tbias3, tbias::tbias3);
      darray::copyin(g::q0, ntbias, tbias4, tbias::tbias4);
      darray::copyin(g::q0, ntbias, tbias5, tbias::tbias5);
      darray::copyin(g::q0, ntbias, tbias6, tbias::tbias6);
      waitFor(g::q0);

      // the atoms and the grid 0-based, then in place of the kind the atom of
      // the chirality check, which atom-specific lines (kind 2) skip
      if (ntgbias > 0) {
         ibuf.resize(7 * ntgbias);
         for (int i = 0; i < ntgbias; ++i) {
            const int* it = &tbias::itgbias[7 * i];
            for (int m = 0; m < 6; ++m)
               ibuf[7 * i + m] = it[m] - 1;
            ibuf[7 * i + 6] = (it[6] == 1 ? chkttorAtom(it[1] - 1, it[2] - 1, it[3] - 1) : -1);
         }
         darray::copyin(g::q0, ntgbias, itgbias, ibuf.data());
         darray::copyin(g::q0, ntgrid, tgnx, tbias::tgnx);
         darray::copyin(g::q0, ntgrid, tgny, tbias::tgny);
         darray::copyin(g::q0, ntgrid, tgx, tbias::tgx);
         darray::copyin(g::q0, ntgrid, tgy, tbias::tgy);
         darray::copyin(g::q0, ntgrid, tgf, tbias::tgf);
         darray::copyin(g::q0, ntgrid, tgfx, tbias::tgfx);
         darray::copyin(g::q0, ntgrid, tgfy, tbias::tgfy);
         darray::copyin(g::q0, ntgrid, tgfxy, tbias::tgfxy);
         waitFor(g::q0);
      }

      // the biases are in the torsion and torsion-torsion units (etbias1.f),
      // which etorsData and etortorData set only when their terms are in use
      torsunit = torpot::torsunit;
      ttorunit = torpot::ttorunit;
   }
}

TINKER_FVOID2(acc1, cu1, etbias, int, EnergyBuffer, VirialBuffer, grad_prec*, grad_prec*, grad_prec*);
void etbias(int vers)
{
   auto rc_a = rc_flag & calc::analyz;
   auto do_e = vers & calc::energy;
   auto do_v = vers & calc::virial;
   auto do_g = vers & calc::grad;

   if (rc_a) {
      zeroOnHost(energy_etb, virial_etb);
      auto bsize = bufferSize();
      if (do_e)
         darray::zero(g::q0, bsize, etb);
      if (do_v)
         darray::zero(g::q0, bsize, vir_etb);
      if (do_g)
         darray::zero(g::q0, n, detbx, detby, detbz);
   }

   TINKER_FCALL2(acc1, cu1, etbias, vers, etb, vir_etb, detbx, detby, detbz);

   if (rc_a) {
      if (do_e) {
         energy_etb = energyReduce(etb);
         energy_valence += energy_etb;
      }
      if (do_v) {
         virialReduce(virial_etb, vir_etb);
         for (int iv = 0; iv < 9; ++iv)
            virial_valence[iv] += virial_etb[iv];
      }
      if (do_g)
         sumGradient(gx, gy, gz, detbx, detby, detbz);
   }
}

// The bias energy at the current coordinates, from the energy-only kernel run
// into the buffer of the samples, so the buffers of the step are left as they
// are (tbiasdyn.f calls etbias and keeps etb).
static double tbiasEnergy()
{
   if (not etbsamp)
      TINKER_THROW("TBIAS  --  Torsion Bias Samples Are Taken Only in Dynamics");
   darray::zero(g::q0, bufferSize(), etbsamp);
   TINKER_FCALL2(acc1, cu1, etbias, calc::v0, etbsamp, nullptr, nullptr, nullptr, nullptr);
   return energyReduce(etbsamp);
}

void tbiasDyn(int istep)
{
   // only take a sample at the requested interval, counted from the start of
   // a continued history so a restart keeps the same sample steps
   if (not tbias::tbiasrun)
      return;
   if ((tbias::tbstep0 + istep) % tbias::tbiasint != 0)
      return;

   // nothing is sampled while a lambda window is equilibrating
   if (use_ti or use_fep) {
      int iprod;
      lmdaWinPhase(istep, iprod);
      if (iprod == 0)
         return;
   }

   // In orthogonal space tempering the sample also keeps the g kernel bias at
   // the current lambda and dU/dlambda, from the history before this step adds
   // to it, so this is the bias that drove the step.
   tbias_pending.push_back({istep, lambda, tbiasEnergy(), use_ost ? ostGBias() : 0.0});
}

std::vector<TbiasSample> tbiasTakeSamples()
{
   std::vector<TbiasSample> taken;
   taken.swap(tbias_pending);
   return taken;
}

void tbiasAdd(const std::vector<TbiasSample>& samples)
{
   for (const auto& s : samples) {
      int istep = s.istep;
      double lmda = s.lmda, b = s.b, vost = s.vost;
      tinker_f_tbiasadd(&istep, &lmda, &b, &vost);
   }
}

void tbiasDynFinal()
{
   // save the torsional bias samples and print their correction
   tbiasAdd(tbiasTakeSamples());
   tinker_f_savetbias();
   tinker_f_tbiascorr();
}
}
