#include "ff/amoeba/mpolestate.h"
#include "ff/dlmda.h"
#include "ff/egvop.h"
#include "ff/image.h"
#include "ff/modamoeba.h"
#include "ff/modhippo.h"
#include "ff/pme.h"
#include "ff/pyramid.h"
#include "ff/spatial.h"
#include "seq/emrecip.h"
#include "seq/emselfhippo.h"
#include "seq/launch.h"
#include "seq/pair_mpole_chgpen.h"
#include "seq/tilepairs.h"
#include "seq/triangle.h"
#include <cassert>

namespace tinker {
#include "empoleChgpen_cu1.cc"

template <class Ver, class ETYP, Chgpen CP, int CFLX>
static void empoleChgpen_cu()
{
   constexpr bool do_e = Ver::e;
   constexpr bool do_a = Ver::a;

   const auto& st = *mspatial_v2_unit;
   const RealSpace<ETYP> rs(epme_unit);
   const real off = rs.off, aewald = rs.aewald;
   const real f = electric / dielec;
   if CONSTEXPR (eq<ETYP, EWALD>()) {
      launch_k1b(g::s0, n, empoleChgpenSelf_cu<do_a, do_e, CFLX>, //
         nem, em, rpole, pot, n, empoleSelfFactors(f, aewald));
   }

   // the pyramid variant only where a gradient is taken
   auto launch = [&](auto pyrtag) {
      constexpr bool PYR = decltype(pyrtag)::value;
      boxShapeDispatch(box_shape, [&](auto img) {
         using IMG = decltype(img);
         EmpoleChgpenTerm<Ver, ETYP, CP, CFLX, PYR> term{demx, demy, demz, trqx, trqy, trqz, pot, rpole, pcore, pval,
            palpha, aewald, f, pyrslot, pyrdm, pyrdedu};
         auto st1 = tilePairs_cu<IMG, TILE_PAIRS_EWALD<ETYP>>(st, st.si1.bit0, nmdwexclude, off, elecDeadGroups(),
            elecLiveMask(), {nem, em, vir_em}, term);
         empoleChgpen_cu1<Ver, IMG, ETYP, CP, CFLX, PYR, st1.TILES><<<st1.ngrid, BLOCK_DIM, 0, g::s0>>>(st.n,
            TINKER_IMAGE_ARGS, nem, em, vir_em, demx, demy, demz, off, st.si1.bit0, nmdwexclude, mdwexclude,
            mdwexclude_scale, st.x, st.y, st.z, st.sorted, st1.nakpl, st.iakpl, st1.niak, st.iak, st.lst, st.akc, trqx,
            trqy, trqz, pot, rpole, pcore, pval, palpha, aewald, f, elecDeadGroups(), elecLiveMask(),
            PYR ? pyrslot : nullptr, PYR ? pyrdm : nullptr, PYR ? pyrdedu : nullptr);
      });
   };
   bool pyr = pyramidVariant<Ver>(launch);
   // the Ewald self energy depends on the multipoles of the sites
   if CONSTEXPR (eq<ETYP, EWALD>()) {
      if (pyr)
         pyramidMpoleSelfDedu(f, aewald, 1);
   }
}

// The flux potential serves a gradient, so CFLX leaves out the energy-only versions v0 and v3.
template <class ETYP, Chgpen CP>
static void empoleChgpenVers_cu(int vers, int use_cf)
{
   assert(pentyp == CP);
   if (use_cf)
      versDispatch<calc::V1, calc::V4, calc::V5, calc::V6>(
         vers, __func__, [](auto v) { empoleChgpen_cu<decltype(v), ETYP, CP, 1>(); }, "CFLX must compute gradient.");
   else
      versDispatch<calc::V0, calc::V1, calc::V3, calc::V4, calc::V5, calc::V6>(vers, __func__,
         [](auto v) { empoleChgpen_cu<decltype(v), ETYP, CP, 0>(); });
}

void empoleChgpenNonEwald_cu(int vers, int use_cf)
{
   empoleChgpenVers_cu<NON_EWALD, Chgpen::GORDON1>(vers, use_cf);
}

void empoleChgpenEwaldRealSelf_cu(int vers, int use_cf)
{
   empoleChgpenVers_cu<EWALD, Chgpen::GORDON1>(vers, use_cf);
}

void empoleAplusNonEwald_cu(int vers, int use_cf)
{
   empoleChgpenVers_cu<NON_EWALD, Chgpen::GORDON2>(vers, use_cf);
}

void empoleAplusEwaldRealSelf_cu(int vers, int use_cf)
{
   empoleChgpenVers_cu<EWALD, Chgpen::GORDON2>(vers, use_cf);
}
}

namespace tinker {

template <bool do_e, bool do_g, bool do_v, int CFLX>
__global__
void empoleEwaldRecipGeneric_cu1(int n, real f,                                  //
   EnergyBuffer restrict em, VirialBuffer restrict vir_em,                       //
   grad_prec* restrict demx, grad_prec* restrict demy, grad_prec* restrict demz, //
   real* restrict trqx, real* restrict trqy, real* restrict trqz,                //
   real* restrict pot,                                                           //
   const real (*restrict cmp)[10], const real (*restrict fmp)[10],               //
   const real (*restrict cphi)[10], const real (*restrict fphi)[20],             //
   int nfft1, int nfft2, int nfft3, TINKER_IMAGE_PARAMS)
{
   int ithread = ITHREAD;
   for (int i = ithread; i < n; i += STRIDE) {
      real e, f1, f2, f3;
      emrecipEnergyForceAtomI<do_e, do_g>(i, fmp, fphi, e, f1, f2, f3);

      // increment the permanent multipole energy and gradient

      if CONSTEXPR (do_e)
         atomic_add(0.5f * e * f, em, ithread);

      if CONSTEXPR (do_g) {
         f1 *= nfft1;
         f2 *= nfft2;
         f3 *= nfft3;

         real h1 = recipa.x * f1 + recipb.x * f2 + recipc.x * f3;
         real h2 = recipa.y * f1 + recipb.y * f2 + recipc.y * f3;
         real h3 = recipa.z * f1 + recipb.z * f2 + recipc.z * f3;

         atomic_add(h1 * f, demx, i);
         atomic_add(h2 * f, demy, i);
         atomic_add(h3 * f, demz, i);

         // resolve site torques then increment forces and virial

         real tem[3];
         emrecipTorqueAtomI(i, cmp, cphi, tem);
         atomic_add(tem[0] * f, trqx, i);
         atomic_add(tem[1] * f, trqy, i);
         atomic_add(tem[2] * f, trqz, i);

         if CONSTEXPR (do_v) {
            real v[6];
            emrecipVirialAtomI(i, cmp, cphi, v);
            atomic_add(v[0] * f, v[1] * f, v[2] * f, v[3] * f, v[4] * f, v[5] * f, vir_em, ithread);
         } // end if (do_v)
         if CONSTEXPR (CFLX) {
            atomic_add(f * cphi[i][0], pot, i);
         }
      } // end if (do_g)
   }
}

// With REUSE, fmp, fphi and cphi are the ones induce() just built for the
// direct field from this same cmp, and the convolution virial is already in
// vir_m, so only the per-atom work is left.
template <class Ver, int CFLX, bool REUSE = false>
static void empoleEwaldRecipGeneric_cu()
{
   constexpr bool do_e = Ver::e;
   constexpr bool do_g = Ver::g;
   constexpr bool do_v = Ver::v;

   const PMEUnit pu = epme_unit;
   if CONSTEXPR (REUSE) {
      if CONSTEXPR (do_v) {
         if (vir_m) {
            auto size = bufferSize() * VirialBufferTraits::value;
            sumVirialBuffer(size, vir_em, vir_m);
         }
      }
   } else {
      cmpToFmp(pu, cmp, fmp);
      bool conv_vir_m = false;
      if CONSTEXPR (do_v) {
         gridMpole(pu, fmp);
         fftfront(pu);
         if (vir_m) {
            darray::zero(g::q0, bufferSize(), vir_m);
            pmeConv(pu, vir_m);
            auto size = bufferSize() * VirialBufferTraits::value;
            sumVirialBuffer(size, vir_em, vir_m);
            conv_vir_m = true;
         } else {
            pmeConv(pu, vir_em);
         }
         fftback(pu);
         fphiMpole(pu, fphi);
      } else {
         mpolePotential(pu, fmp, fphi);
      }
      fphiToCphi(pu, fphi, cphi);
      mpoleFphiProduced(pu, conv_vir_m);
   }

   auto& st = *pu;
   const int nfft1 = st.nfft1;
   const int nfft2 = st.nfft2;
   const int nfft3 = st.nfft3;
   const real f = electric / dielec;

   launch_k1b(g::s0, n, empoleEwaldRecipGeneric_cu1<do_e, do_g, do_v, CFLX>, //
      n, f, em, vir_em, demx, demy, demz, trqx, trqy, trqz, pot,             //
      cmp, fmp, cphi, fphi,                                                  //
      nfft1, nfft2, nfft3, TINKER_IMAGE_ARGS);
   // the reciprocal energy changes with the multipoles of the pyramid sites
   if CONSTEXPR (do_g)
      pyramidFieldDedu(PyrField::PHI, &cphi[0][0], nullptr, f);
}

// Multipole reciprocal energy and forces from the potential induce() left in
// fphi and cphi; the caller guarantees cmp and the coordinates are unchanged.
void empoleEwaldRecipReuse_cu(int vers)
{
   versDispatch<calc::V0, calc::V1, calc::V4, calc::V5, calc::V6>(vers, __func__,
      [](auto v) { empoleEwaldRecipGeneric_cu<decltype(v), 0, true>(); });
}

void empoleChgpenEwaldRecip_cu(int vers, int use_cf)
{
   if (use_cf)
      versDispatch<calc::V1, calc::V4, calc::V5, calc::V6>(
         vers, __func__, [](auto v) { empoleEwaldRecipGeneric_cu<decltype(v), 1>(); }, "CFLX must compute gradient.");
   else
      versDispatch<calc::V0, calc::V1, calc::V3, calc::V4, calc::V5, calc::V6>(vers, __func__,
         [](auto v) { empoleEwaldRecipGeneric_cu<decltype(v), 0>(); });
}
}
