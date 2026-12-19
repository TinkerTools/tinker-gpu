#include "ff/energy.h"
#include "ff/dlmda.h"
#include "ff/image.h"
#include "ff/modamoeba.h"
#include "ff/modhippo.h"
#include "ff/nblist.h"
#include "ff/pme.h"
#include "ff/pyramid.h"
#include "ff/switch.h"
#include "seq/pair_mpole.h"
#include "tool/error.h"
#include "tool/gpucard.h"

namespace tinker {
#define DEVICE_PTRS x, y, z, demx, demy, demz, rpole, nem, em, vir_em, trqx, trqy, trqz, pyrslot, pyrdm, pyrdedu, pot
template <class Ver, int CFLX, bool PYR>
static void empoleEwaldRealSelf_acc1()
{
   constexpr bool do_e = Ver::e;
   constexpr bool do_a = Ver::a;
   constexpr bool do_g = Ver::g;
   constexpr bool do_v = Ver::v;

   const real f = electric / dielec;

   const real off = switchOff(Switch::EWALD);
   const real off2 = off * off;
   // a pair with a dead group has no multipole or induced dipole;
   // grp is null when every group is live
   const int* grp = elecDeadGroups();
   const RdtMask live = elecLiveMask();
   const int maxnlst = mlist_unit->maxnlst;
   const auto* mlst = mlist_unit.deviceptr();

   auto bufsize = bufferSize();
   PairMPoleGrad pgrad;

   const PMEUnit pu = epme_unit;
   const real aewald = pu->aewald;
   const real aewald_sq_2 = 2 * aewald * aewald;
   const real fterm = -f * aewald * 0.5f * (real)(M_2_SQRTPI);

   MAYBE_UNUSED int GRID_DIM = gpuGridSize(BLOCK_DIM);
   #pragma acc parallel async num_gangs(GRID_DIM) vector_length(BLOCK_DIM)\
               present(lvec1,lvec2,lvec3,recipa,recipb,recipc)\
               deviceptr(DEVICE_PTRS,grp,mlst)
   #pragma acc loop gang independent
   for (int i = 0; i < n; ++i) {
      const int gi = grp ? grp[i] : 0; // read once, not hoisted past the null check
      real xi = x[i];
      real yi = y[i];
      real zi = z[i];
      real ci = rpole[i][MPL_PME_0];
      real dix = rpole[i][MPL_PME_X];
      real diy = rpole[i][MPL_PME_Y];
      real diz = rpole[i][MPL_PME_Z];
      real qixx = rpole[i][MPL_PME_XX];
      real qixy = rpole[i][MPL_PME_XY];
      real qixz = rpole[i][MPL_PME_XZ];
      real qiyy = rpole[i][MPL_PME_YY];
      real qiyz = rpole[i][MPL_PME_YZ];
      real qizz = rpole[i][MPL_PME_ZZ];
      MAYBE_UNUSED grad_prec gxi = 0, gyi = 0, gzi = 0;
      MAYBE_UNUSED grad_prec txi = 0, tyi = 0, tzi = 0;

      int nmlsti = mlst->nlst[i];
      int base = i * maxnlst;
      // the dE/du of site i, summed over the pairs as its force
      MAYBE_UNUSED const real* dmi = PYR ? pyrDmOf(pyrdm, pyrslot[i]) : nullptr;
      MAYBE_UNUSED real dusi = 0;
      MAYBE_UNUSED real poti = 0;
      #pragma acc loop vector independent private(pgrad)\
                  reduction(+:gxi,gyi,gzi,txi,tyi,tzi,dusi,poti)
      for (int kk = 0; kk < nmlsti; ++kk) {
         int offset = (kk + i * n) & (bufsize - 1);
         int k = mlst->lst[base + kk];
         real xr = x[k] - xi;
         real yr = y[k] - yi;
         real zr = z[k] - zi;

         real r2 = image2(xr, yr, zr);
         if (r2 <= off2 and (not grp or grpPairLive(live, gi, grp[k]))) {
            MAYBE_UNUSED real e;
            const real* dmk = PYR ? pyrDmOf(pyrdm, pyrslot[k]) : nullptr;
            real dui = 0, duk = 0;
            MAYBE_UNUSED real pota, potb;
            pair_mpole<do_e, do_g, EWALD, CFLX, PYR>(r2, xr, yr, zr, 1,    //
               ci, dix, diy, diz, qixx, qixy, qixz, qiyy, qiyz, qizz, //
               rpole[k][MPL_PME_0], rpole[k][MPL_PME_X], rpole[k][MPL_PME_Y], rpole[k][MPL_PME_Z], rpole[k][MPL_PME_XX],
               rpole[k][MPL_PME_XY], rpole[k][MPL_PME_XZ], rpole[k][MPL_PME_YY], rpole[k][MPL_PME_YZ],
               rpole[k][MPL_PME_ZZ], //
               f, aewald, e, pgrad, dmi, dmk, &dui, &duk, &pota, &potb);
            if CONSTEXPR (CFLX) {
               poti += pota;
               atomic_add(potb, pot, k);
            }
            // the derivatives of the energy with the pyramidality of either
            // site, the one of i summed over its neighbors
            if CONSTEXPR (PYR) {
               dusi += dui;
               if (dmk)
                  atomic_add(duk, pyrdedu, k);
            }

            if CONSTEXPR (do_a)
               if (e != 0)
                  atomic_add(1, nem, offset);
            if CONSTEXPR (do_e)
               atomic_add(e, em, offset);
            if CONSTEXPR (do_g) {
               gxi += floatTo<grad_prec>(pgrad.frcx);
               gyi += floatTo<grad_prec>(pgrad.frcy);
               gzi += floatTo<grad_prec>(pgrad.frcz);
               atomic_add(-pgrad.frcx, demx, k);
               atomic_add(-pgrad.frcy, demy, k);
               atomic_add(-pgrad.frcz, demz, k);

               txi += floatTo<grad_prec>(pgrad.ttmi[0]);
               tyi += floatTo<grad_prec>(pgrad.ttmi[1]);
               tzi += floatTo<grad_prec>(pgrad.ttmi[2]);
               atomic_add(pgrad.ttmk[0], trqx, k);
               atomic_add(pgrad.ttmk[1], trqy, k);
               atomic_add(pgrad.ttmk[2], trqz, k);

               // virial

               if CONSTEXPR (do_v) {
                  real vxx = -xr * pgrad.frcx;
                  real vxy = -0.5f * (yr * pgrad.frcx + xr * pgrad.frcy);
                  real vxz = -0.5f * (zr * pgrad.frcx + xr * pgrad.frcz);
                  real vyy = -yr * pgrad.frcy;
                  real vyz = -0.5f * (zr * pgrad.frcy + yr * pgrad.frcz);
                  real vzz = -zr * pgrad.frcz;

                  atomic_add(vxx, vxy, vxz, vyy, vyz, vzz, vir_em, offset);
               } // end if (do_v)
            }    // end if (do_g)
         }       // end if (r2 <= off2)
      }          // end for (int kk)
      if CONSTEXPR (PYR) {
         if (dmi)
            atomic_add(dusi, pyrdedu, i);
      }
      if CONSTEXPR (CFLX)
         atomic_add(poti, pot, i);

      if CONSTEXPR (do_g) {
         atomic_add(gxi, demx, i);
         atomic_add(gyi, demy, i);
         atomic_add(gzi, demz, i);
         atomic_add(toFloatGrad<real>(txi), trqx, i);
         atomic_add(toFloatGrad<real>(tyi), trqy, i);
         atomic_add(toFloatGrad<real>(tzi), trqz, i);
      }

      // compute the self-energy part of the Ewald summation

      real cii = ci * ci;
      real dii = dix * dix + diy * diy + diz * diz;
      real qii = 2 * (qixy * qixy + qixz * qixz + qiyz * qiyz) + qixx * qixx + qiyy * qiyy + qizz * qizz;

      if CONSTEXPR (do_e) {
         int offset = i & (bufsize - 1);
         real e = fterm * (cii + aewald_sq_2 * (dii / 3 + 2 * aewald_sq_2 * qii * (real)0.2));
         atomic_add(e, em, offset);
         if CONSTEXPR (do_a)
            atomic_add(1, nem, offset);
      } // end if (do_e)
      // the self energy adds 2 fterm ci to the flux potential (empole1.f)
      if CONSTEXPR (CFLX)
         atomic_add(2 * fterm * ci, pot, i);
   }    // end for (int i)

   #pragma acc parallel async\
               present(lvec1,lvec2,lvec3,recipa,recipb,recipc)\
               deviceptr(DEVICE_PTRS,grp,mexclude,mexclude_scale)
   #pragma acc loop independent private(pgrad)
   for (int ii = 0; ii < nmexclude; ++ii) {
      int offset = ii & (bufsize - 1);

      int i = mexclude[ii][0];
      int k = mexclude[ii][1];
      real mscale = mexclude_scale[ii] - 1;

      real xi = x[i];
      real yi = y[i];
      real zi = z[i];
      real ci = rpole[i][MPL_PME_0];
      real dix = rpole[i][MPL_PME_X];
      real diy = rpole[i][MPL_PME_Y];
      real diz = rpole[i][MPL_PME_Z];
      real qixx = rpole[i][MPL_PME_XX];
      real qixy = rpole[i][MPL_PME_XY];
      real qixz = rpole[i][MPL_PME_XZ];
      real qiyy = rpole[i][MPL_PME_YY];
      real qiyz = rpole[i][MPL_PME_YZ];
      real qizz = rpole[i][MPL_PME_ZZ];

      real xr = x[k] - xi;
      real yr = y[k] - yi;
      real zr = z[k] - zi;

      real r2 = image2(xr, yr, zr);
      if (r2 <= off2 and (not grp or grpPairLive(live, grp[i], grp[k]))) {
         MAYBE_UNUSED real e;
         const real* dmi = PYR ? pyrDmOf(pyrdm, pyrslot[i]) : nullptr;
         const real* dmk = PYR ? pyrDmOf(pyrdm, pyrslot[k]) : nullptr;
         real dui = 0, duk = 0;
         MAYBE_UNUSED real pota, potb;
         pair_mpole<do_e, do_g, NON_EWALD, CFLX, PYR>(                  //
            r2, xr, yr, zr, mscale,                                //
            ci, dix, diy, diz, qixx, qixy, qixz, qiyy, qiyz, qizz, //
            rpole[k][MPL_PME_0], rpole[k][MPL_PME_X], rpole[k][MPL_PME_Y], rpole[k][MPL_PME_Z], rpole[k][MPL_PME_XX],
            rpole[k][MPL_PME_XY], rpole[k][MPL_PME_XZ], rpole[k][MPL_PME_YY], rpole[k][MPL_PME_YZ],
            rpole[k][MPL_PME_ZZ], //
            f, 0, e, pgrad, dmi, dmk, &dui, &duk, &pota, &potb);
         if CONSTEXPR (CFLX) {
            atomic_add(pota, pot, i);
            atomic_add(potb, pot, k);
         }
         // the derivatives of the energy with the pyramidality of either site
         if CONSTEXPR (PYR) {
            if (dmi)
               atomic_add(dui, pyrdedu, i);
            if (dmk)
               atomic_add(duk, pyrdedu, k);
         }

         if CONSTEXPR (do_a) {
            if (mscale == -1 and e != 0)
               atomic_add(-1, nem, offset);
         }
         if CONSTEXPR (do_e)
            atomic_add(e, em, offset);
         if CONSTEXPR (do_g) {
            atomic_add(pgrad.frcx, demx, i);
            atomic_add(pgrad.frcy, demy, i);
            atomic_add(pgrad.frcz, demz, i);
            atomic_add(-pgrad.frcx, demx, k);
            atomic_add(-pgrad.frcy, demy, k);
            atomic_add(-pgrad.frcz, demz, k);

            atomic_add(pgrad.ttmi[0], trqx, i);
            atomic_add(pgrad.ttmi[1], trqy, i);
            atomic_add(pgrad.ttmi[2], trqz, i);
            atomic_add(pgrad.ttmk[0], trqx, k);
            atomic_add(pgrad.ttmk[1], trqy, k);
            atomic_add(pgrad.ttmk[2], trqz, k);

            // virial

            if CONSTEXPR (do_v) {
               real vxx = -xr * pgrad.frcx;
               real vxy = -0.5f * (yr * pgrad.frcx + xr * pgrad.frcy);
               real vxz = -0.5f * (zr * pgrad.frcx + xr * pgrad.frcz);
               real vyy = -yr * pgrad.frcy;
               real vyz = -0.5f * (zr * pgrad.frcy + yr * pgrad.frcz);
               real vzz = -zr * pgrad.frcz;

               atomic_add(vxx, vxy, vxz, vyy, vyz, vzz, vir_em, offset);
            } // end if (do_v)
         }    // end if (do_g)
      }
   }
}

// the pyramid variant only where a gradient is taken
template <class Ver, int CFLX>
static void empoleEwaldRealSelf_acc2()
{
   bool pyr =
      pyramidVariant<Ver>([](auto pyrtag) { empoleEwaldRealSelf_acc1<Ver, CFLX, decltype(pyrtag)::value>(); });
   // the Ewald self energy depends on the multipoles of the sites
   if (pyr)
      pyramidMpoleSelfDedu(electric / dielec, epme_unit->aewald, 1);
}

// Only the versions with a gradient have a charge flux variant.
void empoleEwaldRealSelf_acc(int vers, int use_cf)
{
   if (use_cf) {
      if (vers == calc::v1)
         empoleEwaldRealSelf_acc2<calc::V1, 1>();
      else if (vers == calc::v4)
         empoleEwaldRealSelf_acc2<calc::V4, 1>();
      else if (vers == calc::v5)
         empoleEwaldRealSelf_acc2<calc::V5, 1>();
      else if (vers == calc::v6)
         empoleEwaldRealSelf_acc2<calc::V6, 1>();
      else
         TINKER_THROW("CFLX must compute gradient.");
   } else {
      if (vers == calc::v0)
         empoleEwaldRealSelf_acc2<calc::V0, 0>();
      else if (vers == calc::v1)
         empoleEwaldRealSelf_acc2<calc::V1, 0>();
      else if (vers == calc::v3)
         empoleEwaldRealSelf_acc2<calc::V3, 0>();
      else if (vers == calc::v4)
         empoleEwaldRealSelf_acc2<calc::V4, 0>();
      else if (vers == calc::v5)
         empoleEwaldRealSelf_acc2<calc::V5, 0>();
      else if (vers == calc::v6)
         empoleEwaldRealSelf_acc2<calc::V6, 0>();
   }
}
}
