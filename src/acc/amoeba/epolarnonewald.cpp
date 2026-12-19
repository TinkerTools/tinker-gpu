#include "ff/atom.h"
#include "ff/dlmda.h"
#include "ff/image.h"
#include "ff/modamoeba.h"
#include "ff/modhippo.h"
#include "ff/nblist.h"
#include "ff/pyramid.h"
#include "ff/switch.h"
#include "seq/pair_polar.h"
#include "tool/error.h"
#include "tool/gpucard.h"
#include <tinker/detail/extfld.hh>

namespace tinker {
void polarState_acc(RdtMask mask, const int* group, real factor, bool expol, real* prepep, const real* prepeporig)
{
   constexpr real polmin = 1.0e-16;
   unsigned active_mask = static_cast<unsigned>(mask);
   unsigned env = static_cast<unsigned>(RdtMask::ENV);
   unsigned liga = static_cast<unsigned>(RdtMask::LIGA);
   unsigned ligb = static_cast<unsigned>(RdtMask::LIGB);
   #pragma acc parallel loop independent async deviceptr(polarity,polarity_inv,polarityorig,group,prepep,prepeporig)
   for (int i = 0; i < n; ++i) {
      unsigned atom_mask = env;
      if (group[i] == 1)
         atom_mask = liga;
      else if (group[i] == 2)
         atom_mask = ligb;

      real pol = (active_mask & atom_mask) ? polarityorig[i] : real(0);

      if (atom_mask != env)
         pol *= factor;
      polarity[i] = pol;
      polarity_inv[i] = real(1) / (pol > polmin ? pol : polmin);

      // the exchange polarization size follows the polarizability
      if (expol) {
         real siz = (active_mask & atom_mask) ? prepeporig[i] : real(0);
         if (atom_mask != env)
            siz *= factor;
         prepep[i] = siz;
      }
   }
}

void epolar0DotProd_acc(const real (*gpu_uind)[3], const real (*gpu_udirp)[3], EnergyBuffer eout)
{
   const real f = -0.5 * electric / dielec;

   auto bufsize = bufferSize();

   #pragma acc parallel loop independent async\
               deviceptr(eout,gpu_uind,gpu_udirp,polarity_inv)
   for (int i = 0; i < n; ++i) {
      int offset = i & (bufsize - 1);
      real e = polarity_inv[i]
         * (gpu_uind[i][0] * gpu_udirp[i][0] + gpu_uind[i][1] * gpu_udirp[i][1] + gpu_uind[i][2] * gpu_udirp[i][2]);
      atomic_add(f * e, eout, offset);
   }
}

void epolarPairwiseExtfield_acc(const real (*uind)[3])
{
   const real f = -0.5 * electric / dielec;

   auto bufsize = bufferSize();

   real ex1 = extfld::texfld[0];
   real ex2 = extfld::texfld[1];
   real ex3 = extfld::texfld[2];

   #pragma acc parallel loop independent async deviceptr(ep,nep,uind)
   for (int i = 0; i < n; ++i) {
      int offset = i & (bufsize - 1);
      real e = uind[i][0] * ex1 + uind[i][1] * ex2 + uind[i][2] * ex3;
      atomic_add(f * e, ep, offset);
      if (e != 0)
         atomic_add(1, nep, offset);
   }
}
}

namespace tinker {
#define POLAR_DPTRS \
   x, y, z, depx, depy, depz, rpole, pdamp, uind, uinp, nep, ep, vir_ep, ufld, dufld, jpolar, thlval, pot
template <class Ver, int CFLX>
static void epolarNonEwald_acc1(const real (*uind)[3], const real (*uinp)[3])
{
   constexpr bool do_e = Ver::e;
   constexpr bool do_a = Ver::a;
   constexpr bool do_g = Ver::g;
   constexpr bool do_v = Ver::v;

   if CONSTEXPR (do_g)
      darray::zero(g::q0, n, ufld, dufld);

   const real off = switchOff(Switch::MPOLE);
   const real off2 = off * off;
   // a pair with a dead group has no multipole or induced dipole;
   // grp is null when every group is live
   const int* grp = elecDeadGroups();
   const RdtMask live = elecLiveMask();
   const int maxnlst = mlist_unit->maxnlst;
   const auto* mlst = mlist_unit.deviceptr();

   auto bufsize = bufferSize();
   PairPolarGrad pgrad;

   const real f = 0.5 * electric / dielec;

   MAYBE_UNUSED int GRID_DIM = gpuGridSize(BLOCK_DIM);
   #pragma acc parallel async num_gangs(GRID_DIM) vector_length(BLOCK_DIM)\
               present(lvec1,lvec2,lvec3,recipa,recipb,recipc)\
               deviceptr(POLAR_DPTRS,grp,mlst)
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
      real uix = uind[i][0];
      real uiy = uind[i][1];
      real uiz = uind[i][2];
      real pdi = pdamp[i];
      int jpi = jpolar[i];
      real uixp = 0, uiyp = 0, uizp = 0;
      if CONSTEXPR (do_g) {
         uixp = uinp[i][0];
         uiyp = uinp[i][1];
         uizp = uinp[i][2];
      }
      grad_prec gxi = 0, gyi = 0, gzi = 0;
      grad_prec txi = 0, tyi = 0, tzi = 0;
      grad_prec du0 = 0, du1 = 0, du2 = 0, du3 = 0, du4 = 0, du5 = 0;
      MAYBE_UNUSED real poti = 0;

      int nmlsti = mlst->nlst[i];
      int base = i * maxnlst;
      #pragma acc loop vector independent private(pgrad)\
                  reduction(+:gxi,gyi,gzi,txi,tyi,tzi,du0,du1,du2,du3,du4,du5,poti)
      for (int kk = 0; kk < nmlsti; ++kk) {
         int offset = kk & (bufsize - 1);
         int k = mlst->lst[base + kk];
         real xr = x[k] - xi;
         real yr = y[k] - yi;
         real zr = z[k] - zi;

         real r2 = image2(xr, yr, zr);
         if (r2 <= off2 and (not grp or grpPairLive(live, gi, grp[k]))) {
            real ck = rpole[k][MPL_PME_0];
            real dkx = rpole[k][MPL_PME_X];
            real dky = rpole[k][MPL_PME_Y];
            real dkz = rpole[k][MPL_PME_Z];
            real qkxx = rpole[k][MPL_PME_XX];
            real qkxy = rpole[k][MPL_PME_XY];
            real qkxz = rpole[k][MPL_PME_XZ];
            real qkyy = rpole[k][MPL_PME_YY];
            real qkyz = rpole[k][MPL_PME_YZ];
            real qkzz = rpole[k][MPL_PME_ZZ];
            real ukx = uind[k][0];
            real uky = uind[k][1];
            real ukz = uind[k][2];
            real ukxp = 0, ukyp = 0, ukzp = 0;
            if CONSTEXPR (do_g) {
               ukxp = uinp[k][0];
               ukyp = uinp[k][1];
               ukzp = uinp[k][2];
            }

            MAYBE_UNUSED real e, edamp, pota, potb;
            int jpk = jpolar[k];
            real pga = thlval[njpolar * jpi + jpk];
            pair_polar<do_e, do_a, do_g, NON_EWALD, CFLX>(                                                                //
               r2, xr, yr, zr, 1, 1, 1,                                                                               //
               ci, dix, diy, diz, qixx, qixy, qixz, qiyy, qiyz, qizz, uix, uiy, uiz, uixp, uiyp, uizp, pdi, pga,      //
               ck, dkx, dky, dkz, qkxx, qkxy, qkxz, qkyy, qkyz, qkzz, ukx, uky, ukz, ukxp, ukyp, ukzp, pdamp[k],      //
               f, 0, e, edamp, pgrad, &pota, &potb);
            if CONSTEXPR (CFLX) {
               poti += pota;
               atomic_add(potb, pot, k);
            }

            if CONSTEXPR (do_a)
               if (edamp != 0)
                  atomic_add(1, nep, offset);
            if CONSTEXPR (do_e)
               atomic_add(e, ep, offset);
            if CONSTEXPR (do_g) {
               gxi += floatTo<grad_prec>(pgrad.frcx);
               gyi += floatTo<grad_prec>(pgrad.frcy);
               gzi += floatTo<grad_prec>(pgrad.frcz);
               atomic_add(-pgrad.frcx, depx, k);
               atomic_add(-pgrad.frcy, depy, k);
               atomic_add(-pgrad.frcz, depz, k);

               txi += floatTo<grad_prec>(pgrad.ufldi[0]);
               tyi += floatTo<grad_prec>(pgrad.ufldi[1]);
               tzi += floatTo<grad_prec>(pgrad.ufldi[2]);
               atomic_add(pgrad.ufldk[0], &ufld[k][0]);
               atomic_add(pgrad.ufldk[1], &ufld[k][1]);
               atomic_add(pgrad.ufldk[2], &ufld[k][2]);

               du0 += floatTo<grad_prec>(pgrad.dufldi[0]);
               du1 += floatTo<grad_prec>(pgrad.dufldi[1]);
               du2 += floatTo<grad_prec>(pgrad.dufldi[2]);
               du3 += floatTo<grad_prec>(pgrad.dufldi[3]);
               du4 += floatTo<grad_prec>(pgrad.dufldi[4]);
               du5 += floatTo<grad_prec>(pgrad.dufldi[5]);
               atomic_add(pgrad.dufldk[0], &dufld[k][0]);
               atomic_add(pgrad.dufldk[1], &dufld[k][1]);
               atomic_add(pgrad.dufldk[2], &dufld[k][2]);
               atomic_add(pgrad.dufldk[3], &dufld[k][3]);
               atomic_add(pgrad.dufldk[4], &dufld[k][4]);
               atomic_add(pgrad.dufldk[5], &dufld[k][5]);

               if CONSTEXPR (do_v) {
                  real vxx = -xr * pgrad.frcx;
                  real vxy = -0.5f * (yr * pgrad.frcx + xr * pgrad.frcy);
                  real vxz = -0.5f * (zr * pgrad.frcx + xr * pgrad.frcz);
                  real vyy = -yr * pgrad.frcy;
                  real vyz = -0.5f * (zr * pgrad.frcy + yr * pgrad.frcz);
                  real vzz = -zr * pgrad.frcz;

                  atomic_add(vxx, vxy, vxz, vyy, vyz, vzz, vir_ep, offset);
               }
            }
         }
      } // end for (int kk)
      if CONSTEXPR (CFLX)
         atomic_add(poti, pot, i);

      if CONSTEXPR (do_g) {
         atomic_add(gxi, depx, i);
         atomic_add(gyi, depy, i);
         atomic_add(gzi, depz, i);
         atomic_add(toFloatGrad<real>(txi), &ufld[i][0]);
         atomic_add(toFloatGrad<real>(tyi), &ufld[i][1]);
         atomic_add(toFloatGrad<real>(tzi), &ufld[i][2]);
         atomic_add(toFloatGrad<real>(du0), &dufld[i][0]);
         atomic_add(toFloatGrad<real>(du1), &dufld[i][1]);
         atomic_add(toFloatGrad<real>(du2), &dufld[i][2]);
         atomic_add(toFloatGrad<real>(du3), &dufld[i][3]);
         atomic_add(toFloatGrad<real>(du4), &dufld[i][4]);
         atomic_add(toFloatGrad<real>(du5), &dufld[i][5]);
      }
   } // end for (int i)

   #pragma acc parallel async\
               present(lvec1,lvec2,lvec3,recipa,recipb,recipc)\
               deviceptr(POLAR_DPTRS,grp,dpuexclude,dpuexclude_scale)
   #pragma acc loop independent private(pgrad)
   for (int ii = 0; ii < ndpuexclude; ++ii) {
      int offset = ii & (bufsize - 1);

      int i = dpuexclude[ii][0];
      int k = dpuexclude[ii][1];
      real dscale = dpuexclude_scale[ii][0] - 1;
      real pscale = dpuexclude_scale[ii][1] - 1;
      real uscale = dpuexclude_scale[ii][2] - 1;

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
      real uix = uind[i][0];
      real uiy = uind[i][1];
      real uiz = uind[i][2];
      real pdi = pdamp[i];
      int jpi = jpolar[i];
      real uixp = 0, uiyp = 0, uizp = 0;
      if CONSTEXPR (do_g) {
         uixp = uinp[i][0];
         uiyp = uinp[i][1];
         uizp = uinp[i][2];
      }

      real xr = x[k] - xi;
      real yr = y[k] - yi;
      real zr = z[k] - zi;

      real r2 = image2(xr, yr, zr);
      if (r2 <= off2 and (not grp or grpPairLive(live, grp[i], grp[k]))) {
         real ck = rpole[k][MPL_PME_0];
         real dkx = rpole[k][MPL_PME_X];
         real dky = rpole[k][MPL_PME_Y];
         real dkz = rpole[k][MPL_PME_Z];
         real qkxx = rpole[k][MPL_PME_XX];
         real qkxy = rpole[k][MPL_PME_XY];
         real qkxz = rpole[k][MPL_PME_XZ];
         real qkyy = rpole[k][MPL_PME_YY];
         real qkyz = rpole[k][MPL_PME_YZ];
         real qkzz = rpole[k][MPL_PME_ZZ];
         real ukx = uind[k][0];
         real uky = uind[k][1];
         real ukz = uind[k][2];
         real ukxp = 0, ukyp = 0, ukzp = 0;
         if CONSTEXPR (do_g) {
            ukxp = uinp[k][0];
            ukyp = uinp[k][1];
            ukzp = uinp[k][2];
         }

         MAYBE_UNUSED real e, edamp, pota, potb;
         int jpk = jpolar[k];
         real pga = thlval[njpolar * jpi + jpk];
         pair_polar<do_e, do_a, do_g, NON_EWALD, CFLX>(                                                                //
            r2, xr, yr, zr, dscale, pscale, uscale,                                                                //
            ci, dix, diy, diz, qixx, qixy, qixz, qiyy, qiyz, qizz, uix, uiy, uiz, uixp, uiyp, uizp, pdi, pga,      //
            ck, dkx, dky, dkz, qkxx, qkxy, qkxz, qkyy, qkyz, qkzz, ukx, uky, ukz, ukxp, ukyp, ukzp, pdamp[k],      //
            f, 0, e, edamp, pgrad, &pota, &potb);
         if CONSTEXPR (CFLX) {
            atomic_add(pota, pot, i);
            atomic_add(potb, pot, k);
         }

         if CONSTEXPR (do_a)
            if (pscale == -1 and edamp != 0)
               atomic_add(-1, nep, offset);
         if CONSTEXPR (do_e)
            atomic_add(e, ep, offset);

         if CONSTEXPR (do_g) {
            atomic_add(pgrad.frcx, depx, i);
            atomic_add(pgrad.frcy, depy, i);
            atomic_add(pgrad.frcz, depz, i);
            atomic_add(-pgrad.frcx, depx, k);
            atomic_add(-pgrad.frcy, depy, k);
            atomic_add(-pgrad.frcz, depz, k);

            atomic_add(pgrad.ufldi[0], &ufld[i][0]);
            atomic_add(pgrad.ufldi[1], &ufld[i][1]);
            atomic_add(pgrad.ufldi[2], &ufld[i][2]);
            atomic_add(pgrad.ufldk[0], &ufld[k][0]);
            atomic_add(pgrad.ufldk[1], &ufld[k][1]);
            atomic_add(pgrad.ufldk[2], &ufld[k][2]);

            atomic_add(pgrad.dufldi[0], &dufld[i][0]);
            atomic_add(pgrad.dufldi[1], &dufld[i][1]);
            atomic_add(pgrad.dufldi[2], &dufld[i][2]);
            atomic_add(pgrad.dufldi[3], &dufld[i][3]);
            atomic_add(pgrad.dufldi[4], &dufld[i][4]);
            atomic_add(pgrad.dufldi[5], &dufld[i][5]);
            atomic_add(pgrad.dufldk[0], &dufld[k][0]);
            atomic_add(pgrad.dufldk[1], &dufld[k][1]);
            atomic_add(pgrad.dufldk[2], &dufld[k][2]);
            atomic_add(pgrad.dufldk[3], &dufld[k][3]);
            atomic_add(pgrad.dufldk[4], &dufld[k][4]);
            atomic_add(pgrad.dufldk[5], &dufld[k][5]);

            if CONSTEXPR (do_v) {
               real vxx = -xr * pgrad.frcx;
               real vxy = -0.5f * (yr * pgrad.frcx + xr * pgrad.frcy);
               real vxz = -0.5f * (zr * pgrad.frcx + xr * pgrad.frcz);
               real vyy = -yr * pgrad.frcy;
               real vyz = -0.5f * (zr * pgrad.frcy + yr * pgrad.frcz);
               real vzz = -zr * pgrad.frcz;

               atomic_add(vxx, vxy, vxz, vyy, vyz, vzz, vir_ep, offset);
            }
         }
      }
   }

   // torque

   if CONSTEXPR (do_g) {
      #pragma acc parallel loop independent async\
                  deviceptr(rpole,trqx,trqy,trqz,ufld,dufld)
      for (int i = 0; i < n; ++i) {
         real dix = rpole[i][MPL_PME_X];
         real diy = rpole[i][MPL_PME_Y];
         real diz = rpole[i][MPL_PME_Z];
         real qixx = rpole[i][MPL_PME_XX];
         real qixy = rpole[i][MPL_PME_XY];
         real qixz = rpole[i][MPL_PME_XZ];
         real qiyy = rpole[i][MPL_PME_YY];
         real qiyz = rpole[i][MPL_PME_YZ];
         real qizz = rpole[i][MPL_PME_ZZ];

         real tep1 = diz * ufld[i][1] - diy * ufld[i][2] + qixz * dufld[i][1] - qixy * dufld[i][3]
            + 2 * qiyz * (dufld[i][2] - dufld[i][5]) + (qizz - qiyy) * dufld[i][4];
         real tep2 = dix * ufld[i][2] - diz * ufld[i][0] - qiyz * dufld[i][1] + qixy * dufld[i][4]
            + 2 * qixz * (dufld[i][5] - dufld[i][0]) + (qixx - qizz) * dufld[i][3];
         real tep3 = diy * ufld[i][0] - dix * ufld[i][1] + qiyz * dufld[i][3] - qixz * dufld[i][4]
            + 2 * qixy * (dufld[i][0] - dufld[i][2]) + (qiyy - qixx) * dufld[i][1];

         trqx[i] += tep1;
         trqy[i] += tep2;
         trqz[i] += tep3;
      }
      // the induced dipole energy changes with the multipoles of the sites
      pyramidFieldDedu(PyrField::UFLD, &ufld[0][0], &dufld[0][0], 1);
   }
}

void epolarNonEwald_acc(int vers, int use_cf, const real (*uind)[3], const real (*uinp)[3])
{
   // only the versions with a gradient have a charge flux variant
   if (use_cf) {
      if (vers == calc::v1)
         epolarNonEwald_acc1<calc::V1, 1>(uind, uinp);
      else if (vers == calc::v4)
         epolarNonEwald_acc1<calc::V4, 1>(uind, uinp);
      else if (vers == calc::v5)
         epolarNonEwald_acc1<calc::V5, 1>(uind, uinp);
      else if (vers == calc::v6)
         epolarNonEwald_acc1<calc::V6, 1>(uind, uinp);
      else
         TINKER_THROW("CFLX must compute gradient.");
   } else if (vers == calc::v0) {
      epolarNonEwald_acc1<calc::V0, 0>(uind, uinp);
   } else if (vers == calc::v1) {
      epolarNonEwald_acc1<calc::V1, 0>(uind, uinp);
   } else if (vers == calc::v3) {
      epolarNonEwald_acc1<calc::V3, 0>(uind, uinp);
   } else if (vers == calc::v4) {
      epolarNonEwald_acc1<calc::V4, 0>(uind, uinp);
   } else if (vers == calc::v5) {
      epolarNonEwald_acc1<calc::V5, 0>(uind, uinp);
   } else if (vers == calc::v6) {
      epolarNonEwald_acc1<calc::V6, 0>(uind, uinp);
   }
}
}
