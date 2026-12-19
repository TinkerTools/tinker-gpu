#pragma once
#include "ff/atom.h"
#include "ff/dlmda.h"
#include "ff/modamoeba.h"
#include "ff/modhippo.h"
#include "seq/emselfamoeba.h"
#include "seq/launch.h"

namespace tinker {
/// The multipole self energy of a lambda run, each site against itself taking
/// the scale of its own group pair, with its lambda derivatives. With \c CFLX
/// (HIPPO, AMOEBA+) also the charge flux potential of the self term at the
/// group's charge scale \c esc and, with the gradient lambda derivatives, its
/// lambda derivative in \c dlpot; without it \c esc, \c pot and \c dlpot go
/// unused.
template <class Ver, bool CFLX>
__global__
void empoleSelfDlmda_cu(CountBuffer restrict nem,
                        EnergyBuffer restrict em,
                        EnergyBuffer restrict demdl,
                        EnergyBuffer restrict d2emdl2,
                        const real (*restrict rpole)[10],
                        const int* restrict grp,
                        GrpScale esc,
                        GrpSelfScale ss,
                        real* restrict pot,
                        real* restrict dlpot,
                        int n,
                        real f,
                        real aewald)
{
   constexpr bool do_a = Ver::a;
   constexpr bool do_e = Ver::e;
   constexpr bool do_dl1 = Ver::e_dlmda1;
   constexpr bool do_dl2 = Ver::e_dlmda2;
   constexpr bool do_gdl = Ver::g_dlmda;

   real aewald_sq_2 = 2 * aewald * aewald;
   real fterm = -f * aewald * 0.5f * (real)(M_2_SQRTPI);

   for (int i = threadIdx.x + blockIdx.x * blockDim.x; i < n; i += blockDim.x * gridDim.x) {
      int offset = threadIdx.x + blockIdx.x * blockDim.x;
      int g = grp[i];
      if CONSTEXPR (do_e) {
         // a site against itself takes the scale of its own group pair
         real e = empoleSelfEnergyAtomI(i, rpole, fterm, aewald_sq_2);
         real dl = ss.dl[g], d2l = ss.d2l[g];
         if (dl != 0 or d2l != 0) {
            if CONSTEXPR (do_dl1)
               atomic_add(dl * e, demdl, offset);
            if CONSTEXPR (do_dl2)
               atomic_add(d2l * e, d2emdl2, offset);
         }
         atomic_add(ss.sc[g] * e, em, offset);
         if CONSTEXPR (do_a)
            atomic_add(1, nem, offset);
      }
      if CONSTEXPR (CFLX) {
         real cfl_term = 2 * fterm * rpole[i][MPL_PME_0];
         atomic_add(esc.s[g] * cfl_term, pot, i);
         if CONSTEXPR (do_gdl)
            atomic_add(esc.ds[g] * cfl_term, dlpot, i);
      }
   }
}

/// The AMOEBA multipole self energy of a lambda run into the multipole energy
/// and lambda buffers, with \c CFLX also its charge flux potential at the
/// electrostatic group scales.
template <class Ver, bool CFLX>
void empoleSelfDlmdaAmoeba(CountBuffer nem, EnergyBuffer em, real f, real aewald)
{
   real* p = CFLX ? pot : nullptr;
   real* dlp = (CFLX and Ver::g_dlmda) ? dlpot : nullptr;
   const GrpScale esc = CFLX ? grpScale(elam) : GrpScale{};
   launch_k1b(g::s0, n, empoleSelfDlmda_cu<Ver, CFLX>, //
              nem, em, demdl_buf, d2emdl2_buf, rpole, emGroup(), esc, grpSelfScale(elecPairScale()), p, dlp, n, f, aewald);
}
}
