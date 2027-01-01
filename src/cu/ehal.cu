#include "ff/dlmda.h"
#include "ff/evdw.h"
#include "ff/image.h"
#include "ff/potent.h"
#include "ff/spatial.h"
#include "ff/switch.h"
#include "math/switch.h"
#include "seq/add.h"
#include "seq/launch.h"
#include "seq/pair_hal.h"
#include "seq/pair_vlambda.h"
#include "seq/tilepairs.h"
#include "seq/triangle.h"
#include "tool/cudalib.h"
#include "tool/error.h"
#include <cmath>

namespace tinker {
__global__
void ehalReduceXyz_cu1(int n, const int* restrict ired, const real* restrict kred, const real* restrict x,
   const real* restrict y, const real* restrict z, real* restrict xred, real* restrict yred, real* restrict zred)
{
   for (int i = ITHREAD; i < n; i += STRIDE) {
      auto iv = ired[i];
      auto rdn = kred[i];
      auto xi = x[i], xiv = x[iv];
      auto yi = y[i], yiv = y[iv];
      auto zi = z[i], ziv = z[iv];
      xred[i] = rdn * (xi - xiv) + xiv;
      yred[i] = rdn * (yi - yiv) + yiv;
      zred[i] = rdn * (zi - ziv) + ziv;
   }
}

void ehalReduceXyz_cu()
{
   launch_k1s(g::s0, n, ehalReduceXyz_cu1, n, ired, kred, x, y, z, xred, yred, zred);
}

__global__
void ehalResolveGradient_cu1(int n, const int* restrict ired, const real* restrict kred,
   const grad_prec* restrict gxred, const grad_prec* restrict gyred, const grad_prec* restrict gzred,
   grad_prec* restrict devx, grad_prec* restrict devy, grad_prec* restrict devz)
{
   for (int ii = ITHREAD; ii < n; ii += STRIDE) {
      auto grx = gxred[ii];
      auto gry = gyred[ii];
      auto grz = gzred[ii];
      auto iv = ired[ii];
      if (ii == iv) {
         atomic_add(grx, devx, ii);
         atomic_add(gry, devy, ii);
         atomic_add(grz, devz, ii);
      } else {
         auto fx = toFloatGrad<real>(grx);
         auto fy = toFloatGrad<real>(gry);
         auto fz = toFloatGrad<real>(grz);
         auto redii = kred[ii];
         auto rediv = 1 - redii;
         atomic_add(fx * redii, devx, ii);
         atomic_add(fy * redii, devy, ii);
         atomic_add(fz * redii, devz, ii);
         atomic_add(fx * rediv, devx, iv);
         atomic_add(fy * rediv, devy, iv);
         atomic_add(fz * rediv, devz, iv);
      }
   }
}

void ehalResolveGradient_cu(const grad_prec* gxred, const grad_prec* gyred, const grad_prec* gzred, grad_prec* devx,
   grad_prec* devy, grad_prec* devz)
{
   launch_k1s(g::s0, n, ehalResolveGradient_cu1, //
      n, ired, kred, gxred, gyred, gzred, devx, devy, devz);
}
}

namespace tinker {
// The van der Waals kernel for the forces takes long, and next to it the solver for the induced dipoles launches many
// short ones, which leave much of the device idle in between. So this kernel runs on a stream of a lower priority until
// ehalFinish_cu(), when all other terms have been launched.
static bool ehal_aside = false;

// the default gamma and delta, folded into the arithmetic; the others are
// refused (unsupportedData)
#define GHAL (real)0.12
#define DHAL (real)0.07
#include "ehal_cu1.cc"

template <class Ver>
static void ehal_cu3()
{
   constexpr bool do_g = Ver::g;
   constexpr bool do_gdl = Ver::g_dlmda;
   constexpr bool dodl = lmdaDodl(Ver::value);

   const auto& st = *vspatial_v2_unit;
   const real cut = switchCut(Switch::VDW);
   const real off = switchOff(Switch::VDW);

   // A relative calculation labels atoms by ligand group; ligand 2 couples as
   // the complement of vlambda.
   const int* grp = emGroup();
   // The soft core terms, taken here once instead of per pair.
   SoftCoreLmda lp1, lp2;
   grpSoftCores(halSoft, dodl, lp1, lp2);

   if CONSTEXPR (do_g) {
      darray::zero(g::q0, n, gxred, gyred, gzred);
      if CONSTEXPR (do_gdl)
         darray::zero(g::q0, n, gxred_dlmda, gyred_dlmda, gzred_dlmda);
   }

   ehal_aside = do_g and not dodl and g::slow and not(rc_flag & calc::analyz);
   const cudaStream_t stream = ehal_aside ? g::slow : g::s0;
   // Short blocks soon make room for those of a higher priority. The buffers of the energy and the virial are only
   // large enough for the usual grid.
   const int nshort = ehal_aside and not Ver::e and not Ver::v ? 8 : 1;
   if (ehal_aside) {
      check_rt(cudaEventRecord(slow_event_start, g::s0));
      check_rt(cudaStreamWaitEvent(g::slow, slow_event_start, 0));
   }

   // only a mutation, or the lambda derivatives, pay for the soft core
   const bool mutated = use(Potent::MUTATE);

   boxShapeDispatch(box_shape, [&](auto img) {
      using IMG = decltype(img);
      EhalTerm<Ver, true> term{gxred, gyred, gzred, gxred_dlmda, gyred_dlmda, gzred_dlmda, cut, off, njvdw,
         vdwMutclsTable(), radmin, epsilon, jvdw, grp, lp1, lp2};
      auto st1 = tilePairs_cu<IMG, TILE_PAIRS_DLMDA<Ver>>(st, st.si1.bit0, nvexclude_scaled, off, nullptr, {},
         {nev, ev, vir_ev, devdl_buf, d2evdl2_buf, dvirdl_buf}, term);
      softCoreVariant<Ver>(mutated, [&](auto softtag) {
         ehal_cu1<Ver, IMG, decltype(softtag)::value, st1.TILES><<<nshort * st1.ngrid, BLOCK_DIM, 0, stream>>>(st.n,
            TINKER_IMAGE_ARGS, nev, ev, devdl_buf, d2evdl2_buf, vir_ev, dvirdl_buf, gxred, gyred, gzred, gxred_dlmda,
            gyred_dlmda, gzred_dlmda, cut, off, st.si1.bit0, nvexclude_scaled, vexclude, vexclude_scale, st.x, st.y,
            st.z, st.sorted, st1.nakpl, st.iakpl, st1.niak, st.iak, st.lst, st.akc, njvdw, vdwMutclsTable(), radmin,
            epsilon, vexclude14, radmin4, epsilon4, jvdw, grp, lp1, lp2);
      });
   });

   if (ehal_aside) {
      check_rt(cudaEventRecord(slow_event_finish, g::slow));
   } else if CONSTEXPR (do_g) {
      ehalResolveGradient(gxred, gyred, gzred, devx, devy, devz);
      if CONSTEXPR (do_gdl)
         ehalResolveGradient(gxred_dlmda, gyred_dlmda, gzred_dlmda, dfdlx, dfdly, dfdlz);
   }
}

void ehalFinish_cu()
{
   if (not ehal_aside)
      return;
   ehal_aside = false;
   check_rt(cudaStreamWaitEvent(g::s0, slow_event_finish, 0));
   ehalResolveGradient(gxred, gyred, gzred, devx, devy, devz);
}

// One kernel takes both the plain versions and the lambda derivative ones, so a
// run whose van der Waals map is flat takes the plain path (ehal1.f).
void ehal_cu(int vers)
{
   versDispatchAll(vers, __func__, [&](auto v) { ehal_cu3<decltype(v)>(); });
}
}
