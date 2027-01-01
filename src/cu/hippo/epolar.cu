#include "ff/amoeba/mpolestate.h"
#include "ff/cumodamoeba.h"
#include "ff/dlmda.h"
#include "ff/image.h"
#include "ff/modamoeba.h"
#include "ff/modhippo.h"
#include "ff/pme.h"
#include "ff/pyramid.h"
#include "ff/spatial.h"
#include "seq/epolartorque.h"
#include "seq/launch.h"
#include "seq/pair_polar_chgpen.h"
#include "seq/pairpolaraplus.h"
#include "seq/tilepairs.h"
#include "seq/triangle.h"

namespace tinker {
#include "epolarChgpen_cu1.cc"

template <class Ver, class ETYP, int CFLX>
static void epolarChgpen_cu(const real (*uind)[3])
{
   constexpr bool do_g = Ver::g;
   const auto& st = *mspatial_v2_unit;
   const RealSpace<ETYP> rs(ppme_unit);
   const real off = rs.off, aewald = rs.aewald;
   const real f = 0.5f * electric / dielec;

   if CONSTEXPR (do_g)
      darray::zero(g::q0, n, ufld, dufld);

   boxShapeDispatch(box_shape, [&](auto img) {
      using IMG = decltype(img);
      EpolarChgpenTerm<Ver, ETYP, CFLX> term{depx, depy, depz, ufld, dufld, uind, pot, rpole, mpoleCore(), mpoleVal(),
         palpha, aewald, f};
      auto st1 = tilePairs_cu<IMG, TILE_PAIRS_EWALD<ETYP>>(st, st.si1.bit0, nmdwexclude, off, elecDeadGroups(),
         elecLiveMask(), {nep, ep, vir_ep}, term);
      epolarChgpen_cu1<Ver, IMG, ETYP, CFLX, st1.TILES><<<st1.ngrid, BLOCK_DIM, 0, g::s0>>>(st.n, TINKER_IMAGE_ARGS,
         nep, ep, vir_ep, depx, depy, depz, off, st.si1.bit0, nmdwexclude, mdwexclude, mdwexclude_scale, st.x, st.y,
         st.z, st.sorted, st1.nakpl, st.iakpl, st1.niak, st.iak, st.lst, st.akc, ufld, dufld, uind, pot, rpole,
         mpoleCore(), mpoleVal(), palpha, aewald, f, elecDeadGroups(), elecLiveMask());
   });

   // torque
   if CONSTEXPR (do_g) {
      launch_k1s(g::s0, n, epolarTorque_cu, //
         trqx, trqy, trqz, n, rpole, ufld, dufld);
      pyramidFieldDedu(PyrField::UFLD, &ufld[0][0], &dufld[0][0], 1);
   }
}

// Outside analysis the caller takes the energy from the dot product, so v0 never comes here, and v1 and v4 come as v6
// and v5. The flux potential serves a gradient, so CFLX leaves out v3.
template <class ETYP>
static void epolarChgpenVers_cu(int vers, int use_cf, const real (*uind)[3])
{
   if (use_cf)
      versDispatch<calc::V5, calc::V6>(
         vers, __func__, [&](auto v) { epolarChgpen_cu<decltype(v), ETYP, 1>(uind); }, "CFLX must compute gradient.");
   else
      versDispatch<calc::V3, calc::V5, calc::V6>(vers, __func__,
         [&](auto v) { epolarChgpen_cu<decltype(v), ETYP, 0>(uind); });
}

void epolarChgpenNonEwald_cu(int vers, int use_cf, const real (*uind)[3])
{
   epolarChgpenVers_cu<NON_EWALD>(vers, use_cf, uind);
}

void epolarChgpenEwaldReal_cu(int vers, int use_cf, const real (*uind)[3])
{
   epolarChgpenVers_cu<EWALD>(vers, use_cf, uind);
}
}

namespace tinker {
#include "epolarAplus_cu1.cc"

template <class Ver, class ETYP, int CFLX>
static void epolarAplus_cu(const real (*uind)[3])
{
   constexpr bool do_g = Ver::g;

   const auto& st = *mspatial_v2_unit;
   const RealSpace<ETYP> rs(ppme_unit);
   const real off = rs.off, aewald = rs.aewald;
   const real f = 0.5f * electric / dielec;

   if CONSTEXPR (do_g) {
      darray::zero(g::q0, n, ufld, dufld);
   }
   boxShapeDispatch(box_shape, [&](auto img) {
      using IMG = decltype(img);
      EpolarAplusTerm<Ver, ETYP, CFLX> term{depx, depy, depz, ufld, dufld, uind, pot, rpole, pdamp, aewald, f};
      auto st1 = tilePairs_cu<IMG, TILE_PAIRS_EWALD<ETYP>>(st, st.si2.bit0, nmdpuexclude, off, elecDeadGroups(),
         elecLiveMask(), {nep, ep, vir_ep}, term);
      epolarAplus_cu1<Ver, IMG, ETYP, CFLX, st1.TILES><<<st1.ngrid, BLOCK_DIM, 0, g::s0>>>(st.n, TINKER_IMAGE_ARGS, nep,
         ep, vir_ep, depx, depy, depz, off, st.si2.bit0, nmdpuexclude, mdpuexclude, mdpuexclude_scale, st.x, st.y, st.z,
         st.sorted, st1.nakpl, st.iakpl, st1.niak, st.iak, st.lst, st.akc, ufld, dufld, uind, pot, rpole, pdamp, aewald,
         f, elecDeadGroups(), elecLiveMask());
   });

   // torque
   if CONSTEXPR (do_g) {
      launch_k1s(g::s0, n, epolarTorque_cu, //
         trqx, trqy, trqz, n, rpole, ufld, dufld);
      pyramidFieldDedu(PyrField::UFLD, &ufld[0][0], &dufld[0][0], 1);
   }
}

// The same versions as epolarChgpenVers_cu.
template <class ETYP>
static void epolarAplusVers_cu(int vers, int use_cf, const real (*uind)[3])
{
   if (use_cf)
      versDispatch<calc::V5, calc::V6>(
         vers, __func__, [&](auto v) { epolarAplus_cu<decltype(v), ETYP, 1>(uind); }, "CFLX must compute gradient.");
   else
      versDispatch<calc::V3, calc::V5, calc::V6>(vers, __func__,
         [&](auto v) { epolarAplus_cu<decltype(v), ETYP, 0>(uind); });
}

void epolarAplusNonEwald_cu(int vers, int use_cf, const real (*uind)[3])
{
   epolarAplusVers_cu<NON_EWALD>(vers, use_cf, uind);
}

void epolarAplusEwaldReal_cu(int vers, int use_cf, const real (*uind)[3])
{
   epolarAplusVers_cu<EWALD>(vers, use_cf, uind);
}
}
