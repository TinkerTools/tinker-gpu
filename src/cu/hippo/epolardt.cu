#include "ff/amoeba/epolar.h"
#include "ff/amoeba/mpolestate.h"
#include "ff/cumodamoeba.h"
#include "ff/dlmda.h"
#include "ff/elec.h"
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
#include <tinker/detail/polpot.hh>

namespace tinker {
#include "epolarAplusDt_cu1.cc"
#include "epolarChgpenDt_cu1.cc"

// One dual topology pass of HIPPO or AMOEBA+ polarization, the models with one
// set of induced dipoles: the pass adds wa times its result into the term and
// wb times it into the lambda derivative sinks, as epolardt_cu does for AMOEBA.
// The flux potential stays unweighted, for the caller's chain rule of the pass.
template <class Ver, class ETYP, bool CFLX>
static void epolar1Dt_cu(const real (*uind)[3], real wa, real wb)
{
   constexpr bool do_g = Ver::g;
   // The lambda torque is the one shared input: the lambda gradient resolves
   // from it, and so does the torque part of the lambda virial.
   constexpr bool do_tdl = Ver::g_dlmda or Ver::v_dlmda;

   const auto& st = *mspatial_v2_unit;
   const RealSpace<ETYP> rs(ppme_unit);
   const real off = rs.off, aewald = rs.aewald;
   const real f = 0.5f * electric / dielec;

   if CONSTEXPR (do_g)
      darray::zero(g::q0, n, ufld, dufld);
   constexpr bool PAIRS = do_g and TILE_PAIRS_EWALD<ETYP>;
   if (polpot::use_tholed) {
      const EpolarAplusDtTerm<Ver, ETYP, CFLX> term{depx, depy, depz, dfdlx, dfdly, dfdlz, ufld, dufld, uind, pot,
         rpole, pdamp, aewald, f, wa, wb};
      auto st1 = tilePairs_cu<PbcGeneral, PAIRS>(st, st.si2.bit0, nmdpuexclude, off, elecDeadGroups(), elecLiveMask(),
         {nullptr, nullptr, vir_ep, nullptr, nullptr, dvirdl_buf}, term);
      epolarAplusDt_cu1<Ver, ETYP, CFLX, st1.TILES><<<st1.ngrid, BLOCK_DIM, 0, g::s0>>>(st.n, TINKER_IMAGE_ARGS, nep,
         ep, vir_ep, dvirdl_buf, depx, depy, depz, dfdlx, dfdly, dfdlz, off, st.si2.bit0, nmdpuexclude, mdpuexclude,
         mdpuexclude_scale, st.x, st.y, st.z, st.sorted, st1.nakpl, st.iakpl, st1.niak, st.iak, st.lst, st.akc, ufld,
         dufld, uind, pot, rpole, pdamp, aewald, f, wa, wb, elecDeadGroups(), elecLiveMask());
   } else {
      const EpolarChgpenDtTerm<Ver, ETYP, CFLX> term{depx, depy, depz, dfdlx, dfdly, dfdlz, ufld, dufld, uind, pot,
         rpole, mpoleCore(), mpoleVal(), palpha, aewald, f, wa, wb};
      auto st1 = tilePairs_cu<PbcGeneral, PAIRS>(st, st.si1.bit0, nmdwexclude, off, elecDeadGroups(), elecLiveMask(),
         {nullptr, nullptr, vir_ep, nullptr, nullptr, dvirdl_buf}, term);
      epolarChgpenDt_cu1<Ver, ETYP, CFLX, st1.TILES><<<st1.ngrid, BLOCK_DIM, 0, g::s0>>>(st.n, TINKER_IMAGE_ARGS, nep,
         ep, vir_ep, dvirdl_buf, depx, depy, depz, dfdlx, dfdly, dfdlz, off, st.si1.bit0, nmdwexclude, mdwexclude,
         mdwexclude_scale, st.x, st.y, st.z, st.sorted, st1.nakpl, st.iakpl, st1.niak, st.iak, st.lst, st.akc, ufld,
         dufld, uind, pot, rpole, mpoleCore(), mpoleVal(), palpha, aewald, f, wa, wb, elecDeadGroups(), elecLiveMask());
   }

   if CONSTEXPR (do_g) {
      launch_k1s(g::s0, n, epolarTorqueDt_cu, //
         trqx, trqy, trqz, dltrqx, dltrqy, dltrqz, n, rpole, ufld, dufld, wa, wb, do_tdl);
      pyramidFieldDedu(PyrField::UFLD, &ufld[0][0], &dufld[0][0], wa, wb, do_tdl);
   }
}

// The versions that differ only in the energies of the dot product share a kernel. The flux potentials are gathered
// with the gradient only, so CFLX leaves out v3.
template <class ETYP>
static void epolar1DtVers_cu(int vers, int use_cf, const real (*uind)[3], real wa, real wb)
{
   vers = epolarVersNoDotProd(vers);
   if (use_cf)
      versDispatch<calc::V5, calc::V6, EpolarV9, EpolarV10>(
         vers, __func__, [&](auto v) { epolar1Dt_cu<decltype(v), ETYP, true>(uind, wa, wb); },
         "CFLX must compute gradient.");
   else
      versDispatch<calc::V3, calc::V5, calc::V6, EpolarV9, EpolarV10>(vers, __func__,
         [&](auto v) { epolar1Dt_cu<decltype(v), ETYP, false>(uind, wa, wb); });
}

void epolar1NonEwaldDt_cu(int vers, int use_cf, const real (*uind)[3], real wa, real wb)
{
   epolar1DtVers_cu<NON_EWALD>(vers, use_cf, uind, wa, wb);
}

void epolar1EwaldRealDt_cu(int vers, int use_cf, const real (*uind)[3], real wa, real wb)
{
   epolar1DtVers_cu<EWALD>(vers, use_cf, uind, wa, wb);
}
}
