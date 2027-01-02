#include "ff/amoeba/emplar.h"
#include "ff/amoeba/upairlist.h"
#include "ff/cumodamoeba.h"
#include "ff/dlmda.h"
#include "ff/elec.h"
#include "ff/image.h"
#include "ff/modamoeba.h"
#include "ff/pme.h"
#include "ff/pyramid.h"
#include "ff/spatial.h"
#include "seq/emselfamoeba.h"
#include "seq/emselfdlmda.h"
#include "seq/launch.h"
#include "seq/pair_mplar.h"
#include "seq/tilepairs.h"
#include <cassert>

namespace tinker {
#include "emplar_cu1.cc"

// With LMDA, for a run whose multipoles lambda drives (use_emast), rpole has the unscaled multipoles and the kernel
// applies the scale of the group of each site to the permanent side itself: that gives dE/dlambda without dividing by a
// lambda that may be zero. The induced dipoles come from the solve at lambda and need no scaling.
//
// The energy is the permanent part, with the self energy. The polarization energy is the dot product of emplar().
//
// The lambda derivative has the real space part of epolarAstDeriv() as well when emplarTakesPolarAst(): the multipoles
// that lambda scales, in the field of the induced dipoles, which the kernel forms for the torques anyway.
template <class Ver, class ETYP, bool LMDA>
static void emplar_cu(const real (*uind)[3], const real (*uinp)[3])
{
   const auto& st = *mspatial_v2_unit;
   const RealSpace<ETYP> rs(epme_unit);
   const real off = rs.off, aewald = rs.aewald;
   const real f = electric / dielec;
   if CONSTEXPR (eq<ETYP, EWALD>()) {
      assert(epme_unit == ppme_unit);
      if CONSTEXPR (Ver::e) {
         if CONSTEXPR (LMDA)
            empoleSelfDlmdaAmoeba<Ver, false>(nullptr, em, f, aewald);
         else
            launch_k1b(g::s0, n, empoleSelf_cu<false>, //
               nullptr, em, rpole, n, empoleSelfFactors(f, aewald));
      }
   }
   const int* grp = LMDA ? emGroup() : elecDeadGroups();
   const GrpScale esc = LMDA ? grpScale(elam) : GrpScale{};
   const real del = LMDA ? elecChain().d1 : 0;
   const real dpl = LMDA and emplarTakesPolarAst() ? polarChain().d1 : 0;
   const RdtMask live = LMDA ? elecLiveMask(esc) : elecLiveMask();
   // the pyramid variant only where a gradient is taken
   auto launch = [&](auto pyrtag) {
      constexpr bool PYR = decltype(pyrtag)::value;
      const int* pslot = PYR ? pyrslot : nullptr;
      const real(*pdm)[MPL_TOTAL] = PYR ? pyrdm : nullptr;
      real* pdedu = PYR ? pyrdedu : nullptr;
      const EmplarTerm<Ver, ETYP, PYR, LMDA> term{demx, demy, demz, trqx, trqy, trqz, rpole, uind, uinp, f, aewald, grp,
         esc, del, dpl, pslot, pdm, pdedu};
      TileRest<true> st1(st);
      const TileBuffers buf = {nullptr, em, vir_em, demdl_buf};
      // with LMDA, a copy for each box shape is no faster
      if CONSTEXPR (LMDA)
         st1 = tilePairs_cu<PbcGeneral, true>(st, st.si1.bit0, nmdpuexclude, off, grp, live, buf, term);
      else
         boxShapeDispatch(box_shape, [&](auto img) {
            using IMG = decltype(img);
            st1 = tilePairsSolved_cu<IMG, true, eq<ETYP, EWALD>()>(st, st.si1.bit0, nmdpuexclude, off, grp, live, buf,
               term);
         });
      // the scaled pairs are few, so one copy serves every box shape
      auto kerc = emplar_cu1c<Ver, PbcGeneral, ETYP, PYR, LMDA>;
      kerc<<<st1.ngrid, BLOCK_DIM, 0, g::s0>>>(TINKER_IMAGE_ARGS, em, demdl_buf, vir_em, demx, demy, demz, off, trqx,
         trqy, trqz, rpole, uind, uinp, f, aewald, grp, live, esc, del, dpl, pslot, pdm, pdedu, //
         nmdpuexclude, mdpuexclude, mdpuexclude_scale, st.x, st.y, st.z);
   };
   bool pyr = pyramidVariant<Ver>(launch);
   // the Ewald self energy depends on the multipoles of the sites, and with LMDA on the scale of their group pair
   if CONSTEXPR (eq<ETYP, EWALD>()) {
      if (pyr and LMDA) {
         const PyrGroupWeights w = pyramidSelfWeights(grpSelfScale(elecPairScale()));
         pyramidMpoleSelfGroupDedu(f, aewald, grp, w, false);
      } else if (pyr) {
         pyramidMpoleSelfDedu(f, aewald, 1);
      }
   }
}

void emplar_cu(int vers, const real (*uind)[3], const real (*uinp)[3])
{
   // The kernels do not count the interactions, so there is no calc::v3. Nor are v9 and v10: single topology
   // polarization is only chosen without use_d2lmda.
   auto launch = [&](auto v, auto lmda) {
      using Ver = decltype(v);
      constexpr bool LMDA = decltype(lmda)::value;
      if (useEwald())
         emplar_cu<Ver, EWALD, LMDA>(uind, uinp);
      else
         emplar_cu<Ver, NON_EWALD, LMDA>(uind, uinp);
   };
   if (use_emast)
      versDispatch<calc::V0, calc::V1, calc::V4, calc::V5, calc::V6, calc::V7, calc::V8>(vers, __func__,
         [&](auto v) { launch(v, std::true_type{}); });
   else
      versDispatch<calc::V0, calc::V1, calc::V4, calc::V5, calc::V6>(vers, __func__,
         [&](auto v) { launch(v, std::false_type{}); });
}
}
