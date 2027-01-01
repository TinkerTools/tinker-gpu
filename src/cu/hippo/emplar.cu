#include "ff/amoeba/upairlist.h"
#include "ff/cumodamoeba.h"
#include "ff/dlmda.h"
#include "ff/elec.h"
#include "ff/hippo/expolscr.h"
#include "ff/image.h"
#include "ff/modamoeba.h"
#include "ff/modhippo.h"
#include "ff/pme.h"
#include "ff/potent.h"
#include "ff/spatial.h"
#include "ff/switch.h"
#include "seq/emselfdlmda.h"
#include "seq/emselfhippo.h"
#include "seq/launch.h"
#include "seq/pair_alterpol.h"
#include "seq/pair_chgtrn.h"
#include "seq/pair_mpole_chgpen.h"
#include "seq/pairchgtrnaplus.h"
#include "seq/tilepairs.h"
#include "seq/triangle.h"
#include <cassert>
#include <tinker/detail/mutant.hh>
#include <tinker/detail/polpot.hh>

namespace tinker {
#include "emplarChgpen_cu1.cc"

// Without lambda, or with LMDA for a run whose lambda scales a pair, where each site takes the scale of its group. The
// multipoles come unscaled when lambda drives them (use_emast), or else at their scale already.
template <class Ver, class ETYP, Chgpen CP, bool CFLX, bool EXPOL, bool LMDA>
static void emplarChgpen_cu(const real (*uind)[3])
{
   constexpr bool AP = CP == Chgpen::GORDON2;

   const auto& st = *mspatial_v2_unit;
   const RealSpace<ETYP> rs(epme_unit);
   const real off = rs.off, aewald = rs.aewald;
   const real f = electric / dielec;
   const bool ct = use(Potent::CHGTRN);
   const real *ctq = ct ? chgct : nullptr, *ctdmp = ct ? dmpct : nullptr;
   const real ctcut = ct ? switchCut(Switch::CHGTRN) : 0, ctoff = ct ? switchOff(Switch::CHGTRN) : 0;
   const real excut = switchCut(Switch::REPULS), exoff = switchOff(Switch::REPULS);

   const bool ast = LMDA and use_emast;
   const real *core = ast ? pcoreorig : pcore, *val = ast ? pvalorig : pval;
   const real* dq = ast and use(Potent::CHGFLX) ? pdelta : nullptr;
   const int* grp = LMDA ? emGroup() : nullptr;
   const GrpScale esc = ast ? grpScale(elam) : GrpScale{{1, 1, 1}, {0, 0, 0}};
   const GrpPairScale ps = ast ? elecPairScale() : GrpPairScale{};
   const GrpPairScale ctsc = LMDA ? ctScale() : GrpPairScale{};
   const RdtMask live = LMDA ? elecLiveMask(esc) : RdtMask{};

   if CONSTEXPR (eq<ETYP, EWALD>()) {
      assert(epme_unit == ppme_unit);
      constexpr bool do_e = Ver::e;
      if CONSTEXPR (do_e or CFLX) {
         if (ast)
            launch_k1b(g::s0, n, empoleSelfDlmda_cu<Ver, CFLX>, //
               nullptr, em, demdl_buf, nullptr, rpole, grp, esc, grpSelfScale(ps), pot, nullptr, n,
               empoleSelfFactors(f, aewald));
         else
            launch_k1b(g::s0, n, empoleChgpenSelf_cu<false, do_e, CFLX>, //
               nullptr, em, rpole, pot, n, empoleSelfFactors(f, aewald));
      }
   }

   const unsigned* bits = AP ? st.si2.bit0 : st.si1.bit0;
   const int nexclude = AP ? nmdpuexclude : nmdwexclude;
   const EmplarChgpenTerm<Ver, ETYP, CP, CFLX, EXPOL, LMDA> term{demx, demy, demz, trqx, trqy, trqz, pot, rpole, core,
      val, palpha, uind, aewald, f, ctq, ctdmp, ctcut, ctoff, polarity, kpep, prepep, dmppep, lpep, scrtyp, excut,
      exoff, dq, grp, live, esc, ps, ctsc};
   const TileBuffers buf = {nullptr, em, vir_em, demdl_buf};
   TileRest<true> st1(st);
   boxShapeDispatch(box_shape, [&](auto img) {
      using IMG = decltype(img);
      if CONSTEXPR (LMDA)
         st1 = tilePairs_cu<IMG, true>(st, bits, nexclude, off, grp, live, buf, term);
      else
         st1 = tilePairsSolved_cu<IMG, true, eq<ETYP, EWALD>()>(st, bits, nexclude, off, grp, live, buf, term);
   });

   // the scaled pairs are few, so one copy serves every box shape
   const auto* exclude = AP ? mdpuexclude : mdwexclude;
   const real* sc = AP ? &mdpuexclude_scale[0][0] : &mdwexclude_scale[0][0];
   const auto* scale = reinterpret_cast<const real(*)[AP ? 4 : 3]>(sc);
   emplarChgpen_cu1c<Ver, PbcGeneral, ETYP, CP, CFLX, EXPOL, LMDA><<<st1.ngrid, BLOCK_DIM, 0, g::s0>>>(
      TINKER_IMAGE_ARGS, em, demdl_buf, vir_em, demx, demy, demz, off, trqx, trqy, trqz, pot, rpole, core, val, palpha,
      uind, aewald, f, ctq, ctdmp, ctcut, ctoff, polarity, kpep, prepep, dmppep, lpep, scrtyp, excut, exoff, dq, grp,
      live, esc, ps, ctsc, nexclude, exclude, scale, st.x, st.y, st.z);
}

void emplarChgpen_cu(int vers, int use_cf, const real (*uind)[3])
{
   using std::false_type;
   using std::true_type;
   auto launch = [&](auto v, auto cf, auto xpol, auto lmda) {
      using Ver = decltype(v);
      constexpr bool CFLX = decltype(cf)::value, EXPOL = decltype(xpol)::value, LMDA = decltype(lmda)::value;
      constexpr auto HP = Chgpen::GORDON1, AP = Chgpen::GORDON2;
      const bool aplus = pentyp == AP;
      if (aplus and useEwald())
         emplarChgpen_cu<Ver, EWALD, AP, CFLX, false, LMDA>(uind);
      else if (aplus)
         emplarChgpen_cu<Ver, NON_EWALD, AP, CFLX, false, LMDA>(uind);
      else if (useEwald())
         emplarChgpen_cu<Ver, EWALD, HP, CFLX, EXPOL, LMDA>(uind);
      else
         emplarChgpen_cu<Ver, NON_EWALD, HP, CFLX, EXPOL, LMDA>(uind);
   };
   // The flux potential serves a gradient, and so does the pair term of exchange polarization.
   auto grad = [&](auto v, auto lmda) {
      if (use_cf and polpot::use_expol)
         launch(v, true_type{}, true_type{}, lmda);
      else if (use_cf)
         launch(v, true_type{}, false_type{}, lmda);
      else if (polpot::use_expol)
         launch(v, false_type{}, true_type{}, lmda);
      else
         launch(v, false_type{}, false_type{}, lmda);
   };
   // At a fixed lambda the multipoles come scaled, so the scales are for charge transfer and to skip a dead group. A
   // ligand at lambda 1 needs neither, but a relative run always has one that is dead.
   const bool mut = use_emast or use_rel or (mutant::nmut != 0 and plam != 1);
   if (vers == calc::v0 and mut)
      launch(calc::V0{}, false_type{}, false_type{}, true_type{});
   else if (vers == calc::v0)
      launch(calc::V0{}, false_type{}, false_type{}, false_type{});
   else if (mut)
      versDispatch<calc::V1, calc::V4, calc::V5, calc::V6, calc::V7, calc::V8>(vers, __func__,
         [&](auto v) { grad(v, true_type{}); });
   else
      versDispatch<calc::V1, calc::V4, calc::V5, calc::V6>(vers, __func__, [&](auto v) { grad(v, false_type{}); });
}
}
