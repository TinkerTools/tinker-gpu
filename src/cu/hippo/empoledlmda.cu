#include "ff/amoeba/mpolestate.h"
#include "ff/dlmda.h"
#include "ff/elec.h"
#include "ff/image.h"
#include "ff/modamoeba.h"
#include "ff/modhippo.h"
#include "ff/pme.h"
#include "ff/pyramid.h"
#include "ff/potent.h"
#include "ff/spatial.h"
#include "seq/emselfdlmda.h"
#include "seq/launch.h"
#include "seq/pair_dlmda.h"
#include "seq/pair_mpole_chgpen.h"
#include "seq/pairmpoleaplus.h"
#include "seq/tilepairs.h"
#include "seq/triangle.h"

namespace tinker {
#include "empoleChgpenDlmda_cu1.cc"

// Charge penetration multipoles scaled on the fly from their unscaled values,
// with their lambda derivatives (empole4.f). Under charge flux the valence
// charges carry the unscaled flux change, and with CFLX the kernels gather the
// flux potentials of the scaled multipoles and of their lambda derivative.
template <class Ver, class ETYP, Chgpen CP, bool CFLX>
static void empoleChgpenDlmda_cu()
{
   const auto& st = *mspatial_v2_unit;
   const RealSpace<ETYP> rs(epme_unit);
   const real off = rs.off, aewald = rs.aewald;
   const real f = electric / dielec;
   const int* grp = emGroup();
   const GrpScale esc = grpScale(elam);
   const GrpPairScale ps = elecPairScale();
   real* dlp = Ver::g_dlmda ? dlpot : nullptr;
   const real* dq = use(Potent::CHGFLX) ? pdelta : nullptr;

   if CONSTEXPR (eq<ETYP, EWALD>()) {
      // the self term has only an energy and, with CFLX, a flux potential
      if CONSTEXPR (Ver::e or CFLX)
         launch_k1b(g::s0, n, empoleSelfDlmda_cu<Ver, CFLX>, //
            nem, em, demdl_buf, d2emdl2_buf, rpole, grp, esc, grpSelfScale(ps), pot, dlp, n, f, aewald);
   }

   // the pyramid variant only where a gradient is taken
   auto launch = [&](auto pyrtag) {
      constexpr bool PYR = decltype(pyrtag)::value;
      const EmpoleChgpenDlmdaTerm<Ver, ETYP, CP, CFLX, PYR> term{demx, demy, demz, dfdlx, dfdly, dfdlz, trqx, trqy,
         trqz, dltrqx, dltrqy, dltrqz, pot, dlp, rpole, pcoreorig, pvalorig, dq, palpha, grp, aewald, f, esc, ps,
         pyrslot, pyrdm, pyrdedu, pyrdldedu};
      // one copy for every box shape
      auto st1 = tilePairs_cu<PbcGeneral, TILE_PAIRS_EWALD<ETYP>>(st, st.si1.bit0, nmdwexclude, off, nullptr, {},
         {nem, em, vir_em, demdl_buf, d2emdl2_buf, dvirdl_buf}, term);
      empoleChgpenDlmda_cu1<Ver, ETYP, CP, CFLX, PYR, st1.TILES><<<st1.ngrid, BLOCK_DIM, 0, g::s0>>>(st.n,
         TINKER_IMAGE_ARGS, nem, em, demdl_buf, d2emdl2_buf, vir_em, dvirdl_buf, demx, demy, demz, dfdlx, dfdly, dfdlz,
         off, st.si1.bit0, nmdwexclude, mdwexclude, mdwexclude_scale, st.x, st.y, st.z, st.sorted, st1.nakpl, st.iakpl,
         st1.niak, st.iak, st.lst, st.akc, trqx, trqy, trqz, dltrqx, dltrqy, dltrqz, pot, dlp, rpole, pcoreorig,
         pvalorig, dq, palpha, grp, aewald, f, esc, ps, PYR ? pyrslot : nullptr, PYR ? pyrdm : nullptr,
         PYR ? pyrdedu : nullptr, PYR ? pyrdldedu : nullptr);
   };
   bool pyr = pyramidVariant<Ver>(launch);
   // the self energy of each site takes the scale of its own group pair
   if CONSTEXPR (eq<ETYP, EWALD>()) {
      if (pyr)
         pyramidMpoleSelfGroupDedu(f, aewald, grp, pyramidSelfWeights(grpSelfScale(ps)), Ver::g_dlmda or Ver::v_dlmda);
   }
}

// The flux potentials are gathered with the gradient only, so CFLX leaves out
// the energy-only versions v0 and v3.
template <class ETYP, Chgpen CP>
static void empoleChgpenDlmda_cu2(int vers, int use_cf)
{
   if (use_cf)
      versDispatch<calc::V1, calc::V4, calc::V5, calc::V6, calc::V7, calc::V8, calc::V9, calc::V10>(
         vers, __func__, [](auto v) { empoleChgpenDlmda_cu<decltype(v), ETYP, CP, true>(); },
         "CFLX must compute gradient.");
   else
      versDispatchAll(vers, __func__, [](auto v) { empoleChgpenDlmda_cu<decltype(v), ETYP, CP, false>(); });
}

template <class ETYP>
static void empoleChgpenDlmda_cu3(int vers, int use_cf)
{
   if (pentyp == Chgpen::GORDON1)
      empoleChgpenDlmda_cu2<ETYP, Chgpen::GORDON1>(vers, use_cf);
   else if (pentyp == Chgpen::GORDON2)
      empoleChgpenDlmda_cu2<ETYP, Chgpen::GORDON2>(vers, use_cf);
}

void empoleChgpenDlmdaNonEwald_cu(int vers, int use_cf)
{
   empoleChgpenDlmda_cu3<NON_EWALD>(vers, use_cf);
}

void empoleChgpenDlmdaEwaldRealSelf_cu(int vers, int use_cf)
{
   empoleChgpenDlmda_cu3<EWALD>(vers, use_cf);
}
}
