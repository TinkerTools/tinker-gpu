#include "ff/amoeba/empole.h"
#include "ff/amoeba/epolar.h"
#include "ff/cumodamoeba.h"
#include "ff/dlmda.h"
#include "ff/elec.h"
#include "ff/evdw.h"
#include "ff/image.h"
#include "ff/modamoeba.h"
#include "ff/pme.h"
#include "ff/pyramid.h"
#include "ff/spatial.h"
#include "ff/switch.h"
#include "seq/damp.h"
#include "seq/emselfdlmda.h"
#include "seq/launch.h"
#include "seq/pair_mplar.h"
#include "seq/triangle.h"
#include "tool/error.h"

// The single topology flavour of the fused multipole/polarization kernel.
// rpole holds the unscaled multipoles here, and the pair kernel applies each
// site's group scale (grpScale) to the permanent side itself -- that is what
// lets it hand back the permanent energy derivative without dividing by a
// lambda that may be zero. A pair with an annihilated site is skipped.
// The induced dipoles arrive already solved against the lambda-scaled system,
// so they need no scaling of their own.
//
// The energy is the permanent multipole part only, self term included; the
// polarization energy comes from the induced dipole dot product, as it does in
// the ordinary emplar path, and its lambda derivative from epolarAstDeriv.

namespace tinker {
#include "emplarast_cu1.cc"

template <class Ver, class ETYP>
static void emplarast_cu(const real (*uind)[3], const real (*uinp)[3])
{
   const auto& st = *mspatial_v2_unit;
   real off;
   if CONSTEXPR (eq<ETYP, EWALD>())
      off = switchOff(Switch::EWALD);
   else
      off = switchOff(Switch::MPOLE);

   const real f = electric / dielec;
   real aewald = 0;
   if CONSTEXPR (eq<ETYP, EWALD>()) {
      assert(epme_unit == ppme_unit);
      PMEUnit pu = epme_unit;
      aewald = pu->aewald;

      // The self term is one site against itself, so it scales as lambda
      // squared and empoleSelfDlmda_cu already differentiates it.
      if CONSTEXPR (Ver::e)
         empoleSelfDlmdaAmoeba<Ver, false>(nullptr, em, f, aewald);
   }
   const GrpScale esc = grpScale(elam);
   const real del = elecChain().d1;
   const RdtMask live = elecLiveMask(esc);

   int ngrid = gpuGridSize(BLOCK_DIM);
   // the pyramid variant only where a gradient is taken
   auto launch = [&](auto pyrtag) {
      constexpr bool PYR = decltype(pyrtag)::value;
      const int* pslot = PYR ? pyrslot : nullptr;
      const real(*pdm)[MPL_TOTAL] = PYR ? pyrdm : nullptr;
      real* pdedu = PYR ? pyrdedu : nullptr;
      auto kera = emplarast_cu1a<Ver, ETYP, PYR>;
      kera<<<ngrid, BLOCK_DIM, 0, g::s0>>>(TINKER_IMAGE_ARGS, em, demdl_buf, vir_em, demx, demy, demz, off, trqx,
         trqy, trqz, rpole, uind, uinp, emGroup(), f, aewald, esc, del, live, pslot, pdm, pdedu, //
         st.sorted, st.niak, st.iak, st.lst, st.akc);
      auto kerb = emplarast_cu1b<Ver, ETYP, PYR>;
      kerb<<<ngrid, BLOCK_DIM, 0, g::s0>>>(TINKER_IMAGE_ARGS, em, demdl_buf, vir_em, demx, demy, demz, off, trqx,
         trqy, trqz, rpole, uind, uinp, emGroup(), f, aewald, esc, del, live, pslot, pdm, pdedu, //
         st.sorted, st.n, st.nakpl, st.iakpl, st.akc);
      // the exclusion pairs take no Ewald term (their body is NON_EWALD)
      auto kerc = emplarast_cu1c<Ver, NON_EWALD, PYR>;
      kerc<<<ngrid, BLOCK_DIM, 0, g::s0>>>(TINKER_IMAGE_ARGS, em, demdl_buf, vir_em, demx, demy, demz, off, trqx,
         trqy, trqz, rpole, uind, uinp, emGroup(), f, aewald, esc, del, live, pslot, pdm, pdedu, //
         nmdpuexclude, mdpuexclude, mdpuexclude_scale, st.x, st.y, st.z);
   };
   bool pyr = pyramidVariant<Ver>(launch);
   // the self energy of each site takes the scale of its own group pair
   if CONSTEXPR (eq<ETYP, EWALD>()) {
      if (pyr) {
         const PyrGroupWeights w = pyramidSelfWeights(grpSelfScale(elecPairScale()));
         pyramidMpoleSelfGroupDedu(f, aewald, emGroup(), w, false);
      }
   }
}

template <class ETYP>
static void emplarastVers_cu(int vers, const real (*uind)[3], const real (*uinp)[3])
{
   // calc::v3 is unreachable: emplarDecide() turns emplar down under analysis.
   // v9 and v10 are unreachable too -- single topology polarization is only
   // chosen without use_d2lmda, so v1 and v4 only ever become v7 and v8.
   if (vers == calc::v0)
      emplarast_cu<calc::V0, ETYP>(uind, uinp);
   else if (vers == calc::v1)
      emplarast_cu<calc::V1, ETYP>(uind, uinp);
   else if (vers == calc::v4)
      emplarast_cu<calc::V4, ETYP>(uind, uinp);
   else if (vers == calc::v5)
      emplarast_cu<calc::V5, ETYP>(uind, uinp);
   else if (vers == calc::v6)
      emplarast_cu<calc::V6, ETYP>(uind, uinp);
   else if (vers == calc::v7)
      emplarast_cu<calc::V7, ETYP>(uind, uinp);
   else if (vers == calc::v8)
      emplarast_cu<calc::V8, ETYP>(uind, uinp);
   else
      TINKER_THROW(format("emplarast does not take version %d.", vers));
}

void emplarAst_cu(int vers)
{
   if (useEwald())
      emplarastVers_cu<EWALD>(vers, uind, uinp);
   else
      emplarastVers_cu<NON_EWALD>(vers, uind, uinp);
}
}
