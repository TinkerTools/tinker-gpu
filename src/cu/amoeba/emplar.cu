#include "ff/amoeba/empole.h"
#include "ff/amoeba/epolar.h"
#include "ff/amoeba/induce.h"
#include "ff/cumodamoeba.h"
#include "ff/dlmda.h"
#include "ff/elec.h"
#include "ff/image.h"
#include "ff/modamoeba.h"
#include "ff/pme.h"
#include "ff/pyramid.h"
#include "ff/spatial.h"
#include "ff/switch.h"
#include "seq/damp.h"
#include "seq/emselfamoeba.h"
#include "seq/launch.h"
#include "seq/pair_mplar.h"
#include "seq/triangle.h"

namespace tinker {
#include "emplar_cu1.cc"

template <class Ver, class ETYP>
static void emplar_cu(const real (*uind)[3], const real (*uinp)[3])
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

      if CONSTEXPR (Ver::e) {
         auto ker0 = empoleSelf_cu<Ver::a>;
         launch_k1b(g::s0, n, ker0, //
            nullptr, em, rpole, n, f, aewald);
      }
   }
   const int* dead = elecDeadGroups();
   const RdtMask live = elecLiveMask();
   int ngrid = gpuGridSize(BLOCK_DIM);
   // the pyramid variant only where a gradient is taken
   auto launch = [&](auto pyrtag) {
      constexpr bool PYR = decltype(pyrtag)::value;
      const int* pslot = PYR ? pyrslot : nullptr;
      const real(*pdm)[MPL_TOTAL] = PYR ? pyrdm : nullptr;
      real* pdedu = PYR ? pyrdedu : nullptr;
      boxShapeDispatch(box_shape, [&](auto img) {
         using IMG = decltype(img);
         auto kera = emplar_cu1a<Ver, IMG, ETYP, PYR>;
         kera<<<ngrid, BLOCK_DIM, 0, g::s0>>>(TINKER_IMAGE_ARGS, em, vir_em, demx, demy, demz, off, trqx, trqy, trqz,
            rpole, uind, uinp, f, aewald, dead, live, pslot, pdm, pdedu, //
            st.sorted, st.niak, st.iak, st.lst, st.akc);
         auto kerb = emplar_cu1b<Ver, IMG, ETYP, PYR>;
         kerb<<<ngrid, BLOCK_DIM, 0, g::s0>>>(TINKER_IMAGE_ARGS, em, vir_em, demx, demy, demz, off, trqx, trqy, trqz,
            rpole, uind, uinp, f, aewald, dead, live, pslot, pdm, pdedu, //
            st.sorted, st.n, st.nakpl, st.iakpl, st.akc);
      });
      // The exclusion pairs take no Ewald term (their body is NON_EWALD) and are
      // few, so one copy serves both ETYP and every box shape.
      auto kerc = emplar_cu1c<Ver, PbcGeneral, NON_EWALD, PYR>;
      kerc<<<ngrid, BLOCK_DIM, 0, g::s0>>>(TINKER_IMAGE_ARGS, em, vir_em, demx, demy, demz, off, trqx, trqy, trqz,
         rpole, uind, uinp, f, aewald, dead, live, pslot, pdm, pdedu, //
         nmdpuexclude, mdpuexclude, mdpuexclude_scale, st.x, st.y, st.z);
   };
   bool pyr = pyramidVariant<Ver>(launch);
   // the Ewald self energy depends on the multipoles of the sites
   if CONSTEXPR (eq<ETYP, EWALD>()) {
      if (pyr)
         pyramidMpoleSelfDedu(f, aewald, 1);
   }
}

template <class Ver>
static void emplarEwald_cu()
{
   // induce
   induce(uind, uinp);

   // empole real self; epolar real without epolar energy
   emplar_cu<Ver, EWALD>(uind, uinp);
   // empole recip, from the potential induce() just built for the direct field
   empoleEwaldRecip(Ver::value, true);
   // epolar recip self; must toggle off the calc::energy flag
   AccumRef out = em_buf.ref();
   epolarEwaldRecipSelf(Ver::value & ~calc::energy, out.e, out.v, out.gx, out.gy, out.gz);

   // epolar energy
   if CONSTEXPR (Ver::e)
      epolar0DotProd(uind, udirp, em_buf.ref().e);
}

template <class Ver>
static void emplarNonEwald_cu()
{
   // induce
   induce(uind, uinp);

   // empole and epolar
   emplar_cu<Ver, NON_EWALD>(uind, uinp);
   if CONSTEXPR (Ver::e)
      epolar0DotProd(uind, udirp, em_buf.ref().e);
}

void emplar_cu(int vers)
{
   if (useEwald()) {
      if (vers == calc::v0)
         emplarEwald_cu<calc::V0>();
      else if (vers == calc::v1)
         emplarEwald_cu<calc::V1>();
      // else if (vers == calc::v3)
      //    emplarEwald_cu<calc::V3>();
      else if (vers == calc::v4)
         emplarEwald_cu<calc::V4>();
      else if (vers == calc::v5)
         emplarEwald_cu<calc::V5>();
      else if (vers == calc::v6)
         emplarEwald_cu<calc::V6>();
   } else {
      if (vers == calc::v0)
         emplarNonEwald_cu<calc::V0>();
      else if (vers == calc::v1)
         emplarNonEwald_cu<calc::V1>();
      // else if (vers == calc::v3)
      //    emplarNonEwald_cu<calc::V3>();
      else if (vers == calc::v4)
         emplarNonEwald_cu<calc::V4>();
      else if (vers == calc::v5)
         emplarNonEwald_cu<calc::V5>();
      else if (vers == calc::v6)
         emplarNonEwald_cu<calc::V6>();
   }
}
}
