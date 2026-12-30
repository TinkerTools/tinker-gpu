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
#include "seq/damp.h"
#include "seq/emselfamoeba.h"
#include "seq/launch.h"
#include "seq/pair_mplar.h"
#include "seq/tilepairs.h"
#include "seq/triangle.h"

namespace tinker {
#include "emplar_cu1.cc"

template <class Ver, class ETYP>
static void emplar_cu(const real (*uind)[3], const real (*uinp)[3])
{
   const auto& st = *mspatial_v2_unit;
   const RealSpace<ETYP> rs(epme_unit);
   const real off = rs.off, aewald = rs.aewald;
   const real f = electric / dielec;
   if CONSTEXPR (eq<ETYP, EWALD>()) {
      assert(epme_unit == ppme_unit);
      if CONSTEXPR (Ver::e) {
         auto ker0 = empoleSelf_cu<Ver::a>;
         launch_k1b(g::s0, n, ker0, //
            nullptr, em, rpole, n, f, aewald);
      }
   }
   const int* dead = elecDeadGroups();
   const RdtMask live = elecLiveMask();
   // the pyramid variant only where a gradient is taken
   auto launch = [&](auto pyrtag) {
      constexpr bool PYR = decltype(pyrtag)::value;
      const int* pslot = PYR ? pyrslot : nullptr;
      const real(*pdm)[MPL_TOTAL] = PYR ? pyrdm : nullptr;
      real* pdedu = PYR ? pyrdedu : nullptr;
      TileRest<true> st1(st);
      boxShapeDispatch(box_shape, [&](auto img) {
         using IMG = decltype(img);
         EmplarTerm<Ver, ETYP, PYR> term{demx, demy, demz, trqx, trqy, trqz, rpole, uind, uinp, f, aewald, pslot, pdm,
            pdedu};
         st1 = tilePairs_cu<IMG, true>(st, st.si1.bit0, nmdpuexclude, off, dead, live, {nullptr, em, vir_em}, term);
      });
      // the scaled pairs are few, so one copy serves every box shape
      auto kerc = emplar_cu1c<Ver, PbcGeneral, ETYP, PYR>;
      kerc<<<st1.ngrid, BLOCK_DIM, 0, g::s0>>>(TINKER_IMAGE_ARGS, em, vir_em, demx, demy, demz, off, trqx, trqy, trqz,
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
   // epolar recip self, whose energy is part of the dot product
   constexpr int pvers = epolarVersNoDotProd(Ver::value);
   if CONSTEXPR (pvers != 0) {
      AccumRef out = em_buf.ref();
      epolarEwaldRecipSelf(pvers, out.e, out.v, out.gx, out.gy, out.gz);
   }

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
   // the fused kernels do not count the interactions, so there is no calc::v3
   versDispatch<calc::V0, calc::V1, calc::V4, calc::V5, calc::V6>(vers, __func__, [](auto v) {
      using Ver = decltype(v);
      if (useEwald())
         emplarEwald_cu<Ver>();
      else
         emplarNonEwald_cu<Ver>();
   });
}
}
