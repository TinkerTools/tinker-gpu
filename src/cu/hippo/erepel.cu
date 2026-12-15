#include "ff/dlmda.h"
#include "ff/hippo/erepel.h"
#include "ff/image.h"
#include "ff/modamoeba.h"
#include "ff/potent.h"
#include "ff/pyramid.h"
#include "ff/spatial.h"
#include "ff/switch.h"
#include "seq/add.h"
#include "seq/launch.h"
#include "seq/pair_repel.h"
#include "seq/triangle.h"

namespace tinker {
#include "erepel_cu1.cc"

template <class Ver>
static void erepel_cu2()
{
   const auto& st = *mspatial_v2_unit;
   real cut = switchCut(Switch::REPULS);
   real off = switchOff(Switch::REPULS);
   // A relative calculation labels atoms by ligand group (pair_mutcls).
   const int* grp = emGroup();
   constexpr bool dodl = lmdaDodl(Ver::value);
   SoftCoreLmda rs1, rs2;
   grpSoftCores(repelSoft, dodl, rs1, rs2);

   // only a mutation, or the lambda derivatives, pay for the soft core
   const bool mutated = use(Potent::MUTATE);

   int ngrid = gpuGridSize(BLOCK_DIM);
   // the pyramid variant only where a gradient is taken
   auto launch = [&](auto pyrtag) {
      constexpr bool PYR = decltype(pyrtag)::value;
      boxShapeDispatch(box_shape, [&](auto img) {
         using IMG = decltype(img);
         auto ker = erepel_cu1<Ver, IMG, true, PYR>;
         if (not mutated)
            ker = erepel_cu1<Ver, IMG, softCoreUnmutated(Ver::value), PYR>;
         ker<<<ngrid, BLOCK_DIM, 0, g::s0>>>(st.n, TINKER_IMAGE_ARGS, nrep, er, devdl_buf, d2evdl2_buf, vir_er,
            dvirdl_buf, derx, dery, derz, dfdlx, dfdly, dfdlz, cut, off, st.si2.bit0, nrepexclude, repexclude,
            repexclude_scale, st.x, st.y, st.z, st.sorted, st.nakpl, st.iakpl, st.niak, st.iak, st.lst, st.akc, trqx,
            trqy, trqz, dltrqx, dltrqy, dltrqz, rrepole, sizpr, elepr, dmppr, grp, vdwMutclsTable(), rs1, rs2,
            PYR ? pyrslot : nullptr, PYR ? pyrdmr : nullptr, PYR ? pyrdedu : nullptr, PYR ? pyrdldedu : nullptr);
      });
   };
   pyramidVariant<Ver>(launch);
}

void erepel_cu(int vers)
{
   if (vers == calc::v0)
      erepel_cu2<calc::V0>();
   else if (vers == calc::v1)
      erepel_cu2<calc::V1>();
   else if (vers == calc::v3)
      erepel_cu2<calc::V3>();
   else if (vers == calc::v4)
      erepel_cu2<calc::V4>();
   else if (vers == calc::v5)
      erepel_cu2<calc::V5>();
   else if (vers == calc::v6)
      erepel_cu2<calc::V6>();
   else if (vers == calc::v7)
      erepel_cu2<calc::V7>();
   else if (vers == calc::v8)
      erepel_cu2<calc::V8>();
   else if (vers == calc::v9)
      erepel_cu2<calc::V9>();
   else if (vers == calc::v10)
      erepel_cu2<calc::V10>();
}
}
