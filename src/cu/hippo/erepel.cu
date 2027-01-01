#include "ff/amoeba/upairlist.h"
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
#include "seq/tilepairs.h"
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

   // the pyramid variant only where a gradient is taken
   auto launch = [&](auto pyrtag) {
      constexpr bool PYR = decltype(pyrtag)::value;
      boxShapeDispatch(box_shape, [&](auto img) {
         using IMG = decltype(img);
         softCoreVariant<Ver>(mutated, [&](auto soft) {
            constexpr bool SOFTCORE = decltype(soft)::value;
            ErepelTerm<Ver, SOFTCORE, PYR> term{derx, dery, derz, dfdlx, dfdly, dfdlz, cut, off, trqx, trqy, trqz,
               dltrqx, dltrqy, dltrqz, rrepole, sizpr, elepr, dmppr, grp, vdwMutclsTable(), rs1, rs2, pyrslot, pyrdmr,
               pyrdedu, pyrdldedu};
            constexpr bool LIST = not SOFTCORE and not Ver::a;
            auto st1 = tilePairsSolved_cu<IMG, TILE_PAIRS, LIST>(st, st.si2.bit0, nrepexclude, off, nullptr, {},
               {nrep, er, vir_er, devdl_buf, d2evdl2_buf, dvirdl_buf}, term);
            erepel_cu1<Ver, IMG, SOFTCORE, PYR, st1.TILES><<<st1.ngrid, BLOCK_DIM, 0, g::s0>>>(st.n, TINKER_IMAGE_ARGS,
               nrep, er, devdl_buf, d2evdl2_buf, vir_er, dvirdl_buf, derx, dery, derz, dfdlx, dfdly, dfdlz, cut, off,
               st.si2.bit0, nrepexclude, repexclude, repexclude_scale, st.x, st.y, st.z, st.sorted, st1.nakpl, st.iakpl,
               st1.niak, st.iak, st.lst, st.akc, trqx, trqy, trqz, dltrqx, dltrqy, dltrqz, rrepole, sizpr, elepr, dmppr,
               grp, vdwMutclsTable(), rs1, rs2, PYR ? pyrslot : nullptr, PYR ? pyrdmr : nullptr,
               PYR ? pyrdedu : nullptr, PYR ? pyrdldedu : nullptr);
         });
      });
   };
   pyramidVariant<Ver>(launch);
}

void erepel_cu(int vers)
{
   versDispatchAll(vers, __func__, [](auto v) { erepel_cu2<decltype(v)>(); });
}
}
