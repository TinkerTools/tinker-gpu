#include "ff/dlmda.h"
#include "ff/elec.h"
#include "ff/image.h"
#include "ff/modhippo.h"
#include "ff/spatial.h"
#include "ff/switch.h"
#include "seq/add.h"
#include "seq/launch.h"
#include "seq/pair_chgtrn.h"
#include "seq/pair_dlmda.h"
#include "seq/pairchgtrnaplus.h"
#include "seq/tilepairs.h"
#include "seq/triangle.h"
#include <cassert>

namespace tinker {
#include "echgtrn_cu1.cc"

template <class Ver, Chgtrn CT>
static void echgtrn_cu2()
{
   const auto& st = *mspatial_v2_unit;
   real cut = switchCut(Switch::CHGTRN);
   real off = switchOff(Switch::CHGTRN);
   real f = electric / dielec;

   // The lambda derivatives of charge transfer go with polarization.
   boxShapeDispatch(box_shape, [&](auto img) {
      using IMG = decltype(img);
      EchgtrnTerm<Ver, CT> term{dectx, decty, dectz, dfdlx, dfdly, dfdlz, cut, off, chgct, dmpct, f, emGroup(),
         ctScale()};
      auto st1 = tilePairs_cu<IMG, TILE_PAIRS_DLMDA<Ver>>(st, st.si1.bit0, nmdwexclude, off, nullptr, {},
         {nct, ect, vir_ect, depdl_buf, d2epdl2_buf, dvirdl_buf}, term);
      echgtrn_cu1<Ver, IMG, CT, st1.TILES><<<st1.ngrid, BLOCK_DIM, 0, g::s0>>>(st.n, TINKER_IMAGE_ARGS, nct, ect,
         depdl_buf, d2epdl2_buf, vir_ect, dvirdl_buf, dectx, decty, dectz, dfdlx, dfdly, dfdlz, cut, off, st.si1.bit0,
         nmdwexclude, mdwexclude, mdwexclude_scale, st.x, st.y, st.z, st.sorted, st1.nakpl, st.iakpl, st1.niak, st.iak,
         st.lst, st.akc, chgct, dmpct, f, emGroup(), ctScale());
   });
}

template <Chgtrn CT>
static void echgtrn_cu3(int vers)
{
   versDispatchAll(vers, __func__, [&](auto v) { echgtrn_cu2<decltype(v), CT>(); });
}

void echgtrn_cu(int vers)
{
   assert(ctrntyp == Chgtrn::SEPARATE);
   echgtrn_cu3<Chgtrn::SEPARATE>(vers);
}

void echgtrnAplus_cu(int vers)
{
   assert(ctrntyp == Chgtrn::COMBINED);
   echgtrn_cu3<Chgtrn::COMBINED>(vers);
}
}
