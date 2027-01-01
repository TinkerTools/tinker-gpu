#include "ff/amoeba/induce.h"
#include "ff/amoeba/upairlist.h"
#include "ff/cumodamoeba.h"
#include "ff/dlmda.h"
#include "ff/image.h"
#include "ff/modamoeba.h"
#include "ff/pme.h"
#include "ff/spatial.h"
#include "ff/switch.h"
#include "seq/launch.h"
#include "seq/pair_field.h"
#include "seq/tilepairs.h"
#include "seq/triangle.h"

namespace tinker {
__global__
void dfieldEwaldRecipSelfP2_cu1(int n, real (*restrict field)[3], real term, const real (*restrict rpole)[MPL_TOTAL],
   const real (*restrict cphi)[10])
{
   for (int i = ITHREAD; i < n; i += STRIDE) {
      real dix = rpole[i][MPL_PME_X];
      real diy = rpole[i][MPL_PME_Y];
      real diz = rpole[i][MPL_PME_Z];
      field[i][0] += (-cphi[i][1] + term * dix);
      field[i][1] += (-cphi[i][2] + term * diy);
      field[i][2] += (-cphi[i][3] + term * diz);
   }
}

void dfieldEwaldRecipSelfP2_cu(real (*field)[3])
{
   const PMEUnit pu = ppme_unit;
   const real aewald = pu->aewald;
   const real term = ewaldSelf(aewald).s1;

   launch_k1s(g::s0, n, dfieldEwaldRecipSelfP2_cu1, n, field, term, rpole, cphi);
}

#include "dfield_cu1.cc"

template <class ETYP>
static void dfield_cu(real (*field)[3], real (*fieldp)[3])
{
   const auto& st = *mspatial_v2_unit;
   const RealSpace<ETYP> rs(ppme_unit);
   const real off = rs.off, aewald = rs.aewald;

   boxShapeDispatch(box_shape, [&](auto img) {
      using IMG = decltype(img);
      DfieldTerm<ETYP> term{field, fieldp, aewald};
      const auto st1 = tilePairsDfield_cu<IMG, TILE_PAIRS_EWALD<ETYP>, UfieldModel::AMOEBA>(st, st.si3.bit0, ndpexclude,
         off, term);
      const int nparallel = std::max(std::max(st1.niak, st1.nakpl) * (int)WARP_SIZE, st1.ngrid * (int)BLOCK_DIM);
      launch_k1s(g::s0, nparallel, dfield_cu1<IMG, ETYP, st1.TILES>, //
         st.n, TINKER_IMAGE_ARGS, off, st.si3.bit0, ndpexclude, dpexclude, dpexclude_scale, st.x, st.y, st.z, st.sorted,
         st1.nakpl, st.iakpl, st1.niak, st.iak, st.lst, st.akc, field, fieldp, aewald, elecDeadGroups(),
         elecLiveMask());
   });
}

void dfieldEwaldReal_cu(real (*field)[3], real (*fieldp)[3])
{
   dfield_cu<EWALD>(field, fieldp);
}

void dfieldNonEwald_cu(real (*field)[3], real (*fieldp)[3])
{
   darray::zero(g::q0, n, field, fieldp);
   dfield_cu<NON_EWALD>(field, fieldp);
}
}

namespace tinker {
void ufieldEwaldReal_cu(const real (*uind)[3], const real (*uinp)[3], real (*field)[3], real (*fieldp)[3])
{
   pcgField_cu(UfieldModel::AMOEBA, uind, uinp, field, fieldp);
}

void ufieldNonEwald_cu(const real (*uind)[3], const real (*uinp)[3], real (*field)[3], real (*fieldp)[3])
{
   darray::zero(g::q0, n, field, fieldp);
   pcgField_cu(UfieldModel::AMOEBA, uind, uinp, field, fieldp);
}
}
