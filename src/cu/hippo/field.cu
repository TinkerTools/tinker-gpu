#include "ff/amoeba/induce.h"
#include "ff/amoeba/mpolestate.h"
#include "ff/amoeba/upairlist.h"
#include "ff/cumodamoeba.h"
#include "ff/dlmda.h"
#include "ff/image.h"
#include "ff/modamoeba.h"
#include "ff/modhippo.h"
#include "ff/pme.h"
#include "ff/spatial.h"
#include "seq/launch.h"
#include "seq/pair_field_chgpen.h"
#include "seq/pairfieldaplus.h"
#include "seq/tilepairs.h"
#include "seq/triangle.h"

namespace tinker {
#include "dfieldChgpen_cu1.cc"

template <class ETYP>
static void dfieldChgpen_cu(real (*field)[3])
{
   const auto& st = *mspatial_v2_unit;
   const RealSpace<ETYP> rs(ppme_unit);
   const real off = rs.off, aewald = rs.aewald;

   boxShapeDispatch(box_shape, [&](auto img) {
      using IMG = decltype(img);
      DfieldChgpenTerm<ETYP> term{field, rpole, mpoleCore(), mpoleVal(), palpha, aewald};
      const auto st1 = tilePairsDfield_cu<IMG, TILE_PAIRS_EWALD<ETYP>, UfieldModel::HIPPO>(st, st.si1.bit0, nmdwexclude,
         off, term);
      dfieldChgpen_cu1<IMG, ETYP, st1.TILES><<<st1.ngrid, BLOCK_DIM, 0, g::s0>>>(st.n, TINKER_IMAGE_ARGS, off,
         st.si1.bit0, nmdwexclude, mdwexclude, mdwexclude_scale, st.x, st.y, st.z, st.sorted, st1.nakpl, st.iakpl,
         st1.niak, st.iak, st.lst, st.akc, field, rpole, mpoleCore(), mpoleVal(), palpha, aewald, elecDeadGroups(),
         elecLiveMask());
   });
}

void dfieldChgpenEwaldReal_cu(real (*field)[3])
{
   dfieldChgpen_cu<EWALD>(field);
}

void dfieldChgpenNonEwald_cu(real (*field)[3])
{
   darray::zero(g::q0, n, field);

   dfieldChgpen_cu<NON_EWALD>(field);
}

void ufieldChgpenEwaldReal_cu(const real (*uind)[3], real (*field)[3])
{
   pcgField_cu(UfieldModel::HIPPO, uind, nullptr, field, nullptr);
}

void ufieldChgpenNonEwald_cu(const real (*uind)[3], real (*field)[3])
{
   darray::zero(g::q0, n, field);
   pcgField_cu(UfieldModel::HIPPO, uind, nullptr, field, nullptr);
}
}

namespace tinker {
#include "dfieldAplus_cu1.cc"

template <class ETYP>
static void dfieldAplus_cu(real (*field)[3])
{
   const auto& st = *mspatial_v2_unit;
   const RealSpace<ETYP> rs(ppme_unit);
   const real off = rs.off, aewald = rs.aewald;

   boxShapeDispatch(box_shape, [&](auto img) {
      using IMG = decltype(img);
      DfieldAplusTerm<ETYP> term{field, rpole, pdamp, aewald};
      const auto st1 = tilePairsDfield_cu<IMG, TILE_PAIRS_EWALD<ETYP>, UfieldModel::APLUS>(st, st.si1.bit0, nmdwexclude,
         off, term);
      dfieldAplus_cu1<IMG, ETYP, st1.TILES><<<st1.ngrid, BLOCK_DIM, 0, g::s0>>>(st.n, TINKER_IMAGE_ARGS, off,
         st.si1.bit0, nmdwexclude, mdwexclude, mdwexclude_scale, st.x, st.y, st.z, st.sorted, st1.nakpl, st.iakpl,
         st1.niak, st.iak, st.lst, st.akc, field, rpole, pdamp, aewald, elecDeadGroups(), elecLiveMask());
   });
}

void dfieldAplusEwaldReal_cu(real (*field)[3])
{
   dfieldAplus_cu<EWALD>(field);
}

void dfieldAplusNonEwald_cu(real (*field)[3])
{
   darray::zero(g::q0, n, field);

   dfieldAplus_cu<NON_EWALD>(field);
}

void ufieldAplusEwaldReal_cu(const real (*uind)[3], real (*field)[3])
{
   pcgField_cu(UfieldModel::APLUS, uind, nullptr, field, nullptr);
}

void ufieldAplusNonEwald_cu(const real (*uind)[3], real (*field)[3])
{
   darray::zero(g::q0, n, field);
   pcgField_cu(UfieldModel::APLUS, uind, nullptr, field, nullptr);
}
}
