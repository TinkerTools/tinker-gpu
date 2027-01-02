#pragma once
#include "ff/amoeba/induce.h"
#include "ff/dlmda.h"
#include "ff/elec.h"
#include "ff/spatial.h"
#include "seq/tilepairs.h"
#include "seq/upairlist.h"

namespace tinker {
/// \addtogroup pcg
/// \{
/// \brief Starts a list for the coordinates and the polarization state at hand, with Ewald. False if there is one
/// already. If true, the caller launches tilePairs_cu1 with the writer, and then upairScaled().
template <UfieldModel M>
bool upairStart(UPairWriter<M, EWALD>&);
void upairScaled();

/// \brief The list for the solve at hand: the one that the kernel of the permanent field has left, or else a new one.
/// Before anything is made of what the kernels got from it, upairCheck() has to find it complete.
const UPairList& upairList(UfieldModel);
/// \brief Whether the arrays of the list have had room for what the kernels count in UPairList::need, of which \c need
/// is a copy. If not, they are larger now, and upairList() has to be called again.
bool upairCheck(const unsigned* need);

/// \brief Whether a term can take the pairs of the last solve, which are those within the cutoff of the multipoles.
/// The term has the cutoff \c off, and the pairs of the groups \c live of \c grp, or all of them if that is null.
bool upairReader(UPairReader&, real off, const int* grp, RdtMask live);

void upairData_cu(RcOp);

/// \brief tilePairs_cu() for the permanent field, which also makes the list for the solve.
template <class IMG, bool ON, UfieldModel M, class Term>
TileRest<ON> tilePairsDfield_cu(const Spatial& st, const unsigned* info, int nexclude, real off, const Term& term)
{
   UPairWriter<M, EWALD> list;
   if (not ON or not upairStart(list))
      return tilePairs_cu<IMG, ON>(st, info, nexclude, off, elecDeadGroups(), elecLiveMask(), {}, term);
   const auto rest = tilePairs_cu<IMG, ON>(st, info, nexclude, off, elecDeadGroups(), elecLiveMask(), {}, term, list);
   upairScaled();
   return rest;
}

/// \brief tilePairs_cu() for a term without lambda that comes after the solve, whose pairs it takes if it can. That takes
/// a kernel of its own, which is not compiled unless \c LIST. The neighbor list is that of the multipoles.
template <class IMG, bool ON, bool LIST, class Term>
TileRest<ON> tilePairsSolved_cu(const Spatial& st, const unsigned* info, int nexclude, real off, const int* grp,
   RdtMask live, const TileBuffers& buf, const Term& term)
{
   if CONSTEXPR (ON and LIST) {
      UPairReader list;
      if (upairReader(list, off, grp, live))
         return tilePairs_cu<IMG, ON>(st, info, nexclude, off, grp, live, buf, term, list);
   }
   return tilePairs_cu<IMG, ON>(st, info, nexclude, off, grp, live, buf, term);
}
/// \}
}
