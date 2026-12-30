#pragma once
#include "tool/rcman.h"

namespace tinker {
/// \ingroup hippopolar
void epolarChgpenData(RcOp);
/// \ingroup hippopolar
void epolarChgpen(int vers);
}

namespace tinker {
/// \ingroup hippopolar
/// AMOEBA+ polarization: the solve, energy and pair terms.
void epolarAplus(int vers, bool use_cfgrad);
}
