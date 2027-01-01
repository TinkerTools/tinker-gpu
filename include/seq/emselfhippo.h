#pragma once
#include "ff/amoeba/mpole.h"
#include "ff/energybuffer.h"
#include "seq/add.h"
#include "seq/emselfamoeba.h"
#include <cmath>

namespace tinker {
/// \c fs is empoleSelfFactors().
template <bool do_a, bool do_e, int CFLX>
__global__
void empoleChgpenSelf_cu(CountBuffer restrict nem, EnergyBuffer restrict em, const real (*restrict rpole)[10],
   real* restrict pot, int n, real3 fs)
{
   for (int i = threadIdx.x + blockIdx.x * blockDim.x; i < n; i += blockDim.x * gridDim.x) {
      int offset = threadIdx.x + blockIdx.x * blockDim.x;
      if CONSTEXPR (do_e)
         atomic_add(empoleSelfEnergyAtomI(i, rpole, fs), em, offset);
      if CONSTEXPR (do_a)
         atomic_add(1, nem, offset);
      if CONSTEXPR (CFLX)
         atomic_add(2 * fs.x * rpole[i][MPL_PME_0], pot, i);
   }
}
}
