#include "ff/amoeba/induce.h"
#include "ff/hippo/expol.h"
#include "ff/hippo/induce.h"
#include "ff/modamoeba.h"
#include "ff/modhippo.h"
#include "seq/launch.h"
#include <tinker/detail/polpot.hh>

namespace tinker {
// The direct induced dipoles.
__global__
static void pcgUdir1_cu1(int n, const real* restrict polarity, real (*restrict udir)[3],
   const real (*restrict field)[3])
{
   for (int i = ITHREAD; i < n; i += STRIDE) {
      real poli = polarity[i];
      #pragma unroll
      for (int j = 0; j < 3; ++j) {
         udir[i][j] = poli * field[i][j];
      }
   }
}

// The direct guess under exchange polarization: the polarizability times the inverse of I+kS^2 times the field.
__global__
static void pcgUdirGuess_cu1(int n, const real* restrict polarity, real (*restrict uind)[3],
   const real (*restrict field)[3], const real (*restrict polinv)[3][3])
{
   for (int i = ITHREAD; i < n; i += STRIDE) {
      real poli = polarity[i];
      #pragma unroll
      for (int j = 0; j < 3; ++j) {
         uind[i][j] = poli
            * (polinv[i][0][j] * field[i][0] + polinv[i][1][j] * field[i][1] + polinv[i][2][j] * field[i][2]);
      }
   }
}

void induceMutualPcg2_cu(real (*uind)[3])
{
   auto* field = work01_;
   const bool aplus = polpot::use_tholed;
   // Exchange polarization (HIPPO) scales each induced dipole by the I+kS^2 matrix of its atom.
   const bool xpol = polpot::use_expol and not aplus;

   // the direct induced dipoles, in the field of the permanent multipoles
   (aplus ? dfieldAplus : dfieldChgpen)(field);
   launch_k1s(g::s0, n, pcgUdir1_cu1, n, polarity, udir, field);

   if (xpol)
      alterpol(polscale, polinv);

   const UGuess guess = induceGuess();
   if (guess == UGuess::PREDICT) {
      ulspredSum(uind, nullptr);
   } else if (guess == UGuess::DIRECT) {
      if (xpol)
         launch_k1s(g::s0, n, pcgUdirGuess_cu1, n, polarity, uind, field, polinv);
      else
         darray::copy(g::q0, n, uind, udir);
   } else {
      darray::zero(g::q0, n, uind);
   }

   pcgSolve_cu(aplus ? UfieldModel::APLUS : UfieldModel::HIPPO, uind, nullptr, xpol ? polscale : nullptr);
}
}
