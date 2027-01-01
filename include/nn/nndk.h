#pragma once
#include "ff/molecule.h"

namespace tinker {

// Whether interaction i has an atom using nn potential; a negative atom is no
// atom (the fourth atom of an angle away from a trivalent center).
template <int size>
__device__
bool atom_use_nn(int i, const int (*restrict atomids)[size], int ngrps_nn, const int* restrict grps_nn, const int* restrict grplist)
{
   for (int j = 0; j < size; j++) {
      int atom = atomids[i][j];
      if (atom < 0)
         continue;
      for (int k = 0; k < ngrps_nn; k++) {
         if (grps_nn[k] == grplist[atom]) {
            return true;
         }
      }
   }
   return false;
}

}