#include "ff/energy.h"
#include "ff/evalence.h"
#include "seq/pitors.h"

namespace tinker {
template <class Ver>
void epitors_acc1()
{
   constexpr bool do_e = Ver::e;
   constexpr bool do_v = Ver::v;
   size_t bufsize = bufferSize();

   #pragma acc parallel loop independent async\
               deviceptr(x,y,z,deptx,depty,deptz,\
               ipit,kpit,\
               ept,vir_ept)
   for (int i = 0; i < npitors; ++i) {
      int offset = i & (bufsize - 1);
      real e, vxx, vyx, vzx, vyy, vzy, vzz;
      dk_pitors<Ver>(e, vxx, vyx, vzx, vyy, vzy, vzz,

         deptx, depty, deptz,

         ptorunit, i, ipit, kpit,

         x, y, z);
      if CONSTEXPR (do_e)
         atomic_add(e, ept, offset);
      if CONSTEXPR (do_v)
         atomic_add(vxx, vyx, vzx, vyy, vzy, vzz, vir_ept, offset);
   } // end for (int i)
}

void epitors_acc(int vers)
{
   // the interactions are not counted, so v3 is v0
   versDispatch<calc::V0, calc::V1, calc::V4, calc::V5, calc::V6>(vers & ~calc::analyz, __func__,
      [](auto v) { epitors_acc1<decltype(v)>(); });
}
}
