#include "ff/energy.h"
#include "ff/evalence.h"
#include "seq/urey.h"

namespace tinker {
template <class Ver>
void eurey_acc1()
{
   constexpr bool do_e = Ver::e;
   constexpr bool do_v = Ver::v;

   auto bufsize = bufferSize();

   #pragma acc parallel loop independent async\
               deviceptr(x,y,z,deubx,deuby,deubz,\
               iury,uk,ul,\
               eub,vir_eub)
   for (int i = 0; i < nurey; ++i) {
      int offset = i & (bufsize - 1);
      real e, vxx, vyx, vzx, vyy, vzy, vzz;
      dk_urey<Ver>(e, vxx, vyx, vzx, vyy, vzy, vzz,

         deubx, deuby, deubz,

         ureyunit, i, iury, uk, ul, cury, qury, x, y, z);
      if CONSTEXPR (do_e)
         atomic_add(e, eub, offset);
      if CONSTEXPR (do_v)
         atomic_add(vxx, vyx, vzx, vyy, vzy, vzz, vir_eub, offset);
   } // end for (int i)
}

void eurey_acc(int vers)
{
   // the interactions are not counted, so v3 is v0
   versDispatch<calc::V0, calc::V1, calc::V4, calc::V5, calc::V6>(vers & ~calc::analyz, __func__,
      [](auto v) { eurey_acc1<decltype(v)>(); });
}
}
