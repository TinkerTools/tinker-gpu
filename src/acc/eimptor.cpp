#include "ff/energy.h"
#include "ff/evalence.h"
#include "seq/imptor.h"

namespace tinker {
template <class Ver>
void eimptor_acc1()
{
   constexpr bool do_e = Ver::e;
   constexpr bool do_v = Ver::v;
   size_t bufsize = bufferSize();

   #pragma acc parallel loop independent async\
               deviceptr(x,y,z,deitx,deity,deitz,\
               iitors,itors1,itors2,itors3,\
               eit,vir_eit)
   for (int i = 0; i < nitors; ++i) {
      int offset = i & (bufsize - 1);
      real e, vxx, vyx, vzx, vyy, vzy, vzz;
      dk_imptor<Ver>(e, vxx, vyx, vzx, vyy, vzy, vzz,

         deitx, deity, deitz,

         itorunit, i, iitors, itors1, itors2, itors3, x, y, z);
      if CONSTEXPR (do_e)
         atomic_add(e, eit, offset);
      if CONSTEXPR (do_v)
         atomic_add(vxx, vyx, vzx, vyy, vzy, vzz, vir_eit, offset);
   }
}

void eimptor_acc(int vers)
{
   // the interactions are not counted, so v3 is v0
   versDispatch<calc::V0, calc::V1, calc::V4, calc::V5, calc::V6>(vers & ~calc::analyz, __func__,
      [](auto v) { eimptor_acc1<decltype(v)>(); });
}
}
