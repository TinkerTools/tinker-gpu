#include "ff/energy.h"
#include "ff/evalence.h"
#include "seq/bond.h"

namespace tinker {
template <class Ver>
void ebond_acc1()
{
   constexpr bool do_e = Ver::e;
   constexpr bool do_v = Ver::v;
   size_t bufsize = bufferSize();

   #pragma acc parallel loop independent async\
               deviceptr(x,y,z,debx,deby,debz,\
               ibnd,bl,bk,\
               eb,vir_eb)
   for (int i = 0; i < nbond; ++i) {
      int offset = i & (bufsize - 1);
      real e, vxx, vyx, vzx, vyy, vzy, vzz;
      dk_bond<Ver>(e, vxx, vyx, vzx, vyy, vzy, vzz,

         debx, deby, debz,

         bndtyp, bndunit, i, ibnd, bl, bk, cbnd, qbnd,

         x, y, z);
      if CONSTEXPR (do_e)
         atomic_add(e, eb, offset);
      if CONSTEXPR (do_v)
         atomic_add(vxx, vyx, vzx, vyy, vzy, vzz, vir_eb, offset);
   } // end for (int i)
}

void ebond_acc(int vers)
{
   // the interactions are not counted, so v3 is v0
   versDispatch<calc::V0, calc::V1, calc::V4, calc::V5, calc::V6>(vers & ~calc::analyz, __func__,
      [](auto v) { ebond_acc1<decltype(v)>(); });
}
}
