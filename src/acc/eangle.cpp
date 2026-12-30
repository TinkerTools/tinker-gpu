#include "ff/energy.h"
#include "ff/evalence.h"
#include "seq/angle.h"

namespace tinker {
template <class Ver>
void eangle_acc1()
{
   constexpr bool do_e = Ver::e;
   constexpr bool do_v = Ver::v;
   size_t bufsize = bufferSize();

   #pragma acc parallel loop independent async\
               deviceptr(x,y,z,deax,deay,deaz,\
               iang,anat,ak,afld,angtyp,\
               ea,vir_ea)
   for (int i = 0; i < nangle; ++i) {
      int offset = i & (bufsize - 1);
      real e, vxx, vyx, vzx, vyy, vzy, vzz;
      dk_angle<Ver>(e, vxx, vyx, vzx, vyy, vzy, vzz,

         deax, deay, deaz,

         angtyp, angunit, i, iang, anat, ak, afld,

         cang, qang, pang, sang,

         x, y, z);
      if CONSTEXPR (do_e)
         atomic_add(e, ea, offset);
      if CONSTEXPR (do_v)
         atomic_add(vxx, vyx, vzx, vyy, vzy, vzz, vir_ea, offset);
   } // end for (int i)
}

void eangle_acc(int vers)
{
   // the interactions are not counted, so v3 is v0
   versDispatch<calc::V0, calc::V1, calc::V4, calc::V5, calc::V6>(vers & ~calc::analyz, __func__,
      [](auto v) { eangle_acc1<decltype(v)>(); });
}
}
