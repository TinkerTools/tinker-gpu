#include "ff/energy.h"
#include "ff/evalence.h"
#include "seq/opbend.h"

namespace tinker {
template <class Ver>
void eopbend_acc1()
{
   constexpr bool do_e = Ver::e;
   constexpr bool do_v = Ver::v;
   size_t bufsize = bufferSize();

   #pragma acc parallel loop independent async\
               deviceptr(x,y,z,deopbx,deopby,deopbz,\
               iopb,opbk,iang,\
               eopb,vir_eopb)
   for (int iopbend = 0; iopbend < nopbend; ++iopbend) {
      int offset = iopbend & (bufsize - 1);
      real e, vxx, vyx, vzx, vyy, vzy, vzz;
      dk_opbend<Ver>(e, vxx, vyx, vzx, vyy, vzy, vzz,

         deopbx, deopby, deopbz,

         opbtyp, opbunit, iopbend, iopb, opbk, iang, copb, qopb, popb, sopb,

         x, y, z);
      if CONSTEXPR (do_e)
         atomic_add(e, eopb, offset);
      if CONSTEXPR (do_v)
         atomic_add(vxx, vyx, vzx, vyy, vzy, vzz, vir_eopb, offset);
   } // end for (int iopbend)
}

void eopbend_acc(int vers)
{
   // the interactions are not counted, so v3 is v0
   versDispatch<calc::V0, calc::V1, calc::V4, calc::V5, calc::V6>(vers & ~calc::analyz, __func__,
      [](auto v) { eopbend_acc1<decltype(v)>(); });
}
}
