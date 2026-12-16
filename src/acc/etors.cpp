#include "ff/energy.h"
#include "ff/evalence.h"
#include "ff/tbias.h"
#include "seq/torsion.h"
#include "seq/tortor.h"

namespace tinker {
// The torsional terms of a set of torsions, shared by the torsions and the
// torsional bias, whose terms have the same form (etbias1.f).
template <class Ver>
static void etors_acc1(int nt, const int (*it)[4], const real (*t1)[4], const real (*t2)[4], const real (*t3)[4],
   const real (*t4)[4], const real (*t5)[4], const real (*t6)[4], EnergyBuffer ebuf, VirialBuffer vbuf,
   grad_prec* gxbuf, grad_prec* gybuf, grad_prec* gzbuf)
{
   constexpr bool do_e = Ver::e;
   constexpr bool do_v = Ver::v;
   size_t bufsize = bufferSize();

   #pragma acc parallel loop independent async\
               deviceptr(x,y,z,gxbuf,gybuf,gzbuf,\
               it,t1,t2,t3,t4,t5,t6,\
               ebuf,vbuf)
   for (int i = 0; i < nt; ++i) {
      int offset = i & (bufsize - 1);
      real e, vxx, vyx, vzx, vyy, vzy, vzz;
      dk_tors<Ver>(e, vxx, vyx, vzx, vyy, vzy, vzz,

         gxbuf, gybuf, gzbuf,

         torsunit, i, it,

         t1, t2, t3, t4, t5, t6,

         x, y, z);
      if CONSTEXPR (do_e)
         atomic_add(e, ebuf, offset);
      if CONSTEXPR (do_v)
         atomic_add(vxx, vyx, vzx, vyy, vzy, vzz, vbuf, offset);
   } // end for (int i)
}

template <class... Ts>
static void etors_acc2(int vers, Ts... a)
{
   if (vers == calc::v0 || vers == calc::v3)
      etors_acc1<calc::V0>(a...);
   else if (vers == calc::v1)
      etors_acc1<calc::V1>(a...);
   else if (vers == calc::v4)
      etors_acc1<calc::V4>(a...);
   else if (vers == calc::v5)
      etors_acc1<calc::V5>(a...);
   else if (vers == calc::v6)
      etors_acc1<calc::V6>(a...);
}

void etors_acc(int vers)
{
   etors_acc2(vers, ntors, itors, tors1, tors2, tors3, tors4, tors5, tors6, et, vir_et, detx, dety, detz);
}

// the grids of the biased bitorsions (etbias1.f)
template <class Ver>
static void etgbias_acc1(EnergyBuffer ebuf, VirialBuffer vbuf, grad_prec* gxbuf, grad_prec* gybuf, grad_prec* gzbuf)
{
   constexpr bool do_e = Ver::e;
   constexpr bool do_v = Ver::v;
   size_t bufsize = bufferSize();

   #pragma acc parallel loop independent async\
               deviceptr(x,y,z,gxbuf,gybuf,gzbuf,\
               itgbias,tgnx,tgny,tgx,tgy,tgf,tgfx,tgfy,tgfxy,\
               ebuf,vbuf)
   for (int i = 0; i < ntgbias; ++i) {
      int offset = i & (bufsize - 1);
      real e, vxx, vyx, vzx, vyy, vzy, vzz;
      dk_tgbias<Ver>(e, vxx, vyx, vzx, vyy, vzy, vzz,

         gxbuf, gybuf, gzbuf,

         ttorunit, i, itgbias,

         tgnx, tgny, tgx, tgy, tgf, tgfx, tgfy, tgfxy,

         x, y, z);
      if CONSTEXPR (do_e)
         atomic_add(e, ebuf, offset);
      if CONSTEXPR (do_v)
         atomic_add(vxx, vyx, vzx, vyy, vzy, vzz, vbuf, offset);
   } // end for (int i)
}

template <class... Ts>
static void etgbias_acc2(int vers, Ts... a)
{
   if (vers == calc::v0 || vers == calc::v3)
      etgbias_acc1<calc::V0>(a...);
   else if (vers == calc::v1)
      etgbias_acc1<calc::V1>(a...);
   else if (vers == calc::v4)
      etgbias_acc1<calc::V4>(a...);
   else if (vers == calc::v5)
      etgbias_acc1<calc::V5>(a...);
   else if (vers == calc::v6)
      etgbias_acc1<calc::V6>(a...);
}

// the torsional terms of the biased torsions, then the grids of the biased
// bitorsions (etbias1.f)
void etbias_acc(int vers, EnergyBuffer ebuf, VirialBuffer vbuf, grad_prec* gxbuf, grad_prec* gybuf, grad_prec* gzbuf)
{
   etors_acc2(vers, ntbias, itbias, tbias1, tbias2, tbias3, tbias4, tbias5, tbias6, ebuf, vbuf, gxbuf, gybuf, gzbuf);
   if (ntgbias > 0)
      etgbias_acc2(vers, ebuf, vbuf, gxbuf, gybuf, gzbuf);
}
}
