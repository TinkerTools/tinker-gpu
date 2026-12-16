#include "ff/atom.h"
#include "ff/evalence.h"
#include "ff/tbias.h"
#include "seq/launch.h"
#include "seq/torsion.h"
#include "seq/tortor.h"
#include <algorithm>

namespace tinker {
// The bias terms are torsional terms on the biased torsions and grids on the
// biased bitorsions (etbias1.f). A thread adds its sums to the buffers only if
// it has a term.
template <class Ver>
__global__
static void etbias_cu1(int ntbias, int ntgbias, EnergyBuffer restrict ebuf, VirialBuffer restrict vbuf,
   grad_prec* restrict gxbuf, grad_prec* restrict gybuf, grad_prec* restrict gzbuf, real torsunit,
   const int (*restrict itbias)[4], const real (*restrict tbias1)[4], const real (*restrict tbias2)[4],
   const real (*restrict tbias3)[4], const real (*restrict tbias4)[4], const real (*restrict tbias5)[4],
   const real (*restrict tbias6)[4], real ttorunit, const int (*restrict itgbias)[7], const int* restrict tgnx,
   const int* restrict tgny, const real (*restrict tgx)[ktrtor::maxtgrd], const real (*restrict tgy)[ktrtor::maxtgrd],
   const real (*restrict tgf)[ktrtor::maxtgrd2], const real (*restrict tgfx)[ktrtor::maxtgrd2],
   const real (*restrict tgfy)[ktrtor::maxtgrd2], const real (*restrict tgfxy)[ktrtor::maxtgrd2],
   const real* restrict x, const real* restrict y, const real* restrict z)
{
   constexpr bool do_e = Ver::e;
   constexpr bool do_v = Ver::v;
   const int ithread = ITHREAD;
   if (ithread >= ntbias and ithread >= ntgbias)
      return;

   using ebuf_prec = EnergyBufferTraits::type;
   using vbuf_prec = VirialBufferTraits::type;
   ebuf_prec etl;
   vbuf_prec vtlxx, vtlyx, vtlzx, vtlyy, vtlzy, vtlzz;
   if CONSTEXPR (do_e)
      etl = 0;
   if CONSTEXPR (do_v)
      vtlxx = 0, vtlyx = 0, vtlzx = 0, vtlyy = 0, vtlzy = 0, vtlzz = 0;
   // adds one term to the sums of the thread
   auto addTerm = [&](const real& e, const real& vxx, const real& vyx, const real& vzx, const real& vyy,
                     const real& vzy, const real& vzz) {
      if CONSTEXPR (do_e)
         etl += floatTo<ebuf_prec>(e);
      if CONSTEXPR (do_v) {
         vtlxx += floatTo<vbuf_prec>(vxx);
         vtlyx += floatTo<vbuf_prec>(vyx);
         vtlzx += floatTo<vbuf_prec>(vzx);
         vtlyy += floatTo<vbuf_prec>(vyy);
         vtlzy += floatTo<vbuf_prec>(vzy);
         vtlzz += floatTo<vbuf_prec>(vzz);
      }
   };

   for (int i = ithread; i < ntbias; i += STRIDE) {
      real e, vxx, vyx, vzx, vyy, vzy, vzz;
      dk_tors<Ver>(e, vxx, vyx, vzx, vyy, vzy, vzz, gxbuf, gybuf, gzbuf, torsunit, i, itbias, tbias1, tbias2, tbias3,
         tbias4, tbias5, tbias6, x, y, z);
      addTerm(e, vxx, vyx, vzx, vyy, vzy, vzz);
   }

   for (int i = ithread; i < ntgbias; i += STRIDE) {
      real e, vxx, vyx, vzx, vyy, vzy, vzz;
      dk_tgbias<Ver>(e, vxx, vyx, vzx, vyy, vzy, vzz, gxbuf, gybuf, gzbuf, ttorunit, i, itgbias, tgnx, tgny, tgx, tgy,
         tgf, tgfx, tgfy, tgfxy, x, y, z);
      addTerm(e, vxx, vyx, vzx, vyy, vzy, vzz);
   }

   if CONSTEXPR (do_e)
      atomic_add(etl, ebuf, ithread);
   if CONSTEXPR (do_v)
      atomic_add(vtlxx, vtlyx, vtlzx, vtlyy, vtlzy, vtlzz, vbuf, ithread);
}

// one thread per torsion or bitorsion, whichever are more, as launch_k1b
// sizes other buffered kernels
template <class Ver, class... Ts>
static void etbias_cu2(Ts... a)
{
   launch_k1b(g::s0, std::max(ntbias, ntgbias), etbias_cu1<Ver>, ntbias, ntgbias, a..., torsunit, itbias, tbias1,
      tbias2, tbias3, tbias4, tbias5, tbias6, ttorunit, itgbias, tgnx, tgny, tgx, tgy, tgf, tgfx, tgfy, tgfxy, x, y, z);
}

template <class... Ts>
static void etbias_cu3(int vers, Ts... a)
{
   if (vers == calc::v0 || vers == calc::v3)
      etbias_cu2<calc::V0>(a...);
   else if (vers == calc::v1)
      etbias_cu2<calc::V1>(a...);
   else if (vers == calc::v4)
      etbias_cu2<calc::V4>(a...);
   else if (vers == calc::v5)
      etbias_cu2<calc::V5>(a...);
   else if (vers == calc::v6)
      etbias_cu2<calc::V6>(a...);
}

void etbias_cu(int vers, EnergyBuffer ebuf, VirialBuffer vbuf, grad_prec* gxbuf, grad_prec* gybuf, grad_prec* gzbuf)
{
   etbias_cu3(vers, ebuf, vbuf, gxbuf, gybuf, gzbuf);
}
}
