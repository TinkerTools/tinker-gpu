#include "ff/energybuffer.h"
#include "seq/add.h"
#include "seq/launch.h"

namespace tinker {
__global__
static void emdtAddEnergy_cu1(size_t size, const EnergyBuffer restrict src, EnergyBuffer restrict e,
   EnergyBuffer restrict dl1, EnergyBuffer restrict dl2, double wa, double wb, double wc)
{
   using T = EnergyBufferTraits::type;
   for (size_t i = ITHREAD; i < size; i += STRIDE) {
      const double s = toFloatGrad<double>(src[i]);
      e[i] += floatTo<T>(wa * s);
      if (dl1)
         dl1[i] += floatTo<T>(wb * s);
      if (dl2)
         dl2[i] += floatTo<T>(wc * s);
   }
}

void emdtAddEnergy_cu(const EnergyBuffer src, EnergyBuffer e, EnergyBuffer dl1, EnergyBuffer dl2, double wa, double wb,
   double wc)
{
   launch_k1s(g::s0, bufferSize(), emdtAddEnergy_cu1, bufferSize(), src, e, dl1, dl2, wa, wb, wc);
}

__global__
static void emdtAddVirial_cu1(size_t size, const VirialBuffer restrict src, VirialBuffer restrict v,
   VirialBuffer restrict dv, double wa, double wb)
{
   using T = VirialBufferTraits::type;
   for (size_t i = ITHREAD; i < size; i += STRIDE) {
      const double s = toFloatGrad<double>(src[0][i]);
      v[0][i] += floatTo<T>(wa * s);
      if (dv)
         dv[0][i] += floatTo<T>(wb * s);
   }
}

void emdtAddVirial_cu(const VirialBuffer src, VirialBuffer v, VirialBuffer dv, double wa, double wb)
{
   const size_t size = bufferSize() * VirialBufferTraits::value;
   launch_k1s(g::s0, size, emdtAddVirial_cu1, size, src, v, dv, wa, wb);
}
}
