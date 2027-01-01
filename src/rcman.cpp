#include "tool/rcman.h"
#include "tool/error.h"
#include <cstddef>
#include <vector>

namespace tinker {
namespace {
// while initialize() runs: the modules whose allocation has finished, in order
std::vector<void (*)(RcOp)>* s_allocated = nullptr;

// points s_allocated at a list for as long as it lives
struct AllocatedScope
{
   explicit AllocatedScope(std::vector<void (*)(RcOp)>& v)
   {
      s_allocated = &v;
   }
   ~AllocatedScope()
   {
      s_allocated = nullptr;
   }
   AllocatedScope(const AllocatedScope&) = delete;
   AllocatedScope& operator=(const AllocatedScope&) = delete;
};
}

void versMissing(int vers, const char* name, const char* why)
{
   std::string s = format("%s does not take version %d", name, vers);
   if (why)
      s += format(": %s", why);
   TINKER_THROW(s);
}

ResourceManagement::ResourceManagement(void (*f)(RcOp), RcOp op)
   : m_f(f)
   , m_op(op)
{
   if (not(m_op & RcOp::DEALLOC)) {
      const std::size_t mark = (s_allocated ? s_allocated->size() : 0);
      m_f(m_op);
      // a module that nests its own RcMan objects, such as elecData, frees
      // them in its DEALLOC: keep it in place of them, not beside them
      if (s_allocated and (m_op & RcOp::ALLOC)) {
         s_allocated->resize(mark);
         s_allocated->push_back(m_f);
      }
   }
}

ResourceManagement::~ResourceManagement()
{
   if (m_op == RcOp::DEALLOC) {
      m_f(m_op);
   }
}

void initialize()
{
   RcOp op = RcOp::ALLOC | RcOp::INIT;
   std::vector<void (*)(RcOp)> allocated;
   try {
      AllocatedScope scope(allocated);
      deviceData(op);
   } catch (...) {
      // a module refused the setup: free the ones before it in reverse order,
      // as finish() would, so that a caught refusal leaves no device memory
      // behind; keep the first exception
      for (auto f = allocated.rbegin(); f != allocated.rend(); ++f) {
         try {
            (*f)(RcOp::DEALLOC);
         } catch (...) {
         }
      }
      throw;
   }
}

void finish()
{
   RcOp op = RcOp::DEALLOC;
   deviceData(op);
}
}

#include "math/random.h"
#include "tool/gpucard.h"
#include "tool/platform.h"

#include "ff/amoeba/induce.h"
#include "ff/box.h"
#include "ff/dlmda.h"
#include "ff/energy.h"
#include "ff/molecule.h"
#include "ff/nblist.h"
#include "ff/potent.h"
#include "ff/prolate.h"
#include "ff/watermc.h"
#include "md/misc.h"
#include "md/pq.h"
#include "md/rattle.h"
#include "nn/nn.h"
#include "tool/cudalib.h"

namespace tinker {
void deviceData(RcOp op)
{
   // host
   RcMan rand42{randomData, op};
   RcMan pf42{platformData, op};
   RcMan gpu42{gpuData, op};
   RcMan nn42{nnData, op};

   // device
   RcMan cl42{cudalibData, op};

   RcMan box42{boxData, op};
   RcMan n42{nData, op};
   RcMan mass42{massData, op};
   RcMan atomic42{atomicData, op};
   RcMan xyz42{xyzData, op};
   RcMan cpl42{coupleData, op};
   RcMan molecule42{moleculeData, op};
   RcMan group42{groupData, op};
   RcMan prolate42{prolateData, op};
   RcMan unsupported42{unsupportedData, op};

   RcMan energy42{energyData, op};
   RcMan wiggle42{induceWiggleData, op};

   // Neighbor lists must be initialized after potential initialization.
   // xred, yred, and zred need to be initialized in vdw (Halgren 14-7)
   // and will be used in nblist setups.
   RcMan nbl42{nblistData, op};
   RcMan dlmda42{dlmdaData2, op};
   RcMan wmc42{waterMcData, op};

   RcMan rattle42{rattleData, op};
   RcMan vel42{mdVelData, op};
   RcMan md42{mdData, op};
}
}
