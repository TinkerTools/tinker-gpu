#include "ff/nblist.h"
#include "ff/amoeba/induce.h"
#include "ff/atom.h"
#include "ff/echarge.h"
#include "ff/echglj.h"
#include "ff/elec.h"
#include "ff/energy.h"
#include "ff/evdw.h"
#include "ff/hippo/edisp.h"
#include "ff/hippo/erepel.h"
#include "ff/modamoeba.h"
#include "ff/modhippo.h"
#include "ff/potent.h"
#include "ff/spatial.h"
#include "ff/switch.h"
#include "nn/nn.h"
#include "tool/argkey.h"
#include "tool/externfunc.h"
#include "tool/iofortstr.h"
#include "tool/platform.h"
#include "tool/thrustcache.h"
#include <tinker/detail/bound.hh>
#include <tinker/detail/limits.hh>
#include <tinker/detail/mplpot.hh>
#include <tinker/detail/neigh.hh>
#include <tinker/detail/polpot.hh>
#include <tinker/detail/vdwpot.hh>
#include <algorithm>

namespace tinker {
NBList::~NBList()
{
   darray::deallocate(nlst, lst, update, xold, yold, zold);
}
}

namespace tinker {
Nbl vlistVersion()
{
   Nbl u;
   if (not use(Potent::VDW)) {
      u = Nbl::UNDEFINED;
   } else if (vdwtyp != Vdw::HAL) {
      u = Nbl::UNDEFINED;
   } else if (!limits::use_vlist) {
#if TINKER_GPULANG_CUDA
      u = Nbl::SPATIAL;
#else
      u = Nbl::DOUBLE_LOOP, pltfm_config = Platform::ACC;
#endif
   } else if (!bound::use_bounds) {
#if TINKER_GPULANG_CUDA
      u = Nbl::SPATIAL;
#else
      u = Nbl::VERLET, pltfm_config = Platform::ACC;
#endif
   } else {
#if TINKER_CUDART
      if (pltfm_config & Platform::CUDA)
         u = Nbl::SPATIAL;
      else
#endif
         u = Nbl::VERLET, pltfm_config = Platform::ACC;
   }
   return u;
}

Nbl clistVersion()
{
   Nbl u;
   // First, forget about VDW, only check partial charge models.
   if (not use(Potent::CHARGE) /* and not use(Potent::SOLV) */) {
      u = Nbl::UNDEFINED;
   } else if (!limits::use_clist) {
#if TINKER_GPULANG_CUDA
      u = Nbl::SPATIAL;
#else
      u = Nbl::DOUBLE_LOOP, pltfm_config = Platform::ACC;
#endif
   } else if (!bound::use_bounds) {
#if TINKER_GPULANG_CUDA
      u = Nbl::SPATIAL;
#else
      u = Nbl::VERLET, pltfm_config = Platform::ACC;
#endif
   } else {
#if TINKER_CUDART
      if (pltfm_config & Platform::CUDA)
         u = Nbl::SPATIAL;
      else
#endif
         u = Nbl::VERLET, pltfm_config = Platform::ACC;
   }
   if (u != Nbl::UNDEFINED)
      return u;
   // Then, check VDW if no partial charge term is in use.
   if (not use(Potent::VDW)) {
      u = Nbl::UNDEFINED;
   } else if (vdwtyp == Vdw::HAL) {
      u = Nbl::UNDEFINED;
   } else if (!limits::use_vlist) {
#if TINKER_GPULANG_CUDA
      u = Nbl::SPATIAL;
#else
      u = Nbl::DOUBLE_LOOP, pltfm_config = Platform::ACC;
#endif
   } else if (!bound::use_bounds) {
#if TINKER_GPULANG_CUDA
      u = Nbl::SPATIAL;
#else
      u = Nbl::VERLET, pltfm_config = Platform::ACC;
#endif
   } else {
#if TINKER_CUDART
      if (pltfm_config & Platform::CUDA)
         u = Nbl::SPATIAL;
      else
#endif
         u = Nbl::VERLET, pltfm_config = Platform::ACC;
   }
   return u;
}

real mlistCutoff()
{
   return useEwald() ? switchOff(Switch::EWALD) : switchOff(Switch::MPOLE);
}

Nbl mlistVersion()
{
   Nbl u;
   if (not use(Potent::MPOLE) and not use(Potent::POLAR) and not use(Potent::CHGTRN)
      and not use(Potent::REPULS) /* and not use(Potent::SOLV) */) {
      u = Nbl::UNDEFINED;
   } else if (!limits::use_mlist) {
#if TINKER_GPULANG_CUDA
      u = Nbl::SPATIAL;
#else
      u = Nbl::DOUBLE_LOOP, pltfm_config = Platform::ACC;
#endif
   } else if (!bound::use_bounds) {
#if TINKER_GPULANG_CUDA
      u = Nbl::SPATIAL;
#else
      u = Nbl::VERLET, pltfm_config = Platform::ACC;
#endif
   } else {
#if TINKER_CUDART
      if (pltfm_config & Platform::CUDA)
         u = Nbl::SPATIAL;
      else
#endif
         u = Nbl::VERLET, pltfm_config = Platform::ACC;
   }
   return u;
}

Nbl ulistVersion()
{
   Nbl u;
   if (not use(Potent::POLAR) or nblistKeepsCuda()) {
      // the preconditioner of the CUDA solver takes its pairs from the solver's list
      u = Nbl::UNDEFINED;
   } else if (!limits::use_ulist) {
      // if usolvcut > 0, the preconditioner is still used even though use_ulist is false
      if (switchOff(Switch::USOLVE) <= 0)
         u = Nbl::UNDEFINED;
      else
         u = Nbl::DOUBLE_LOOP, pltfm_config = Platform::ACC;
   } else {
      u = Nbl::VERLET, pltfm_config = Platform::ACC;
   }
   return u;
}

bool dispOnMlist()
{
   // the other models have no room for the scaled pairs of dispersion in the list
   const bool hippo = mplpot::use_chgpen and not polpot::use_tholed;
   return useDEwald() and hippo and nblistKeepsCuda() and mlistVersion() == Nbl::SPATIAL
      and switchOff(Switch::DEWALD) <= mlistCutoff();
}

Nbl dsplistVersion()
{
   Nbl u;
   if (not use(Potent::DISP) or dispOnMlist()) {
      u = Nbl::UNDEFINED;
   } else if (!limits::use_dlist) {
#if TINKER_GPULANG_CUDA
      u = Nbl::SPATIAL;
#else
      u = Nbl::DOUBLE_LOOP, pltfm_config = Platform::ACC;
#endif
   } else if (!bound::use_bounds) {
#if TINKER_GPULANG_CUDA
      u = Nbl::SPATIAL;
#else
      u = Nbl::VERLET, pltfm_config = Platform::ACC;
#endif
   } else {
#if TINKER_CUDART
      if (pltfm_config & Platform::CUDA)
         u = Nbl::SPATIAL;
      else
#endif
         u = Nbl::VERLET, pltfm_config = Platform::ACC;
   }
   return u;
}

Nbl nnlistVersion()
{
   Nbl u;
   if (not(use(Potent::NNVAL) | use(Potent::NNMET))) {
      u = Nbl::UNDEFINED;
   } else {
      u = Nbl::SPATIAL;
   }
   return u;
}

bool nblistKeepsCuda()
{
   if (not(pltfm_config & Platform::CUDA))
      return false;
#if TINKER_GPULANG_CUDA
   return true;
#else
   const bool charge = use(Potent::CHARGE), vdw = use(Potent::VDW), polar = use(Potent::POLAR);
   FstrView typ = vdwpot::vdwtyp;
   const bool mpole = use(Potent::MPOLE) or polar or use(Potent::CHGTRN) or use(Potent::REPULS);
   const bool disp = use(Potent::DISP);
   if (not charge and not vdw and not mpole and not disp) // no list to choose
      return true;
   // clistVersion() goes by the charges alone if there are any
   if ((charge and not limits::use_clist) or (vdw and not limits::use_vlist and (typ == "BUFFERED-14-7" or not charge)))
      return false;
   if ((mpole and not limits::use_mlist) or (disp and not limits::use_dlist))
      return false;
   return bound::use_bounds;
#endif
}
}

namespace tinker {
#if TINKER_CUDART
static bool alloc_thrust_cache;
#endif

// In the gas phase calculation where neighbor list is not used, we should
// always first check the value of `maxn`. If `maxn` is equal to 1, it means
// the value of cutoff can even be `INF`.
// \see cutoffs.f
static int nblistMaxlst(int maxn, double cutoff, double buffer)
{
   if (maxn > 1) {
      double buf = (cutoff + buffer);
      double buf3 = buf * buf * buf + 100; // empirical formula
      int limit;
      // assuming buf3 does not overflow
      // compare buf3 to 0x10000000 while max of int == 0x7FFFFFFF
      if (buf3 > 0x10000000)
         limit = maxn;
      else
         limit = buf3;
      int ans = std::min(limit, maxn);
      if (ans > 1) {
         const int magic = 32;
         ans = (ans + magic - 1) / magic;
         ans *= magic;
      }
      return ans;
   } else {
      return 1;
   }
}

// RcOp::ALLOC
static void nblistAlloc(Nbl version, NBListUnit& nblu, int maxn, real cutoff, real buffer, const real* x, const real* y,
   const real* z)
{
   if (version & Nbl::DOUBLE_LOOP)
      maxn = 1;

   nblu = NBListUnit::open();
   auto& st = *nblu;

   darray::allocate(n, &st.nlst);

   int maxlst = nblistMaxlst(maxn, cutoff, buffer);
   darray::allocate(maxlst * n, &st.lst);

   if (maxlst == 1) {
      st.update = nullptr;
      st.xold = nullptr;
      st.yold = nullptr;
      st.zold = nullptr;
   } else {
      darray::allocate(n, &st.update, &st.xold, &st.yold, &st.zold);
   }

   st.x = x;
   st.y = y;
   st.z = z;

   st.maxnlst = maxlst;
   st.cutoff = cutoff;
   st.buffer = buffer;

   nblu.deviceptrUpdate(st, g::q0);
   waitFor(g::q0);
}

// RcOp::ALLOC
// prune: distance the list is pruned to on every update, 0 to keep the buffered list.
static void spatialAlloc( //
   SpatialUnit& unt, int n, real cut, real buf, real prune, const real* x, const real* y, const real* z,
   int nstype,                           //
   int ns1 = 0, int (*js1)[2] = nullptr, //
   int ns2 = 0, int (*js2)[2] = nullptr, //
   int ns3 = 0, int (*js3)[2] = nullptr, //
   int ns4 = 0, int (*js4)[2] = nullptr, //
   bool nblist4nn = false)
{
#if TINKER_CUDART
   Spatial::dataAlloc(unt, n, cut, buf, x, y, z, nstype, //
      ns1, js1, ns2, js2, ns3, js3, ns4, js4, nblist4nn, prune);
   alloc_thrust_cache = true;
#endif
}

// LIST-PRUNE [ON / OFF]: the lists are pruned unless the keyword says OFF, NONE, NO or FALSE.
static bool listPrune()
{
   std::string v;
   getKV("LIST-PRUNE", v, "ON");
   return not(v == "OFF" or v == "NONE" or v == "NO" or v == "FALSE");
}

// RcOp::INIT
TINKER_FVOID1(acc1, cu0, nblistBuild, NBListUnit);
static void nblistBuild(NBListUnit u)
{
   TINKER_FCALL1(acc1, cu0, nblistBuild, u);
}

// RcOp::INIT
static void spatialBuild(SpatialUnit unt)
{
   Spatial::dataInit(unt);
}

void nblistData(RcOp op)
{
   if (not useEnergyData())
      return;

   if (op & RcOp::DEALLOC) {
      NBListUnit::clear();
      vlist_unit.close();
      clist_unit.close();
      mlist_unit.close();
      ulist_unit.close();
      dsplist_unit.close();

#if TINKER_CUDART
      SpatialUnit::clear();
      cspatial_v2_unit.close();
      vspatial_v2_unit.close();
      mspatial_v2_unit.close();
      dspspatial_v2_unit.close();
      nnspatial_v2_unit.close();

      ThrustCache::deallocate();
#endif
   }

   const bool keeps_cuda = nblistKeepsCuda();
   if (op & RcOp::ALLOC) {
      assert(NBListUnit::size() == 0);
      assert(SpatialUnit::size() == 0);
   }

#if TINKER_CUDART
   alloc_thrust_cache = false;
#endif
   Nbl u = Nbl::UNDEFINED;
   double cut = 0;
   double buf = 0;
   // Distance each list is pruned to on every update; it must cover the cutoff of every kernel reading the list.
   // Only the multipole list is pruned, which several kernels read in a step. The vdw list gains less than its pruning
   // costs (water70: -91 us ehal, +83 us pruning, -0.3% overall), and so do the charge and dispersion lists, also read
   // once per step.
   const bool use_prune = listPrune();
   double prune = 0;

   // vlist
   u = vlistVersion();
   cut = switchOff(Switch::VDW);
   buf = neigh::lbuffer;
   prune = 0;
   if (u & (Nbl::DOUBLE_LOOP | Nbl::VERLET)) {
      auto& unt = vlist_unit;
      if (op & RcOp::ALLOC) {
         nblistAlloc(u, unt, 2500, cut, buf, xred, yred, zred);
      }
      if (op & RcOp::INIT) {
         ehalReduceXyz();
         nblistBuild(unt);
      }
   }
   if (u & Nbl::SPATIAL) {
      auto& un2 = vspatial_v2_unit;
      if (op & RcOp::ALLOC) {
         spatialAlloc(un2, n, cut, buf, prune, xred, yred, zred, 1, nvexclude, vexclude);
      }
      if (op & RcOp::INIT) {
         ehalReduceXyz();
         spatialBuild(un2);
      }
   }

   // clist
   u = clistVersion();
   cut = -1;
   if (use(Potent::CHARGE)) {
      cut = useEwald() ? switchOff(Switch::EWALD) : switchOff(Switch::CHARGE);
   }
   if (use(Potent::VDW)) {
      double vdw_cut = switchOff(Switch::VDW);
      if (vdwtyp != Vdw::HAL)
         cut = std::max(cut, vdw_cut);
   }
   buf = neigh::lbuffer;
   prune = 0;
   if (u & (Nbl::DOUBLE_LOOP | Nbl::VERLET)) {
      auto& unt = clist_unit;
      if (op & RcOp::ALLOC) {
         nblistAlloc(u, unt, 2500, cut, buf, x, y, z);
      }
      if (op & RcOp::INIT) {
         nblistBuild(unt);
      }
   }
   if (u & Nbl::SPATIAL) {
      auto& un2 = cspatial_v2_unit;
      if (op & RcOp::ALLOC) {
         spatialAlloc(un2, n, cut, buf, prune, x, y, z, 3, //
            ncexclude, cexclude, nvexclude, vexclude, ncvexclude, cvexclude);
      }
      if (op & RcOp::INIT) {
         spatialBuild(un2);
      }
   }

   // mlist
   u = mlistVersion();
   cut = mlistCutoff();
   buf = neigh::lbuffer;
   // The list also serves repulsion, exchange polarization, charge transfer, and dispersion within its cutoff.
   prune = use_prune ? std::max({cut, (double)switchOff(Switch::REPULS), (double)switchOff(Switch::CHGTRN)}) : 0;
   if (u & (Nbl::DOUBLE_LOOP | Nbl::VERLET)) {
      auto& unt = mlist_unit;
      if (op & RcOp::ALLOC) {
         nblistAlloc(u, unt, 2500, cut, buf, x, y, z);
      }
      if (op & RcOp::INIT) {
         nblistBuild(unt);
      }
   }
   if (u & Nbl::SPATIAL) {
      auto& un2 = mspatial_v2_unit;
      if (op & RcOp::ALLOC) {
         if (mplpot::use_chgpen and not polpot::use_tholed) { // HIPPO
            const bool disp = dispOnMlist();
            spatialAlloc(un2, n, cut, buf, prune, x, y, z, disp ? 3 : 2, nmdwexclude, mdwexclude, nrepexclude,
               repexclude, disp ? ndspexclude : 0, disp ? dspexclude : nullptr);
         } else if (mplpot::use_chgpen and polpot::use_tholed) { // AMOEBA Plus
            spatialAlloc(un2, n, cut, buf, prune, x, y, z, 3, nmdwexclude, mdwexclude, nmdpuexclude, mdpuexclude,
               nuexclude, uexclude);
         } else { // AMOEBA
            spatialAlloc(un2, n, cut, buf, prune, x, y, z, 4, nmdpuexclude, mdpuexclude, nmexclude, mexclude,
               ndpexclude, dpexclude, nuexclude, uexclude);
         }
      }
      if (op & RcOp::INIT) {
         spatialBuild(un2);
      }
   }

   // ulist
   u = ulistVersion();
   cut = switchOff(Switch::USOLVE);
   buf = neigh::pbuffer;
   if (u & (Nbl::DOUBLE_LOOP | Nbl::VERLET)) {
      auto& unt = ulist_unit;
      if (op & RcOp::ALLOC) {
         const int maxnlst = 500;
         nblistAlloc(u, unt, maxnlst, cut, buf, x, y, z);
      }
      if (op & RcOp::INIT) {
         nblistBuild(unt);
      }
   }

   // dsplist
   u = dsplistVersion();
   cut = useDEwald() ? switchOff(Switch::DEWALD) : switchOff(Switch::DISP);
   buf = neigh::lbuffer;
   prune = 0;
   if (u & (Nbl::DOUBLE_LOOP | Nbl::VERLET)) {
      auto& unt = dsplist_unit;
      if (op & RcOp::ALLOC) {
         nblistAlloc(u, unt, 2500, cut, buf, x, y, z);
      }
      if (op & RcOp::INIT) {
         nblistBuild(unt);
      }
   }
   if (u & Nbl::SPATIAL) {
      auto& un2 = dspspatial_v2_unit;
      if (op & RcOp::ALLOC) {
         spatialAlloc(un2, n, cut, buf, prune, x, y, z, 1, ndspexclude, dspexclude);
      }
      if (op & RcOp::INIT) {
         spatialBuild(un2);
      }
   }

   // nnlist
   u = nnlistVersion();
   cut = switchOff(Switch::NN);
   buf = neigh::lbuffer;
   prune = 0;
   if (u & Nbl::SPATIAL) {
      auto& un2 = nnspatial_v2_unit;
      if (op & RcOp::ALLOC) {
         spatialAlloc(un2, n, cut, buf, prune, x, y, z, 0, 0, nullptr, 0, nullptr, 0, nullptr, 0, nullptr, true);
      }
      if (op & RcOp::INIT) {
         spatialBuild(un2);
      }
   }

   // the split and the grids have been set up for the other platform
   if ((op & RcOp::ALLOC) and keeps_cuda != static_cast<bool>(pltfm_config & Platform::CUDA))
      TINKER_THROW("nblistKeepsCuda() does not agree with the neighbor lists.");

#if TINKER_CUDART
   if (alloc_thrust_cache)
      ThrustCache::allocate();
#endif
}
}

namespace tinker {
TINKER_FVOID1(acc1, cu0, nblistUpdate, NBListUnit);
static void nblistUpdate(NBListUnit u)
{
   TINKER_FCALL1(acc1, cu0, nblistUpdate, u);
}

TINKER_FVOID2(acc1, cu1, spatialCheck, int&, int, real, int*, const real*, const real*, const real*, real*, real*,
   real*);
static std::array<int, 3> s_free = {{-1, -1, -1}}; // the atoms of NblistFreeAtoms
static bool s_freeing = false;                     // and whether the lists have yet to take them
void spatialUpdate(SpatialUnit unt)
{
   auto& st = *unt;
   const bool freed = s_free[0] >= 0 and not st.nblist4nn;
   int answer = freed and s_freeing;
   if (not freed)
      TINKER_FCALL2(acc1, cu1, spatialCheck, answer, st.n, st.buffer, st.update, st.x, st.y, st.z, st.xold, st.yold,
         st.zold);
   if (answer) {
      for (int k = 0; k < 3; ++k)
         st.free[k] = freed ? s_free[k] : -1;
      Spatial::dataInit(unt);
   } else {
      Spatial::dataUpdateSorted(unt);
   }
}

NblistFreeAtoms::NblistFreeAtoms(const std::array<int, 3>& atoms)
{
   s_free = atoms;
   s_freeing = true;
   try {
      nblistRefresh();
   } catch (...) {
      s_free.fill(-1);
      s_freeing = false;
      throw;
   }
   s_freeing = false;
}

NblistFreeAtoms::~NblistFreeAtoms()
{
   s_free.fill(-1);
}

void nblistRefresh()
{
   if (not useEnergyData())
      return;

   Nbl u = Nbl::UNDEFINED;

   // vlist
   u = vlistVersion();
   if (u & (Nbl::DOUBLE_LOOP | Nbl::VERLET)) {
      auto& unt = vlist_unit;
      ehalReduceXyz();
      nblistUpdate(unt);
   }
   if (u & Nbl::SPATIAL) {
      auto& un2 = vspatial_v2_unit;
      ehalReduceXyz();
      spatialUpdate(un2);
   }

   // clist
   u = clistVersion();
   if (u & (Nbl::DOUBLE_LOOP | Nbl::VERLET)) {
      auto& unt = clist_unit;
      if (rc_flag & calc::traj) {
         unt->x = x;
         unt->y = y;
         unt->z = z;
         unt.deviceptrUpdate(*unt, g::q0);
      }
      nblistUpdate(unt);
   }
   if (u & Nbl::SPATIAL) {
      auto& un2 = cspatial_v2_unit;
      if (rc_flag & calc::traj) {
         un2->x = x;
         un2->y = y;
         un2->z = z;
      }
      spatialUpdate(un2);
   }

   // mlist
   u = mlistVersion();
   if (u & (Nbl::DOUBLE_LOOP | Nbl::VERLET)) {
      auto& unt = mlist_unit;
      if (rc_flag & calc::traj) {
         unt->x = x;
         unt->y = y;
         unt->z = z;
         unt.deviceptrUpdate(*unt, g::q0);
      }
      nblistUpdate(unt);
   }
   if (u & Nbl::SPATIAL) {
      auto& un2 = mspatial_v2_unit;
      if (rc_flag & calc::traj) {
         un2->x = x;
         un2->y = y;
         un2->z = z;
      }
      spatialUpdate(un2);
   }

   // ulist
   u = ulistVersion();
   if (u & (Nbl::DOUBLE_LOOP | Nbl::VERLET)) {
      auto& unt = ulist_unit;
      if (rc_flag & calc::traj) {
         unt->x = x;
         unt->y = y;
         unt->z = z;
         unt.deviceptrUpdate(*unt, g::q0);
      }
      nblistUpdate(unt);
   }

   // dsplist
   u = dsplistVersion();
   if (u & (Nbl::DOUBLE_LOOP | Nbl::VERLET)) {
      auto& unt = dsplist_unit;
      if (rc_flag & calc::traj) {
         unt->x = x;
         unt->y = y;
         unt->z = z;
         unt.deviceptrUpdate(*unt, g::q0);
      }
      nblistUpdate(unt);
   }
   if (u & Nbl::SPATIAL) {
      auto& un2 = dspspatial_v2_unit;
      if (rc_flag & calc::traj) {
         un2->x = x;
         un2->y = y;
         un2->z = z;
      }
      spatialUpdate(un2);
   }

   // nnlist
   u = nnlistVersion();
   if (u & Nbl::SPATIAL) {
      auto& un2 = nnspatial_v2_unit;
      if (rc_flag & calc::traj) {
         un2->x = x;
         un2->y = y;
         un2->z = z;
      }
      spatialUpdate(un2);
   }
}
}
