#include "ff/atom.h"
#include "ff/box.h"
#include "ff/colvar.h"
#include "ff/dlmda.h"
#include "ff/energy.h"
#include "ff/molecule.h"
#include "seq/colvar.h"
#include "seq/launch.h"
#include "tool/darray.h"
#include <algorithm>

namespace tinker {
// The one s >= 0 of every lane of the warp that has one, or -1 when no lane
// has one or they differ; called by every lane of the warp.
__device__
static int colvarWarpSet(int s)
{
   const unsigned valid = __ballot_sync(ALL_LANES, s >= 0);
   if (valid == 0)
      return -1;
   const int s0 = __shfl_sync(ALL_LANES, s, __ffs(valid) - 1);
   return (__all_sync(ALL_LANES, s < 0 or s == s0) ? s0 : -1);
}

// Adds the N values of a lane into sum[s] by fixed-point atomics; called by
// every lane of the warp. A lane with s < 0 adds nothing and must hold zeros.
// When every lane that adds has the same s (#colvarWarpSet), the warp adds
// its total with one set of atomics.
template <int N>
__device__
static void colvarWarpAdd(int s, real (&v)[N], grad_prec (*restrict sum)[N])
{
   const int s0 = colvarWarpSet(s);
   if (s0 >= 0) {
      #pragma unroll
      for (int k = 0; k < N; ++k)
         #pragma unroll
         for (int off = WARP_SIZE / 2; off > 0; off >>= 1)
            v[k] += __shfl_down_sync(ALL_LANES, v[k], off);
      s = ((threadIdx.x & (WARP_SIZE - 1)) == 0 ? s0 : -1);
   }
   if (s >= 0)
      #pragma unroll
      for (int k = 0; k < N; ++k)
         atomic_add(v[k], sum[s], k);
}

// The atoms the passes read.
struct ColvarAtoms
{
   const real *x, *y, *z;
   const double* mass;
   const int* molec; // molecule of each atom
   real rlim;        // the farthest a placed molecule center may be from where it is placed
};

// The sub-lambda of the restraints, and the buffers they add to.
struct ColvarTerm
{
   real lg, lg1, lg2; // the sub-lambda and its first two derivatives
   EnergyBuffer eg;
   VirialBuffer vir_eg;
   grad_prec *degx, *degy, *degz;
   // dE/dL, d2E/dL2, and the lambda derivatives of the virial and gradient
   EnergyBuffer dl1, dl2;
   VirialBuffer dvirdl;
   grad_prec *dfdlx, *dfdly, *dfdlz;
};

// The passes below are shared by the kernels of one pass each, for many atoms,
// and by the kernel that runs them all in one block (#colvarAll_cu1). Every
// lane of a warp takes the same trips through their loops.

// The first multiple of the warp size that is not less than n.
__device__
static int colvarWarpPad(int n)
{
   return (n + WARP_SIZE - 1) / WARP_SIZE * WARP_SIZE;
}

// One thread per entry of mcatom from e0 to e1 adds its share to the
// fixed-point center sum of its molecule row.
__device__
static void colvarMolPass(int e0, int e1, const Colvar& c, const ColvarAtoms& a)
{
   const int npad = colvarWarpPad(e1 - e0);
   for (int j = ITHREAD; j < npad; j += STRIDE) {
      const int e = e0 + j;
      int r = -1;
      real v[3] = {0, 0, 0};
      if (e < e1)
         colvarMolTerm(r, v, e, c.mcatom, c.mcown, c.mcref, c.mcminv, a.x, a.y, a.z, a.mass);
      colvarWarpAdd(r, v, c.mcsum);
   }
}

// One thread per entry of satom adds the entry's share to the fixed-point
// center sum of its set. A warp whose lanes all belong to one set adds its sum
// with a single set of atomics, so a large set does not pile every thread onto
// the same three addresses. With FIT, the entry also adds its share to the
// sums of every fit record of its set. With PLACE, an atom of a set spanning
// molecules is placed with its molecule whole.
template <bool FIT, bool PLACE>
__device__
static void colvarSumPass(const Colvar& c, const ColvarAtoms& a, TINKER_IMAGE_PARAMS)
{
   const int npad = colvarWarpPad(c.nsat);
   for (int j = ITHREAD; j < npad; j += STRIDE) {
      int s = -1;
      real p[3] = {0, 0, 0}, wm = 0;
      if (j < c.nsat) {
         colvarSetTerm(s, p, wm, j, c.sown, c.srange, c.satom, c.sminv, a.x, a.y, a.z, a.mass, a.molec,
            TINKER_IMAGE_ARGS);
         if CONSTEXPR (PLACE)
            colvarSetPlace(p, j, s, c.srange, c.satom, c.sctr, c.sanc, c.mcref, c.mcsum, a.rlim, c.wrapflag, a.x, a.y,
               a.z, TINKER_IMAGE_ARGS);
      }
      real v[3] = {wm * p[0], wm * p[1], wm * p[2]};
      colvarWarpAdd(s, v, c.ssum);

      if CONSTEXPR (FIT) {
         // the records of the set; when every lane in the warp is in one set
         // (or past the end), the same records in every lane, added per warp
         const int local = (s >= 0 ? j - c.srange[s][0] : 0);
         const int s0 = colvarWarpSet(s);
         if (s0 >= 0) {
            const int f1 = c.sfit[s0][1];
            for (int f = c.sfit[s0][0]; f < f1; ++f) {
               real u[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
               if (s >= 0)
                  colvarFitTerm(u, c.foff[f] + local, p, c.fwt, c.fyref);
               colvarWarpAdd(s >= 0 ? f : -1, u, c.fsum);
            }
         } else if (s >= 0) {
            const int f1 = c.sfit[s][1];
            for (int f = c.sfit[s][0]; f < f1; ++f) {
               real u[12];
               colvarFitTerm(u, c.foff[f] + local, p, c.fwt, c.fyref);
               for (int k = 0; k < 12; ++k)
                  atomic_add(u[k], c.fsum[f], k);
            }
         }
      }
   }
}

// One thread per fit record: its center and rotation.
__device__
static void colvarFitPass(const Colvar& c)
{
   for (int f = ITHREAD; f < c.nfit; f += STRIDE)
      colvarFitSolve(f, c.fsum, c.frot, c.fcen, c.feval, c.fevec);
}

// One warp per CV-PERMUTE record picks the labelling of its group: lane t
// places atoms t, t + 32, ... of the group once (R (p - xc), into prp), adds
// their w |rp - y|^2 for each labelling, and the butterfly sum gives every
// lane the same total, so all keep the same first lowest labelling; each lane
// then writes gref of its atoms, which the residual and slot passes read.
__device__
static void colvarPickPass(const Colvar& c, const ColvarAtoms& a, TINKER_IMAGE_PARAMS)
{
   // one record per warp (ITHREAD and STRIDE are bare sums and products, so
   // in parentheses)
   static_assert(BLOCK_DIM % WARP_SIZE == 0, "a block must hold whole warps");
   const int lane = threadIdx.x & (WARP_SIZE - 1);
   for (int r = (ITHREAD) / WARP_SIZE; r < c.nperm; r += (STRIDE) / WARP_SIZE) {
      const int off = c.prow[r][0], na = c.prow[r][1], nl = c.prow[r][2];
      const int i = c.gcv[c.pmap[off]];
      for (int k = lane; k < na; k += WARP_SIZE) {
         const int gk = c.pmap[off + k];
         real dx[3];
         colvarRmsdResidual(c.prp[gk], dx, gk, -1, i, c.iarg, c.srange, c.satom, c.gatom, c.frot, c.fcen, c.sref,
            a.x, a.y, a.z, a.molec, TINKER_IMAGE_ARGS, c.gplace, c.mcref, c.mcsum, a.rlim, c.wrapflag);
      }
      int best = 0;
      real cbest = 0;
      for (int l = 0; l < nl; ++l) {
         real cost = 0;
         for (int k = lane; k < na; k += WARP_SIZE) {
            const int gk = c.pmap[off + k], gr = c.pmap[off + l * na + k];
            const real d0 = c.prp[gk][0] - c.sref[gr][0], d1 = c.prp[gk][1] - c.sref[gr][1],
                       d2 = c.prp[gk][2] - c.sref[gr][2];
            cost += c.gwt[gk] * (d0 * d0 + d1 * d1 + d2 * d2);
         }
         #pragma unroll
         for (int m = WARP_SIZE / 2; m > 0; m >>= 1)
            cost += __shfl_xor_sync(ALL_LANES, cost, m);
         if (l == 0 or cost < cbest) {
            best = l;
            cbest = cost;
         }
      }
      for (int k = lane; k < na; k += WARP_SIZE)
         c.gref[c.pmap[off + k]] = c.pmap[off + best * na + k];
   }
}

// One thread per gradient slot; a slot of set A of an RMSD CV adds its share
// to the residual sums of the CV, from the reference gref gives it (its own
// from setup, or for a slot of a group as the pick pass wrote it).
__device__
static void colvarResidPass(const Colvar& c, const ColvarAtoms& a, TINKER_IMAGE_PARAMS)
{
   const int npad = colvarWarpPad(c.nslot);
   for (int g = ITHREAD; g < npad; g += STRIDE) {
      int i = -1;
      real v[13];
      if (g < c.nslot)
         colvarResidTerm(i, v, g, c.gcv, c.type, c.iarg, c.slot, c.srange, c.satom, c.gatom, c.frot, c.fcen, c.sref,
            c.gwt, a.x, a.y, a.z, a.molec, TINKER_IMAGE_ARGS, c.gplace, c.mcref, c.mcsum, a.rlim, c.wrapflag, nullptr,
            nullptr, nullptr, c.gref);
      else
         for (int k = 0; k < 13; ++k)
            v[k] = 0;
      colvarWarpAdd(i, v, c.csum);
   }
}

// One thread per gradient slot finishes the CV of the slot and writes the
// slot, adding the RESTRAIN-CV restraint of a restrained CV; run by no more
// threads than the energy buffer has entries, so each adds into its own.
template <class Ver, bool MORE>
__device__
static void colvarSlotPass(const Colvar& c, const ColvarAtoms& a, const ColvarTerm& t, TINKER_IMAGE_PARAMS)
{
   const int ithread = ITHREAD;
   for (int g = ithread; g < c.nslot; g += STRIDE) {
      real q, gsx, gsy, gsz;
      colvarSlot1<MORE>(q, gsx, gsy, gsz, g, c.gcv, c.type, c.val, c.w, c.grad, c.ssum, c.iarg, c.slot, c.srange,
         c.satom, c.sminv, a.x, a.y, a.z, a.mass, a.molec, TINKER_IMAGE_ARGS, c.gatom, c.fsum, c.frot, c.fcen, c.feval,
         c.fevec, c.csum, c.sref, c.gwt, c.gplace, c.mcref, c.mcsum, a.rlim, c.wrapflag, c.gref, c.cpoint);
      colvarCouple<Ver, MORE>(g, ithread, q, gsx, gsy, gsz, c.gcv, c.type, c.slot, c.gatom, c.couple, c.w, t.lg, t.lg1,
         t.lg2, t.eg, t.vir_eg, t.degx, t.degy, t.degz, t.dl1, t.dl2, t.dvirdl, t.dfdlx, t.dfdly, t.dfdlz);
   }
}

// The molecules before nmcpre, which place the sets spanning molecules.
__global__
static void colvarMol_cu1(Colvar c, ColvarAtoms a)
{
   colvarMolPass(0, c.nmcpre, c, a);
}

// The sets, then with PLACE the molecules from nmcpre on, which only the RMSD
// passes after this one need.
template <bool FIT, bool PLACE>
__global__
static void colvarSum_cu1(Colvar c, ColvarAtoms a, TINKER_IMAGE_PARAMS)
{
   colvarSumPass<FIT, PLACE>(c, a, TINKER_IMAGE_ARGS);
   if CONSTEXPR (PLACE)
      colvarMolPass(c.nmcpre, c.nmcat, c, a);
}

__global__
static void colvarFit_cu1(Colvar c)
{
   colvarFitPass(c);
}

__global__
static void colvarPick_cu1(Colvar c, ColvarAtoms a, TINKER_IMAGE_PARAMS)
{
   colvarPickPass(c, a, TINKER_IMAGE_ARGS);
}

__global__
static void colvarResid_cu1(Colvar c, ColvarAtoms a, TINKER_IMAGE_PARAMS)
{
   colvarResidPass(c, a, TINKER_IMAGE_ARGS);
}

template <class Ver, bool MORE>
__global__
static void colvarSlot_cu1(Colvar c, ColvarAtoms a, ColvarTerm t, TINKER_IMAGE_PARAMS)
{
   colvarSlotPass<Ver, MORE>(c, a, t, TINKER_IMAGE_ARGS);
}

// Every pass in turn, run by one block: for a few atoms, as in most restraints,
// starting a kernel takes longer than its work. The block zeroes the sums, and
// waits after each pass for the results the next one reads. The warps hold the
// same entries as in the kernels above but for the molecules, whose centers
// may differ in the last bits.
template <class Ver, bool MORE>
__global__
static void colvarAll_cu1(Colvar c, ColvarAtoms a, ColvarTerm t, TINKER_IMAGE_PARAMS)
{
   for (int k = ITHREAD; k < c.nscratch; k += STRIDE)
      c.scratch[k] = 0;
   __syncthreads();
   if (c.nmc > 0) {
      // all the molecules before the sets, which costs no launch here
      colvarMolPass(0, c.nmcat, c, a);
      __syncthreads();
   }
   // only an RMSD CV, one of the MORE types, has fit records
   if (MORE and c.nfit > 0) {
      colvarSumPass<true, true>(c, a, TINKER_IMAGE_ARGS);
      __syncthreads();
      colvarFitPass(c);
   } else {
      colvarSumPass<false, true>(c, a, TINKER_IMAGE_ARGS);
   }
   __syncthreads();
   if (MORE and c.nrmsd > 0) {
      if (c.nperm > 0) {
         colvarPickPass(c, a, TINKER_IMAGE_ARGS);
         __syncthreads();
      }
      colvarResidPass(c, a, TINKER_IMAGE_ARGS);
      __syncthreads();
   }
   colvarSlotPass<Ver, MORE>(c, a, t, TINKER_IMAGE_ARGS);
}

template <class Ver>
static void ecolvar_cu2()
{
   const auto& c = colvar;
   const ColvarAtoms a = {x, y, z, mass, molecule.molecule,
      c.nmc > 0 ? (real)colvarPlaceLimit(boxInscribedRadius()) : 0};
   const ColvarTerm t = {(real)cvlam, (real)dcvldlmda, (real)d2cvldlmda2, eg, vir_eg, degx, degy, degz, decvdl_buf,
      d2ecvdl2_buf, dvirdl_buf, dfdlx, dfdly, dfdlz};
   // the types other than DISTANCE and POSITION only in the kernels that need
   // them
   const bool more = (c.nmore > 0);
   if (c.oneblock) {
      auto all = (more ? &colvarAll_cu1<Ver, true> : &colvarAll_cu1<Ver, false>);
      launch_k1b(g::s0, 1, all, c, a, t, TINKER_IMAGE_ARGS);
      return;
   }

   darray::zero(g::q0, c.nscratch, c.scratch);
   if (c.nmcpre > 0)
      launch_k1s(g::s0, c.nmcpre, colvarMol_cu1, c, a);
   auto sum = (c.nfit > 0 ? (c.nmc > 0 ? &colvarSum_cu1<true, true> : &colvarSum_cu1<true, false>)
                          : (c.nmc > 0 ? &colvarSum_cu1<false, true> : &colvarSum_cu1<false, false>));
   launch_k1s(g::s0, std::max(c.nsat, c.nmcat - c.nmcpre), sum, c, a, TINKER_IMAGE_ARGS);
   if (c.nfit > 0)
      launch_k1s(g::s0, c.nfit, colvarFit_cu1, c);
   if (c.nperm > 0)
      launch_k1s(g::s0, c.nperm * WARP_SIZE, colvarPick_cu1, c, a, TINKER_IMAGE_ARGS);
   if (c.nrmsd > 0)
      launch_k1s(g::s0, c.nslot, colvarResid_cu1, c, a, TINKER_IMAGE_ARGS);
   auto slot = (more ? &colvarSlot_cu1<Ver, true> : &colvarSlot_cu1<Ver, false>);
   launch_k1b(g::s0, c.nslot, slot, c, a, t, TINKER_IMAGE_ARGS);
}

void ecolvar_cu(int vers)
{
   versDispatchAll(vers, __func__, [](auto v) { ecolvar_cu2<decltype(v)>(); });
}
}
