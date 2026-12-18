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

// One thread per entry of mcatom from e0 to e1 adds its share to the
// fixed-point center sum of its molecule row; called by every lane of the warp.
__device__
static void colvarMolAdd(int e, int e1, grad_prec (*restrict mcsum)[3], const int* restrict mcatom,
   const int* restrict mcown, const int* restrict mcref, const real* restrict mcminv, const real* restrict x,
   const real* restrict y, const real* restrict z, const double* restrict mass)
{
   int r = -1;
   real v[3] = {0, 0, 0};
   if (e < e1)
      colvarMolTerm(r, v, e, mcatom, mcown, mcref, mcminv, x, y, z, mass);
   colvarWarpAdd(r, v, mcsum);
}

// One thread per entry of mcatom before nmcpre: the centers of the molecules
// that place the sets spanning molecules, needed before the sets are summed.
__global__
static void colvarMol_cu1(int nmcpre, grad_prec (*restrict mcsum)[3], const int* restrict mcatom,
   const int* restrict mcown, const int* restrict mcref, const real* restrict mcminv, const real* restrict x,
   const real* restrict y, const real* restrict z, const double* restrict mass)
{
   // every lane of a warp takes the same trips through the loop
   const int npad = (nmcpre + WARP_SIZE - 1) / WARP_SIZE * WARP_SIZE;
   for (int e = ITHREAD; e < npad; e += STRIDE)
      colvarMolAdd(e, nmcpre, mcsum, mcatom, mcown, mcref, mcminv, x, y, z, mass);
}

// One thread per entry of satom adds the entry's share to the fixed-point
// center sum of its set. A warp whose lanes all belong to one set adds its sum
// with a single set of atomics, so a large set does not pile every thread onto
// the same three addresses. With FIT, the entry also adds its share to the
// sums of every fit record of its set. With PLACE, an atom of a set spanning
// molecules is placed with its molecule whole, and the threads past nsat sum
// the centers of the molecules of mcatom from nmcpre on, which only the RMSD
// passes after this one need.
template <bool FIT, bool PLACE>
__global__
static void colvarSum_cu1(int nsat, grad_prec (*restrict ssum)[3], const int* restrict sown,
   const int (*restrict srange)[2], const int* restrict satom, const real* restrict sminv, const real* restrict x,
   const real* restrict y, const real* restrict z, const double* restrict mass, const int* restrict molec,
   TINKER_IMAGE_PARAMS, const int (*restrict sfit)[2], const int* restrict foff, const real* restrict fwt,
   const real (*restrict fyref)[3], grad_prec (*restrict fsum)[12], //
   const int* restrict sctr, const int* restrict sanc, int nmcpre, int nmcat, const int* restrict mcatom,
   const int* restrict mcown, const int* restrict mcref, const real* restrict mcminv, grad_prec (*restrict mcsum)[3],
   real rlim, int* restrict wrapflag)
{
   // every lane of a warp takes the same trips through the loop
   const int npad = (nsat + WARP_SIZE - 1) / WARP_SIZE * WARP_SIZE;
   for (int j = ITHREAD; j < npad; j += STRIDE) {
      int s = -1;
      real p[3] = {0, 0, 0}, wm = 0;
      if (j < nsat) {
         colvarSetTerm(s, p, wm, j, sown, srange, satom, sminv, x, y, z, mass, molec, TINKER_IMAGE_ARGS);
         if CONSTEXPR (PLACE)
            colvarSetPlace(p, j, s, srange, satom, sctr, sanc, mcref, mcsum, rlim, wrapflag, x, y, z,
               TINKER_IMAGE_ARGS);
      }
      real v[3] = {wm * p[0], wm * p[1], wm * p[2]};
      colvarWarpAdd(s, v, ssum);

      if CONSTEXPR (FIT) {
         // the records of the set; when every lane in the warp is in one set
         // (or past the end), the same records in every lane, added per warp
         const int local = (s >= 0 ? j - srange[s][0] : 0);
         const int s0 = colvarWarpSet(s);
         if (s0 >= 0) {
            for (int f = sfit[s0][0]; f < sfit[s0][1]; ++f) {
               real u[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
               if (s >= 0)
                  colvarFitTerm(u, foff[f] + local, p, fwt, fyref);
               colvarWarpAdd(s >= 0 ? f : -1, u, fsum);
            }
         } else if (s >= 0) {
            for (int f = sfit[s][0]; f < sfit[s][1]; ++f) {
               real u[12];
               colvarFitTerm(u, foff[f] + local, p, fwt, fyref);
               for (int k = 0; k < 12; ++k)
                  atomic_add(u[k], fsum[f], k);
            }
         }
      }
   }
   if CONSTEXPR (PLACE) {
      const int nrest = nmcat - nmcpre;
      const int mpad = (nrest + WARP_SIZE - 1) / WARP_SIZE * WARP_SIZE;
      for (int e = ITHREAD; e < mpad; e += STRIDE)
         colvarMolAdd(nmcpre + e, nmcat, mcsum, mcatom, mcown, mcref, mcminv, x, y, z, mass);
   }
}

// One thread per fit record: its center and rotation.
__global__
static void colvarFit_cu1(int nfit, const grad_prec (*restrict fsum)[12], real (*restrict frot)[9],
   real (*restrict fcen)[3], real (*restrict feval)[4], real (*restrict fevec)[16])
{
   for (int f = ITHREAD; f < nfit; f += STRIDE)
      colvarFitSolve(f, fsum, frot, fcen, feval, fevec);
}

// One warp per CV-PERMUTE record picks the labelling of its group: lane t
// places atoms t, t + 32, ... of the group once (R (p - xc), into prp), adds
// their w |rp - y|^2 for each labelling, and the butterfly sum gives every
// lane the same total, so all keep the same first lowest labelling; each lane
// then writes gref of its atoms, which the residual and slot passes read.
__global__
static void colvarPick_cu1(int nperm, const int (*restrict prow)[3], const int* restrict pmap,
   const int* restrict gcv, const int (*restrict iarg)[4], const int (*restrict srange)[2],
   const int* restrict satom, const int* restrict gatom, const real (*restrict frot)[9],
   const real (*restrict fcen)[3], const real (*restrict sref)[3], const real* restrict gwt, const real* restrict x,
   const real* restrict y, const real* restrict z, const int* restrict molec, TINKER_IMAGE_PARAMS,
   const int (*restrict gplace)[2], const int* restrict mcref, const grad_prec (*restrict mcsum)[3], real rlim,
   int* restrict wrapflag, real (*restrict prp)[3], int* restrict gref)
{
   // one record per warp (ITHREAD and STRIDE are bare sums and products, so
   // in parentheses)
   static_assert(BLOCK_DIM % WARP_SIZE == 0, "a block must hold whole warps");
   const int lane = threadIdx.x & (WARP_SIZE - 1);
   for (int r = (ITHREAD) / WARP_SIZE; r < nperm; r += (STRIDE) / WARP_SIZE) {
      const int off = prow[r][0], na = prow[r][1], nl = prow[r][2];
      const int i = gcv[pmap[off]];
      for (int k = lane; k < na; k += WARP_SIZE) {
         const int gk = pmap[off + k];
         real dx[3];
         colvarRmsdResidual(prp[gk], dx, gk, -1, i, iarg, srange, satom, gatom, frot, fcen, sref, x, y, z, molec,
            TINKER_IMAGE_ARGS, gplace, mcref, mcsum, rlim, wrapflag);
      }
      int best = 0;
      real cbest = 0;
      for (int l = 0; l < nl; ++l) {
         real c = 0;
         for (int k = lane; k < na; k += WARP_SIZE) {
            const int gk = pmap[off + k], gr = pmap[off + l * na + k];
            const real d0 = prp[gk][0] - sref[gr][0], d1 = prp[gk][1] - sref[gr][1], d2 = prp[gk][2] - sref[gr][2];
            c += gwt[gk] * (d0 * d0 + d1 * d1 + d2 * d2);
         }
         #pragma unroll
         for (int m = WARP_SIZE / 2; m > 0; m >>= 1)
            c += __shfl_xor_sync(ALL_LANES, c, m);
         if (l == 0 or c < cbest) {
            best = l;
            cbest = c;
         }
      }
      for (int k = lane; k < na; k += WARP_SIZE)
         gref[pmap[off + k]] = pmap[off + best * na + k];
   }
}

// One thread per gradient slot; a slot of set A of an RMSD CV adds its share
// to the residual sums of the CV, from the reference gref gives it (its own
// from setup, or for a slot of a group as the pick pass wrote it).
__global__
static void colvarResid_cu1(int nslot, grad_prec (*restrict csum)[13], const int* restrict gcv,
   const int* restrict type, const int (*restrict iarg)[4], const int (*restrict slot)[2],
   const int (*restrict srange)[2], const int* restrict satom, const int* restrict gatom, const real (*restrict frot)[9],
   const real (*restrict fcen)[3], const real (*restrict sref)[3], const real* restrict gwt, const real* restrict x,
   const real* restrict y, const real* restrict z, const int* restrict molec, TINKER_IMAGE_PARAMS,
   const int (*restrict gplace)[2], const int* restrict mcref, const grad_prec (*restrict mcsum)[3], real rlim,
   int* restrict wrapflag, int* restrict gref)
{
   // every lane of a warp takes the same trips through the loop
   const int npad = (nslot + WARP_SIZE - 1) / WARP_SIZE * WARP_SIZE;
   for (int g = ITHREAD; g < npad; g += STRIDE) {
      int i = -1;
      real v[13];
      if (g < nslot)
         colvarResidTerm(i, v, g, gcv, type, iarg, slot, srange, satom, gatom, frot, fcen, sref, gwt, x, y, z, molec,
            TINKER_IMAGE_ARGS, gplace, mcref, mcsum, rlim, wrapflag, nullptr, nullptr, nullptr, gref);
      else
         for (int k = 0; k < 13; ++k)
            v[k] = 0;
      colvarWarpAdd(i, v, csum);
   }
}

// One thread per gradient slot finishes the CV of the slot and writes the
// slot, adding the RESTRAIN-CV restraint of a restrained CV; launched with no more
// threads than the energy buffer has entries, so each adds into its own.
template <class Ver, bool MORE>
__global__
static void colvarSlot_cu1(int nslot, const int* restrict gcv, const int* restrict type, real* restrict val,
   real (*restrict w)[9], real (*restrict grad)[3], const grad_prec (*restrict ssum)[3], const int (*restrict iarg)[4],
   const int (*restrict slot)[2], const int (*restrict srange)[2], const int* restrict satom,
   const real* restrict sminv, const real* restrict x, const real* restrict y, const real* restrict z,
   const double* restrict mass, const int* restrict molec, TINKER_IMAGE_PARAMS, //
   const int* restrict gatom, const real (*restrict couple)[6], real lg, real lg1, real lg2, EnergyBuffer restrict eg,
   VirialBuffer restrict vir_eg, grad_prec* restrict degx, grad_prec* restrict degy, grad_prec* restrict degz,
   EnergyBuffer restrict dl1, EnergyBuffer restrict dl2, VirialBuffer restrict dvirdl, grad_prec* restrict dfdlx,
   grad_prec* restrict dfdly, grad_prec* restrict dfdlz, //
   const grad_prec (*restrict fsum)[12], const real (*restrict frot)[9], const real (*restrict fcen)[3],
   const real (*restrict feval)[4], const real (*restrict fevec)[16], const grad_prec (*restrict csum)[13],
   const real (*restrict sref)[3], const real* restrict gwt, const int (*restrict gplace)[2], const int* restrict mcref,
   const grad_prec (*restrict mcsum)[3], real rlim, int* restrict wrapflag, const int* restrict gref,
   const real (*restrict cpoint)[3])
{
   const int ithread = ITHREAD;
   for (int g = ithread; g < nslot; g += STRIDE) {
      real q, gsx, gsy, gsz;
      colvarSlot1<MORE>(q, gsx, gsy, gsz, g, gcv, type, val, w, grad, ssum, iarg, slot, srange, satom, sminv, x, y, z,
         mass, molec, TINKER_IMAGE_ARGS, gatom, fsum, frot, fcen, feval, fevec, csum, sref, gwt, gplace, mcref, mcsum,
         rlim, wrapflag, gref, cpoint);
      colvarCouple<Ver, MORE>(g, ithread, q, gsx, gsy, gsz, gcv, type, slot, gatom, couple, w, lg, lg1, lg2, eg, vir_eg, degx,
         degy, degz, dl1, dl2, dvirdl, dfdlx, dfdly, dfdlz);
   }
}

template <class Ver>
static void ecolvar_cu2()
{
   const auto& c = colvar;
   const auto* molec = molecule.molecule;
   // the farthest a placed molecule center may be from where it is placed
   const real rlim = (c.nmc > 0 ? colvarPlaceLimit(boxInscribedRadius()) : 0);
   darray::zero(g::q0, c.nscratch, c.scratch);
   if (c.nmcpre > 0)
      launch_k1s(g::s0, c.nmcpre, colvarMol_cu1, c.nmcpre, c.mcsum, c.mcatom, c.mcown, c.mcref, c.mcminv, x, y, z,
         mass);
   auto sum = (c.nfit > 0 ? (c.nmc > 0 ? &colvarSum_cu1<true, true> : &colvarSum_cu1<true, false>)
                          : (c.nmc > 0 ? &colvarSum_cu1<false, true> : &colvarSum_cu1<false, false>));
   const int nsum = std::max(c.nsat, c.nmcat - c.nmcpre);
   launch_k1s(g::s0, nsum, sum, c.nsat, c.ssum, c.sown, c.srange, c.satom, c.sminv, x, y, z, mass, molec,
      TINKER_IMAGE_ARGS, c.sfit, c.foff, c.fwt, c.fyref, c.fsum, c.sctr, c.sanc, c.nmcpre, c.nmcat, c.mcatom, c.mcown,
      c.mcref, c.mcminv, c.mcsum, rlim, c.wrapflag);
   if (c.nfit > 0)
      launch_k1s(g::s0, c.nfit, colvarFit_cu1, c.nfit, c.fsum, c.frot, c.fcen, c.feval, c.fevec);
   if (c.nperm > 0)
      launch_k1s(g::s0, c.nperm * WARP_SIZE, colvarPick_cu1, c.nperm, c.prow, c.pmap, c.gcv, c.iarg, c.srange,
         c.satom, c.gatom, c.frot, c.fcen, c.sref, c.gwt, x, y, z, molec, TINKER_IMAGE_ARGS, c.gplace, c.mcref, c.mcsum,
         rlim, c.wrapflag, c.prp, c.gref);
   if (c.nrmsd > 0)
      launch_k1s(g::s0, c.nslot, colvarResid_cu1, c.nslot, c.csum, c.gcv, c.type, c.iarg, c.slot, c.srange, c.satom,
         c.gatom, c.frot, c.fcen, c.sref, c.gwt, x, y, z, molec, TINKER_IMAGE_ARGS, c.gplace, c.mcref, c.mcsum, rlim,
         c.wrapflag, c.gref);
   // the collective variable sub-lambda and its first two derivatives
   const real lg = cvlam, lg1 = dcvldlmda, lg2 = d2cvldlmda2;
   // the types other than DISTANCE and POSITION only in the kernel that needs
   // them
   auto ker = (c.nmore > 0 ? &colvarSlot_cu1<Ver, true> : &colvarSlot_cu1<Ver, false>);
   launch_k1b(g::s0, c.nslot, ker, c.nslot, c.gcv, c.type, c.val, c.w, c.grad, c.ssum, c.iarg, c.slot, c.srange,
      c.satom, c.sminv, x, y, z, mass, molec, TINKER_IMAGE_ARGS, c.gatom, c.couple, lg, lg1, lg2, eg, vir_eg, degx,
      degy, degz, decvdl_buf, d2ecvdl2_buf, dvirdl_buf, dfdlx, dfdly, dfdlz, c.fsum, c.frot, c.fcen, c.feval, c.fevec,
      c.csum, c.sref, c.gwt, c.gplace, c.mcref, c.mcsum, rlim, c.wrapflag, c.gref, c.cpoint);
}

void ecolvar_cu(int vers)
{
   if (vers == calc::v0)
      ecolvar_cu2<calc::V0>();
   else if (vers == calc::v1)
      ecolvar_cu2<calc::V1>();
   else if (vers == calc::v3)
      ecolvar_cu2<calc::V3>();
   else if (vers == calc::v4)
      ecolvar_cu2<calc::V4>();
   else if (vers == calc::v5)
      ecolvar_cu2<calc::V5>();
   else if (vers == calc::v6)
      ecolvar_cu2<calc::V6>();
   else if (vers == calc::v7)
      ecolvar_cu2<calc::V7>();
   else if (vers == calc::v8)
      ecolvar_cu2<calc::V8>();
   else if (vers == calc::v9)
      ecolvar_cu2<calc::V9>();
   else if (vers == calc::v10)
      ecolvar_cu2<calc::V10>();
}
}
