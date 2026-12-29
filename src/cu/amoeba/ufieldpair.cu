#include "ff/amoeba/induce.h"
#include "ff/cumodamoeba.h"
#include "ff/dlmda.h"
#include "ff/elec.h"
#include "ff/image.h"
#include "ff/modamoeba.h"
#include "ff/modhippo.h"
#include "ff/pme.h"
#include "ff/spatial.h"
#include "ff/switch.h"
#include "seq/add.h"
#include "seq/damp.h"
#include "seq/damp_hippo.h"
#include "seq/launch.h"
#include "seq/triangle.h"
#include "tool/error.h"

#include <tinker/detail/polpcg.hh>

#include <algorithm>
#include <cfloat>
#include <cmath>

// Every iteration of the solver visits the same pairs of atoms with the same damping and Ewald factors; only the
// dipoles change. ufieldPairBuild_cu1 finds the pairs within the cutoff once per solve and stores the two factors of
// each, ufieldPairScaled_cu1 does it for the few pairs with a scale factor, and ufieldPair_cu1 replaces ufield_cu1,
// ufieldAplus_cu1 or ufieldChgpen_cu1 for as long as the list lasts.
//
// The preconditioner takes the few of these pairs that are within its own, shorter cutoff. The same kernel gives every
// atom a row of its neighbors there, and precondRows_cu1 replaces the sparsePrecond kernels.
//
// A tile is an entry of Spatial::iakpl (the first nakpl) or of Spatial::iak (the next niak). It has 64 slots: the 32
// atoms of the i block, then the 32 k atoms.

namespace tinker {
namespace {
struct UPairTile
{
   unsigned first; // its first pair in the list
   int count;
   real cmax; // no pair of the tile, UPAIR_HOT aside, makes a field component above sqrt(3)*cmax per unit dipole
   int padding;
};

// A pair is `i << 5 | k`, with i and k from 0 to 31, and this bit.
//
// The tile sums its fields in 32-bit fixed point, scaled for the largest possible one. The factors of a damped pair
// seldom reach the limit at any distance, but without damping (Thole with an atom of zero polarizability) they diverge,
// and one such pair would leave too few digits for the other pairs of the tile. The pairs above the limit are marked
// and summed in floating point. So are the pairs that are not finite, which fixed point would hide.
constexpr int UPAIR_HOT = 1 << 15;
constexpr real UPAIR_CLIMIT = 4;

// Row s has the neighbors of the atom that is s-th in Spatial::sorted, within the cutoff of the preconditioner. Its
// e-th neighbor is element e*natom+s. A pair is in the rows of both atoms, in no particular order.
struct PrecondRows
{
   int width;  // capacity of a row
   int natom;  // same as UPairList::natom
   real off2;  // negative if there is no preconditioner
   int* count; // length of every row, which is above width if the row did not fit
   real4* ra;  // dx, dy, dz, c1
   real2* rb;  // c2, and the bits of the neighbor's number, not sorted
};

struct UPairList
{
   bool ready;
   UfieldModel model;
   int natom;          // capacity of usort and fsort
   int ntile;          // capacity of tiles
   unsigned npair;     // capacity of pairs and coefs
   unsigned* counter;  // number of pairs, and length of the longest row if that is above rows.width
   UPairTile* tiles;
   unsigned short* pairs;
   real2* coefs;
   int nscaled;        // capacity of scaled and scaledAtoms
   real4* scaled;      // dx, dy, dz, c1 of the scaled pairs
   real4* scaledAtoms; // c2, and the bits of the two atoms in the order of Spatial::sorted
   real4* usort;       // dipoles in the order of Spatial::sorted, one element per atom and set
   real* fsort;        // fields in the same order, three arrays of length natom per set
   PrecondRows rows;
};
UPairList upl;

// sets of dipoles: AMOEBA solves for uind and uinp
__host__
__device__
constexpr int upairSets(UfieldModel m)
{
   return m == UfieldModel::AMOEBA ? 2 : 1;
}

// Damping of the pair, times its scale factor. dmp is pdamp, or palpha for HIPPO, which has no use for pga.
template <UfieldModel M>
__device__
inline void upairDamp(real r, real uscale, real dmpi, real dmpk, real pga, real& restrict scale3, real& restrict scale5)
{
   if CONSTEXPR (M == UfieldModel::HIPPO) {
      real dmpik[3];
      damp_mut(dmpik, r, dmpi, dmpk);
      scale3 = dmpik[1];
      scale5 = dmpik[2];
   } else {
      dmpthole2_a(r, pga, dmpi, dmpk, scale3, scale5);
   }
   scale3 *= uscale;
   scale5 *= uscale;
}

// The field at atom i is c2 (r.uk) r - c1 uk, and that at atom k is c2 (r.ui) r - c1 ui, as in pair_ufield_v2,
// pair_ufield_aplus_v2 and pair_ufield_chgpen for EWALD.
__device__
inline void ufieldFactors(real r, real aewald, real scale3, real scale5, real& restrict c1, real& restrict c2)
{
   const real invr1 = REAL_RECIP(r);
   const real rr2 = invr1 * invr1;
   real bn[3];
   damp_ewald<3>(bn, r, invr1, rr2, aewald);
   const real rr3 = invr1 * rr2;
   const real rr5 = 3 * invr1 * rr2 * rr2;
   c1 = bn[1] - (1 - scale3) * rr3;
   c2 = bn[2] - (1 - scale5) * rr5;
}

// The preconditioner has the same form, without Ewald and times the two polarizabilities, as in sparsePrecond_cu1,
// sparsePrecond_cu4 and sparsePrecond_cu6. polik is their product.
__device__
inline void precondFactors(real r, real polik, real scale3, real scale5, real& restrict c1, real& restrict c2)
{
   const real rr2 = REAL_RECIP(r * r);
   const real rr3 = polik * rr2 * REAL_RECIP(r);
   c1 = scale3 * rr3;
   c2 = 3 * scale5 * rr3 * rr2;
}

// The fields of a pair, for every set of dipoles.
template <int NF>
__device__
inline void upairFields(real xr, real yr, real zr, real c1, real c2, const real (&ui)[NF], const real (&uk)[NF],
   real (&fi)[NF], real (&fk)[NF])
{
   #pragma unroll
   for (int f = 0; f < NF; f += 3) {
      real g = c2 * (xr * uk[f] + yr * uk[f + 1] + zr * uk[f + 2]);
      fi[f] = g * xr - c1 * uk[f];
      fi[f + 1] = g * yr - c1 * uk[f + 1];
      fi[f + 2] = g * zr - c1 * uk[f + 2];
      g = c2 * (xr * ui[f] + yr * ui[f + 1] + zr * ui[f + 2]);
      fk[f] = g * xr - c1 * ui[f];
      fk[f + 1] = g * yr - c1 * ui[f + 1];
      fk[f + 2] = g * zr - c1 * ui[f + 2];
   }
}

// The dipoles of an atom, as ufieldPairGather_cu1 stores them.
template <int NF>
__device__
inline void upairDipoles(const real4* restrict usort, int atom, real (&u)[NF])
{
   const real4 u0 = usort[atom * (NF / 3)];
   u[0] = u0.x, u[1] = u0.y, u[2] = u0.z;
   if CONSTEXPR (NF == 6) {
      const real4 u1 = usort[atom * (NF / 3) + 1];
      u[3] = u0.w, u[4] = u1.x, u[5] = u1.y;
   }
}

// Adds atom k to row s. longest tells the host how much room the rows need, if they have too little.
__device__
inline void precondAppend(const PrecondRows& rows, unsigned* restrict longest, int s, int k, real xr, real yr, real zr,
   real c1, real c2)
{
   const int e = atomicAdd(&rows.count[s], 1);
   if (e < rows.width) {
      rows.ra[e * rows.natom + s] = make_real4(xr, yr, zr, c1);
      rows.rb[e * rows.natom + s] = make_real2(c2, __int_as_float(k));
   } else {
      atomicMax(longest, (unsigned)(e + 1));
   }
}
}

template <class IMG, UfieldModel M>
__global__
void ufieldPairBuild_cu1(int n, TINKER_IMAGE_PARAMS, real off, const unsigned* restrict uinfo,
   const Spatial::SortedAtom* restrict sorted, int nakpl, const int* restrict iakpl, int niak, const int* restrict iak,
   const int* restrict lst, const Spatial::Center* restrict akc, const real* restrict dmp, real aewald,
   const int* restrict grp, RdtMask live, unsigned maxpair, unsigned* restrict counter, UPairTile* restrict tiles,
   unsigned short* restrict pairs, real2* restrict coefs, const real* restrict pol, PrecondRows rows)
{
   using d::jpolar;
   using d::njpolar;
   using d::thlval;
   constexpr bool THOLE = M != UfieldModel::HIPPO;
   const int iwarp = (ITHREAD) / WARP_SIZE;
   const int nwarp = (STRIDE) / WARP_SIZE;
   const int ilane = threadIdx.x & (WARP_SIZE - 1);
   const int warp0 = threadIdx.x - ilane;

   __shared__ real xi[BLOCK_DIM], yi[BLOCK_DIM], zi[BLOCK_DIM], dmpi[BLOCK_DIM];
   __shared__ int jpi[BLOCK_DIM], gi[BLOCK_DIM];

   for (int t = iwarp; t < nakpl + niak; t += nwarp) {
      int ty, atomk;
      int iid, kid = n;
      unsigned info = 0;
      const bool excl = t < nakpl;
      if (excl) {
         int tx;
         tri_to_xy(iakpl[t], tx, ty);
         kid = tx * WARP_SIZE + ilane;
         atomk = min(kid, n - 1);
         info = uinfo[t * WARP_SIZE + ilane];
      } else {
         ty = iak[t - nakpl];
         atomk = lst[(t - nakpl) * WARP_SIZE + ilane];
      }
      iid = ty * WARP_SIZE;
      const auto ai = sorted[min(iid + ilane, n - 1)];
      const auto ak = sorted[atomk];
      real x1 = ai.x, y1 = ai.y, z1 = ai.z;
      real xk = ak.x, yk = ak.y, zk = ak.z;
      const auto c = akc[ty];
      const bool ilocal = c.w != 0;
      if (ilocal) {
         x1 -= c.x, y1 -= c.y, z1 -= c.z;
         xk -= c.x, yk -= c.y, zk -= c.z;
         IMG::img2(x1, y1, z1, TINKER_IMAGE_ARGS);
         IMG::img2(xk, yk, zk, TINKER_IMAGE_ARGS);
      }
      xi[threadIdx.x] = x1, yi[threadIdx.x] = y1, zi[threadIdx.x] = z1;
      dmpi[threadIdx.x] = dmp[ai.unsorted];
      jpi[threadIdx.x] = THOLE ? jpolar[ai.unsorted] : 0;
      gi[threadIdx.x] = grp ? grp[ai.unsorted] : 0;
      const real dmpk = dmp[ak.unsorted];
      const int jpk = THOLE ? jpolar[ak.unsorted] : 0;
      const int gk = grp ? grp[ak.unsorted] : 0;
      __syncwarp();

      auto dist2 = [&](int j, real& xr, real& yr, real& zr) {
         xr = xk - xi[warp0 + j], yr = yk - yi[warp0 + j], zr = zk - zi[warp0 + j];
         return ilocal ? xr * xr + yr * yr + zr * zr : IMG::img2(xr, yr, zr, TINKER_IMAGE_ARGS);
      };

      // the i atoms paired with the k atom of this lane
      unsigned mask = 0;
      const bool kreal = excl ? kid < n : atomk > 0;
      if (kreal) {
         for (int j = 0; j < WARP_SIZE; ++j) {
            real xr, yr, zr;
            const real r2 = dist2(j, xr, yr, zr);
            // a pair with a dead group has no induced dipole; grp is null when every group is live
            const bool incl = (not excl or iid + j < kid) and (not grp or grpPairLive(live, gi[warp0 + j], gk));
            mask |= (r2 <= off * off and incl) ? 1u << j : 0u;
         }
         mask &= ~info;
      }

      int count = __popc(mask);
      #pragma unroll
      for (int s = WARP_SIZE / 2; s > 0; s /= 2)
         count += __shfl_xor_sync(ALL_LANES, count, s);
      unsigned first = 0;
      if (ilane == 0 and count > 0)
         first = atomicAdd(counter, count);
      first = __shfl_sync(ALL_LANES, first, 0);
      if (first + count > maxpair)
         count = 0; // the host sees the counter, makes room and starts over

      // Each pass takes one pair from every lane that has any left. The lanes start from different i atoms, so that the
      // pairs of a pass, which ufieldPair_cu1 sums at the same time, seldom share an atom.
      real cmax = 0;
      unsigned p = first;
      unsigned rot = (mask >> ilane) | (ilane ? mask << (WARP_SIZE - ilane) : 0);
      while (count > 0) {
         const unsigned act = __ballot_sync(ALL_LANES, rot != 0);
         if (act == 0)
            break;
         if (rot) {
            const int j = (__ffs(rot) - 1 + ilane) & (WARP_SIZE - 1);
            rot &= rot - 1;
            real xr, yr, zr, c1, c2;
            const real r2 = dist2(j, xr, yr, zr);
            const real r = REAL_SQRT(r2);
            const real pga = THOLE ? thlval[njpolar * jpi[warp0 + j] + jpk] : 0;
            real scale3, scale5;
            upairDamp<M>(r, 1, dmpi[warp0 + j], dmpk, pga, scale3, scale5);
            ufieldFactors(r, aewald, scale3, scale5, c1, c2);
            const real cc = REAL_ABS(c1) + REAL_ABS(c2) * r2;
            const bool hot = not(cc <= UPAIR_CLIMIT); // true for NaN
            if (not hot)
               cmax = REAL_MAX(cmax, cc);
            const unsigned q = p + __popc(act & ((1u << ilane) - 1));
            pairs[q] = j << 5 | ilane | (hot ? UPAIR_HOT : 0);
            coefs[q] = make_real2(c1, c2);
            if (r2 <= rows.off2) {
               const int si = iid + j;
               const int i = sorted[si].unsorted, k = ak.unsorted;
               precondFactors(r, pol[i] * pol[k], scale3, scale5, c1, c2);
               precondAppend(rows, &counter[1], si, k, xr, yr, zr, c1, c2);
               precondAppend(rows, &counter[1], atomk, i, xr, yr, zr, c1, c2);
            }
         }
         p += __popc(act);
      }
      #pragma unroll
      for (int s = WARP_SIZE / 2; s > 0; s /= 2)
         cmax = REAL_MAX(cmax, __shfl_xor_sync(ALL_LANES, cmax, s));
      if (ilane == 0)
         tiles[t] = {first, count, cmax, 0};
      __syncwarp();
   }
}

// The factors of the pairs with a scale factor, which the list leaves out. They are zero beyond the cutoff.
template <class IMG, UfieldModel M>
__global__
void ufieldPairScaled_cu1(TINKER_IMAGE_PARAMS, real off, int nexclude, const int (*restrict exclude)[2],
   const real* restrict exclude_scale, int nscale, const real* restrict x, const real* restrict y,
   const real* restrict z, const int* restrict bnum, const real* restrict dmp, real aewald, const int* restrict grp,
   RdtMask live, unsigned* restrict longest, real4* restrict scaled, real4* restrict scaledAtoms,
   const real* restrict pol, PrecondRows rows)
{
   using d::jpolar;
   using d::njpolar;
   using d::thlval;
   for (int ii = ITHREAD; ii < nexclude; ii += STRIDE) {
      const int i = exclude[ii][0], k = exclude[ii][1];
      const int si = bnum[i], sk = bnum[k];
      real xr = x[k] - x[i], yr = y[k] - y[i], zr = z[k] - z[i];
      const real r2 = IMG::img2(xr, yr, zr, TINKER_IMAGE_ARGS);
      real c1 = 0, c2 = 0;
      if (r2 <= off * off and (not grp or grpPairLive(live, grp[i], grp[k]))) {
         const real r = REAL_SQRT(r2);
         const real pga = M != UfieldModel::HIPPO ? thlval[njpolar * jpolar[i] + jpolar[k]] : 0;
         real scale3, scale5;
         upairDamp<M>(r, exclude_scale[ii * nscale], dmp[i], dmp[k], pga, scale3, scale5);
         ufieldFactors(r, aewald, scale3, scale5, c1, c2);
         if (r2 <= rows.off2) {
            real p1, p2;
            precondFactors(r, pol[i] * pol[k], scale3, scale5, p1, p2);
            precondAppend(rows, longest, si, k, xr, yr, zr, p1, p2);
            precondAppend(rows, longest, sk, i, xr, yr, zr, p1, p2);
         }
      }
      scaled[ii] = make_real4(xr, yr, zr, c1);
      scaledAtoms[ii] = make_real4(c2, __int_as_float(si), __int_as_float(sk), 0);
   }
}

// The preconditioner, with the diagonal term. Every atom sums its own row.
template <int NSET>
__global__
void precondRows_cu1(int n, const Spatial::SortedAtom* restrict sorted, real udiag, const real* restrict pol,
   const real (*restrict rsd)[3], const real (*restrict rsdp)[3], real (*restrict zrsd)[3], real (*restrict zrsdp)[3],
   PrecondRows rows)
{
   for (int s = ITHREAD; s < n; s += STRIDE) {
      const int i = sorted[s].unsorted;
      const int m = rows.count[s];
      const real poli = udiag * pol[i];
      real3 z = poli * make_real3(rsd[i][0], rsd[i][1], rsd[i][2]), zp;
      if CONSTEXPR (NSET == 2)
         zp = poli * make_real3(rsdp[i][0], rsdp[i][1], rsdp[i][2]);
      for (int e = 0; e < m; ++e) {
         const real4 a = rows.ra[e * rows.natom + s];
         const real2 b = rows.rb[e * rows.natom + s];
         const int k = __float_as_int(b.y);
         const real3 dr = make_real3(a.x, a.y, a.z);
         const real3 rk = make_real3(rsd[k][0], rsd[k][1], rsd[k][2]);
         z += (b.x * dot3(dr, rk)) * dr - a.w * rk;
         if CONSTEXPR (NSET == 2) {
            const real3 rkp = make_real3(rsdp[k][0], rsdp[k][1], rsdp[k][2]);
            zp += (b.x * dot3(dr, rkp)) * dr - a.w * rkp;
         }
      }
      zrsd[i][0] = z.x, zrsd[i][1] = z.y, zrsd[i][2] = z.z;
      if CONSTEXPR (NSET == 2)
         zrsdp[i][0] = zp.x, zrsdp[i][1] = zp.y, zrsdp[i][2] = zp.z;
   }
}

// Puts the dipoles in the order of the sorted atoms and zeroes the sorted fields.
template <int NSET>
__global__
void ufieldPairGather_cu1(int n, int natom, const Spatial::SortedAtom* restrict sorted, const real (*restrict uind)[3],
   const real (*restrict uinp)[3], real4* restrict usort, real* restrict fsort)
{
   for (int s = ITHREAD; s < n; s += STRIDE) {
      const int i = sorted[s].unsorted;
      if CONSTEXPR (NSET == 2) {
         usort[2 * s] = make_real4(uind[i][0], uind[i][1], uind[i][2], uinp[i][0]);
         usort[2 * s + 1] = make_real4(uinp[i][1], uinp[i][2], 0, 0);
      } else {
         usort[s] = make_real4(uind[i][0], uind[i][1], uind[i][2], 0);
      }
      #pragma unroll
      for (int f = 0; f < 3 * NSET; ++f)
         fsort[s + f * natom] = 0;
   }
}

template <int NSET>
__global__
void ufieldPairScatter_cu1(int n, int natom, const Spatial::SortedAtom* restrict sorted, const real* restrict fsort,
   real (*restrict field)[3], real (*restrict fieldp)[3])
{
   for (int s = ITHREAD; s < n; s += STRIDE) {
      const int i = sorted[s].unsorted;
      #pragma unroll
      for (int c = 0; c < 3; ++c) {
         field[i][c] += fsort[s + c * natom];
         if CONSTEXPR (NSET == 2)
            fieldp[i][c] += fsort[s + (c + 3) * natom];
      }
   }
}

// A block of two warps works on one tile at a time, one thread per slot.
constexpr int UPAIR_BLOCK = 2 * WARP_SIZE;

template <class IMG, int NSET>
__global__
void ufieldPair_cu1(int n, TINKER_IMAGE_PARAMS, int nscaled, const real4* restrict scaled,
   const real4* restrict scaledAtoms, const Spatial::SortedAtom* restrict sorted, int nakpl, const int* restrict iakpl,
   int niak, const int* restrict iak, const int* restrict lst, const Spatial::Center* restrict akc,
   const UPairTile* restrict tiles, const unsigned short* restrict pairs, const real2* restrict coefs, int natom,
   const real4* restrict usort, real* restrict fsort)
{
   constexpr int NF = 3 * NSET; // field components of an atom

   auto addPair = [&](int i, int k, const real(&fi)[NF], const real(&fk)[NF]) {
      #pragma unroll
      for (int f = 0; f < NF; ++f) {
         atomic_add(fi[f], &fsort[i + f * natom]);
         atomic_add(fk[f], &fsort[k + f * natom]);
      }
   };

   for (int ii = ITHREAD; ii < nscaled; ii += STRIDE) {
      const real4 a = scaled[ii], b = scaledAtoms[ii];
      if (a.w == 0 and b.x == 0)
         continue;
      const int i = __float_as_int(b.y), k = __float_as_int(b.z);
      real ui[NF], uk[NF], fi[NF], fk[NF];
      upairDipoles(usort, i, ui);
      upairDipoles(usort, k, uk);
      upairFields(a.x, a.y, a.z, a.w, b.x, ui, uk, fi, fk);
      addPair(i, k, fi, fk);
   }

   struct alignas(16) Slot
   {
      real x, y, z;
      real u[NF]; // uind, and uinp for AMOEBA
      int atom;   // in the sorted order
   };
   __shared__ Slot slot[UPAIR_BLOCK];
   __shared__ int sum[NF][UPAIR_BLOCK];
   __shared__ real umax[UPAIR_BLOCK / WARP_SIZE];
   const int me = threadIdx.x;

   for (int t = blockIdx.x; t < nakpl + niak; t += gridDim.x) {
      const UPairTile tile = tiles[t];
      if (tile.count == 0)
         continue;

      int tx = 0, ty;
      const bool excl = t < nakpl;
      if (excl)
         tri_to_xy(iakpl[t], tx, ty);
      else
         ty = iak[t - nakpl];
      const auto c = akc[ty];
      const bool ilocal = c.w != 0;

      Slot s;
      if (me < WARP_SIZE)
         s.atom = min(ty * WARP_SIZE + me, n - 1);
      else if (excl)
         s.atom = min(tx * WARP_SIZE + me - WARP_SIZE, n - 1);
      else
         s.atom = lst[(t - nakpl) * WARP_SIZE + me - WARP_SIZE];
      s.x = sorted[s.atom].x, s.y = sorted[s.atom].y, s.z = sorted[s.atom].z;
      if (ilocal) {
         s.x -= c.x, s.y -= c.y, s.z -= c.z;
         IMG::img2(s.x, s.y, s.z, TINKER_IMAGE_ARGS);
      }
      upairDipoles(usort, s.atom, s.u);
      slot[me] = s;

      // Bounds the fields of the tile at hand: the dipoles the solver iterates on get smaller by orders of magnitude.
      // A slot is in 32 pairs at most, so no sum exceeds 2^30. A dipole that is not finite makes the bound infinite.
      real um = 0;
      #pragma unroll
      for (int f = 0; f < NF; ++f) {
         sum[f][me] = 0;
         const real a = REAL_ABS(s.u[f]);
         um = REAL_MAX(um, a <= FLT_MAX ? a : (real)INFINITY);
      }
      #pragma unroll
      for (int w = WARP_SIZE / 2; w > 0; w /= 2)
         um = REAL_MAX(um, __shfl_xor_sync(ALL_LANES, um, w));
      if (me % WARP_SIZE == 0)
         umax[me / WARP_SIZE] = um;
      __syncthreads();
      um = REAL_MAX(umax[0], umax[1]);
      const real bound = WARP_SIZE * (real)1.7320509 * um * tile.cmax;
      const real scale = bound > 0 ? (real)(1 << 30) / bound : 0;
      const real unscale = bound * ((real)1 / (1 << 30));

      for (int m = me; m < tile.count; m += UPAIR_BLOCK) {
         const int pr = pairs[tile.first + m];
         const real2 cc = coefs[tile.first + m];
         const int si = (pr >> 5) & (WARP_SIZE - 1);
         const int sk = WARP_SIZE + (pr & (WARP_SIZE - 1));
         const Slot a = slot[si], b = slot[sk];
         real xr = b.x - a.x;
         real yr = b.y - a.y;
         real zr = b.z - a.z;
         if (not ilocal)
            IMG::img2(xr, yr, zr, TINKER_IMAGE_ARGS);

         real fi[NF], fk[NF];
         const bool hot = pr & UPAIR_HOT;
         const real c1 = cc.x * (hot ? 1 : scale);
         const real c2 = cc.y * (hot ? 1 : scale);
         upairFields(xr, yr, zr, c1, c2, a.u, b.u, fi, fk);
         if (hot) {
            addPair(a.atom, b.atom, fi, fk);
         } else {
            #pragma unroll
            for (int f = 0; f < NF; ++f) {
               atomicAdd(&sum[f][si], __float2int_rn(fi[f]));
               atomicAdd(&sum[f][sk], __float2int_rn(fk[f]));
            }
         }
      }
      __syncthreads();

      int any = 0;
      #pragma unroll
      for (int f = 0; f < NF; ++f)
         any |= sum[f][me];
      if (any or not(unscale <= FLT_MAX)) { // an infinite bound makes the fields of the tile NaN
         #pragma unroll
         for (int f = 0; f < NF; ++f)
            atomic_add(sum[f][me] * unscale, &fsort[s.atom + f * natom]);
      }
      __syncthreads();
   }
}

void ufieldPairData_cu(RcOp op)
{
   if (op & RcOp::DEALLOC) {
      darray::deallocate(upl.counter, upl.tiles, upl.pairs, upl.coefs, upl.scaled, upl.scaledAtoms, upl.usort,
         upl.fsort);
      darray::deallocate(upl.rows.count, upl.rows.ra, upl.rows.rb);
      upl = UPairList();
   }
}

namespace {
// what the kernels of a model read besides the coordinates and the neighbor list
struct UPairInput
{
   const unsigned* info; // bits of the scaled pairs
   int nexclude;
   const int (*exclude)[2];
   const real* scale; // every nscale-th element is that of a pair
   int nscale;
   const real* dmp;

   UPairInput(UfieldModel m, const Spatial& st)
   {
      if (m == UfieldModel::HIPPO) {
         info = st.si1.bit0;
         nexclude = nmdwexclude, exclude = mdwexclude;
         scale = reinterpret_cast<const real*>(mdwexclude_scale) + 2, nscale = 3;
         dmp = palpha;
      } else {
         info = m == UfieldModel::AMOEBA ? st.si4.bit0 : st.si3.bit0;
         nexclude = nuexclude, exclude = uexclude;
         scale = uexclude_scale, nscale = 1;
         dmp = pdamp;
      }
   }
};

template <UfieldModel M>
void upairBuild()
{
   const auto& st = *mspatial_v2_unit;
   const UPairInput in(M, st);
   if (upl.nscaled != in.nexclude) {
      darray::renew(upl.nscaled, in.nexclude, upl.scaled, upl.scaledAtoms);
      upl.nscaled = in.nexclude;
   }
   const real off = switchOff(Switch::EWALD);
   const real aewald = ppme_unit->aewald;
   int ngrid = gpuGridSize(BLOCK_DIM);
   ngrid *= BLOCK_DIM;
   int nparallel = (st.nakpl + st.niak) * WARP_SIZE;
   nparallel = std::max(nparallel, ngrid);
   boxShapeDispatch(box_shape, [&](auto img) {
      using IMG = decltype(img);
      launch_k1s(g::s0, nparallel, ufieldPairBuild_cu1<IMG, M>, //
         st.n, TINKER_IMAGE_ARGS, off, in.info, st.sorted, st.nakpl, st.iakpl, st.niak, st.iak, st.lst, st.akc, in.dmp,
         aewald, elecDeadGroups(), elecLiveMask(), upl.npair, upl.counter, upl.tiles, upl.pairs, upl.coefs, polarity,
         upl.rows);
      if (in.nexclude > 0)
         launch_k1s(g::s0, in.nexclude, ufieldPairScaled_cu1<IMG, M>, //
            TINKER_IMAGE_ARGS, off, in.nexclude, in.exclude, in.scale, in.nscale, st.x, st.y, st.z, st.bnum, in.dmp,
            aewald, elecDeadGroups(), elecLiveMask(), &upl.counter[1], upl.scaled, upl.scaledAtoms, polarity, upl.rows);
   });
}

template <int NSET>
void upairField(const real (*uind)[3], const real (*uinp)[3], real (*field)[3], real (*fieldp)[3])
{
   const auto& st = *mspatial_v2_unit;
   launch_k1s(g::s0, st.n, ufieldPairGather_cu1<NSET>, st.n, upl.natom, st.sorted, uind, uinp, upl.usort, upl.fsort);
   int ngrid = gpuGridSize(UPAIR_BLOCK);
   ngrid *= UPAIR_BLOCK;
   int nparallel = (st.nakpl + st.niak) * UPAIR_BLOCK;
   nparallel = std::max(nparallel, ngrid);
   boxShapeDispatch(box_shape, [&](auto img) {
      using IMG = decltype(img);
      launch_k2s(g::s0, UPAIR_BLOCK, nparallel, ufieldPair_cu1<IMG, NSET>, //
         st.n, TINKER_IMAGE_ARGS, upl.nscaled, upl.scaled, upl.scaledAtoms, st.sorted, st.nakpl, st.iakpl, st.niak,
         st.iak, st.lst, st.akc, upl.tiles, upl.pairs, upl.coefs, upl.natom, upl.usort, upl.fsort);
   });
   launch_k1s(g::s0, st.n, ufieldPairScatter_cu1<NSET>, st.n, upl.natom, st.sorted, upl.fsort, field, fieldp);
}
}

UfieldPairs::UfieldPairs(UfieldModel model)
{
   if (not supported())
      return;

   const auto& st = *mspatial_v2_unit;
   upl.model = model;
   if (upl.counter == nullptr)
      darray::allocate(2, &upl.counter);
   if (upl.natom != st.n) {
      darray::renew(upl.natom, st.n, upl.rows.count);
      darray::renew(upl.natom, upairSets(model) * st.n, upl.usort);
      darray::renew(upl.natom, 3 * upairSets(model) * st.n, upl.fsort);
      upl.natom = upl.rows.natom = st.n;
      upl.rows.width = 0; // its arrays go by the number of atoms
   }
   const int nt = st.nakpl + st.niak;
   if (upl.ntile < nt) {
      darray::renew(upl.ntile, nt + nt / 4, upl.tiles);
      upl.ntile = nt + nt / 4;
   }

   const bool prec = polpcg::pcgprec and preconditions();
   const real uoff = switchOff(Switch::USOLVE);
   upl.rows.off2 = prec ? uoff * uoff : -1;

   for (;;) {
      darray::zero(g::q0, 2, upl.counter);
      if (prec)
         darray::zero(g::q0, upl.natom, upl.rows.count);
      if (model == UfieldModel::AMOEBA)
         upairBuild<UfieldModel::AMOEBA>();
      else if (model == UfieldModel::APLUS)
         upairBuild<UfieldModel::APLUS>();
      else
         upairBuild<UfieldModel::HIPPO>();
      unsigned need[2] = {0, 0};
      darray::copyout(g::q0, 2, need, upl.counter);
      waitFor(g::q0);
      const unsigned npair = need[0];
      const int longest = need[1];
      if (npair <= upl.npair and longest <= upl.rows.width)
         break;
      // too many pairs for the arrays, which are empty at first
      if (npair > upl.npair) {
         darray::renew(upl.npair, npair + npair / 8, upl.pairs, upl.coefs);
         upl.npair = npair + npair / 8;
      }
      // The build leaves out a tile whose pairs do not fit, so the rows may turn out longer the next time.
      if (longest > upl.rows.width) {
         const int width = (longest + longest / 4 + 3) / 4 * 4;
         darray::renew(upl.rows.width, (size_t)width * upl.natom, upl.rows.ra, upl.rows.rb);
         upl.rows.width = width;
      }
   }
   upl.ready = true;
}

UfieldPairs::~UfieldPairs()
{
   upl.ready = false;
}

bool UfieldPairs::ready()
{
   return upl.ready;
}

bool UfieldPairs::sparsePrecondApply(const real (*rsd)[3], const real (*rsdp)[3], real (*zrsd)[3], real (*zrsdp)[3])
{
   if (not upl.ready or upl.rows.off2 < 0) {
      if (not uspatial_v2_unit.valid())
         TINKER_THROW("The sparse preconditioner of this run needs the pair list of a solve (UfieldPairs).");
      return false;
   }
   const auto& st = *mspatial_v2_unit;
   auto* kernel = upairSets(upl.model) == 2 ? precondRows_cu1<2> : precondRows_cu1<1>;
   launch_k1s(g::s0, st.n, kernel, st.n, st.sorted, udiag, polarity, rsd, rsdp, zrsd, zrsdp, upl.rows);
   return true;
}

bool UfieldPairs::ufieldEwaldReal(const real (*uind)[3], const real (*uinp)[3], real (*field)[3], real (*fieldp)[3])
{
   if (not upl.ready)
      return false;
   auto* f = upairSets(upl.model) == 2 ? upairField<2> : upairField<1>;
   f(uind, uinp, field, fieldp);
   return true;
}
}
