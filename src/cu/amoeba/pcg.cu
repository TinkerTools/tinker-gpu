#include "ff/amoeba/induce.h"
#include "ff/amoeba/upairlist.h"
#include "ff/atom.h"
#include "ff/cumodamoeba.h"
#include "ff/elec.h"
#include "ff/image.h"
#include "ff/modamoeba.h"
#include "ff/modhippo.h"
#include "ff/pmebrick.h"
#include "ff/spatial.h"
#include "seq/launch.h"
#include "seq/tilepairs.h"
#include "seq/triangle.h"
#include "tool/cudalib.h"
#include "tool/ioprint.h"
#include <algorithm>
#include <cassert>
#include <cfloat>
#include <cmath>
#include <tinker/detail/inform.hh>
#include <tinker/detail/polpcg.hh>
#include <tinker/detail/polpot.hh>
#include <tinker/detail/units.hh>
#include <type_traits>

// The conjugate gradient solver for the induced dipoles, of every model. See ff/amoeba/induce.h for the method.
//
// The vectors are in the order of the neighbor list, and the pairs come from a list made once for all iterations
// (ff/amoeba/upairlist.h). The scalar products of the method are over vectors that the kernels of the operator and of
// the preconditioner have at hand, so all of the vector operations fit in one more kernel. The host launches the
// preconditioner of the next iteration before it reads the residual.

namespace tinker {
namespace {
// AMOEBA solves for two sets of dipoles, uind and uinp, and dual topology for those of both of its end states at once.
constexpr int PCG_SETS = 4;
constexpr int PCG_STATES = 2;

__host__
__device__
constexpr int pcgStates(int nset)
{
   return nset == PCG_SETS ? PCG_STATES : 1;
}

// Vectors of the atoms in the order of Spatial::sorted, with 3 reals an atom for each set of dipoles. The residual has
// the polarizability of each state after them, in residualQuads() real4 an atom.
struct PcgVectors
{
   int natom;
   int nset;   // of the last solve
   int maxset; // that the arrays have room for
   real *u, *y, *p, *q, *w;
   real* z;     // what the operator acts on
   real* field; // the field of z, in 3 arrays of length natom per set
   real4* r;
};
PcgVectors pv;

// What the equations have besides the fields: the polarizability and its inverse of each state, polscale with exchange
// polarization or null, and the direct dipoles of each set, in the order of the atoms.
struct PcgAtoms
{
   const real *pol[PCG_STATES], *polinv[PCG_STATES];
   const real (*polscl)[3][3];
   const real (*dir[PCG_SETS])[3];
};

// The dipoles of each set, in the order of the atoms.
template <class T>
struct PcgDipoles
{
   T (*of[PCG_SETS])[3];
};

cudaEvent_t pcg_event; // after the residual of an iteration

// The scalars, in dptr_buf. The kernels leave sums over the atoms in gam, del and rr. pcgStep() turns those of an
// iteration into the coefficients of the next.
struct PcgScalars
{
   double gam[PCG_SETS], del[PCG_SETS], rr[PCG_SETS];
   double gam0[PCG_SETS], alp0[PCG_SETS];
   real alp[PCG_SETS], bet[PCG_SETS];
   int nblock; // blocks of the kernel at hand that have added their part
};

// What the kernels tell the host, in pinned_buf.
struct PcgReport
{
   double rr[PCG_SETS]; // r.r of the last iteration
   unsigned need[2];    // UPairList::need
};

__host__
__device__
constexpr int upairSets(UfieldModel m)
{
   return m == UfieldModel::AMOEBA ? 2 : 1;
}

template <int NF>
__device__
inline void packLoad(const real* restrict a, int s, real (&v)[NF])
{
   if CONSTEXPR (NF % 2 == 0) {
      #pragma unroll
      for (int c = 0; c < NF; c += 2) {
         const real2 t = *(const real2*)&a[NF * s + c];
         v[c] = t.x, v[(c + 1) % NF] = t.y;
      }
   } else {
      #pragma unroll
      for (int c = 0; c < NF; ++c)
         v[c] = a[NF * s + c];
   }
}

template <int NF>
__device__
inline void packStore(real* restrict a, int s, const real (&v)[NF])
{
   if CONSTEXPR (NF % 2 == 0) {
      #pragma unroll
      for (int c = 0; c < NF; c += 2)
         *(real2*)&a[NF * s + c] = make_real2(v[c], v[(c + 1) % NF]);
   } else {
      #pragma unroll
      for (int c = 0; c < NF; ++c)
         a[NF * s + c] = v[c];
   }
}

__host__
__device__
constexpr int residualQuads(int nset)
{
   return (3 * nset + pcgStates(nset) + 3) / 4;
}

// These two are for the residual and the polarizabilities with it.
template <int NF>
__device__
inline void residualLoad(const real4* restrict r, int s, real (&v)[NF], real (&pol)[pcgStates(NF / 3)])
{
   constexpr int NQ = residualQuads(NF / 3);
   real a[4 * NQ];
   #pragma unroll
   for (int q = 0; q < NQ; ++q) {
      const real4 t = r[NQ * s + q];
      a[4 * q] = t.x, a[4 * q + 1] = t.y, a[4 * q + 2] = t.z, a[4 * q + 3] = t.w;
   }
   #pragma unroll
   for (int c = 0; c < NF; ++c)
      v[c] = a[c];
   #pragma unroll
   for (int j = 0; j < pcgStates(NF / 3); ++j)
      pol[j] = a[NF + j];
}

template <int NF>
__device__
inline void residualStore(real4* restrict r, int s, const real (&v)[NF], const real (&pol)[pcgStates(NF / 3)])
{
   constexpr int NQ = residualQuads(NF / 3);
   real a[4 * NQ] = {0};
   #pragma unroll
   for (int c = 0; c < NF; ++c)
      a[c] = v[c];
   #pragma unroll
   for (int j = 0; j < pcgStates(NF / 3); ++j)
      a[NF + j] = pol[j];
   #pragma unroll
   for (int q = 0; q < NQ; ++q)
      r[NQ * s + q] = make_real4(a[4 * q], a[4 * q + 1], a[4 * q + 2], a[4 * q + 3]);
}

template <int NF>
__device__
inline void packDot(const real (&a)[NF], const real (&b)[NF], real (&d)[NF / 3])
{
   #pragma unroll
   for (int f = 0; f < NF; f += 3)
      d[f / 3] += a[f] * b[f] + a[f + 1] * b[f + 1] + a[f + 2] * b[f + 2];
}

// The most warps of a block that calls packSum().
constexpr int PACK_WARPS = 8;

// Adds the sums of the threads of a block to acc.
template <int NSET>
__device__
inline void packSum(const real (&d)[NSET], double (*restrict part)[PACK_WARPS], double* restrict acc)
{
   #pragma unroll
   for (int j = 0; j < NSET; ++j) {
      double t = d[j];
      #pragma unroll
      for (int k = WARP_SIZE / 2; k > 0; k /= 2)
         t += __shfl_xor_sync(ALL_LANES, t, k);
      if (threadIdx.x % WARP_SIZE == 0)
         part[j][threadIdx.x / WARP_SIZE] = t;
   }
   __syncthreads();
   if (threadIdx.x < NSET) {
      double t = 0;
      for (int k = 0; k < blockDim.x / WARP_SIZE; ++k)
         t += part[threadIdx.x][k];
      atomicAdd(&acc[threadIdx.x], t);
   }
   __syncthreads();
}

// Whether the calling thread, one of each block, is the last one to come here. It sees the sums of all blocks.
__device__
inline bool lastBlock(int* restrict nblock)
{
   __threadfence();
   const bool last = atomicAdd(nblock, 1) == (int)gridDim.x - 1;
   if (last) {
      __threadfence();
      *nblock = 0;
   }
   return last;
}

template <int NSET>
__device__
inline void pcgStep(PcgScalars* restrict scalars)
{
   volatile PcgScalars* c = scalars;
   #pragma unroll
   for (int j = 0; j < NSET; ++j) {
      const double gam = c->gam[j], gam0 = c->gam0[j], alp0 = c->alp0[j];
      const double bet = gam0 > 0 ? gam / gam0 : 0;
      const double den = c->del[j] - (alp0 != 0 ? bet * gam / alp0 : 0);
      const double alp = den != 0 ? gam / den : 0;
      c->alp[j] = alp, c->bet[j] = bet;
      c->gam0[j] = gam, c->alp0[j] = alp;
      c->gam[j] = 0, c->del[j] = 0, c->rr[j] = 0;
   }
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

template <int NF>
__device__
inline void fieldAdd(real* restrict field, int n, int s, const real (&f)[NF])
{
   #pragma unroll
   for (int c = 0; c < NF; ++c)
      atomic_add(f[c], &field[s + c * n]);
}
}

// Adds the real space field of u to field. A block works on one tile at a time, one thread per slot, as in
// tilePairs_cu1.
template <class IMG, int NSET>
__global__
void pcgField_cu1(int n, TINKER_IMAGE_PARAMS, UPairList list, const Spatial::SortedAtom* restrict sorted,
   int nakpl, const int* restrict iakpl, int niak, const int* restrict iak, const int* restrict lst,
   const Spatial::Center* restrict akc, const real* restrict u, real* restrict field)
{
   constexpr int NF = 3 * NSET; // field components of an atom

   for (int ii = ITHREAD; ii < list.nscaled; ii += STRIDE) {
      const UPairScaled p = list.scaled[ii];
      if (p.c1 == 0 and p.c2 == 0)
         continue;
      real ui[NF], uk[NF], fi[NF], fk[NF];
      packLoad<NF>(u, p.i, ui);
      packLoad<NF>(u, p.k, uk);
      upairFields(p.x, p.y, p.z, p.c1, p.c2, ui, uk, fi, fk);
      fieldAdd<NF>(field, n, p.i, fi);
      fieldAdd<NF>(field, n, p.k, fk);
   }

   // An array for each component: lanes that read neighboring slots use different banks of the shared memory, which
   // has 32 of a word each. In an array of structures they would share a few.
   __shared__ real xs[TILE_BLOCK], ys[TILE_BLOCK], zs[TILE_BLOCK];
   using Sets = typename std::conditional<NSET == 4, real4,
      typename std::conditional<NSET == 2, real2, real>::type>::type;
   __shared__ Sets us[3][TILE_BLOCK];
   __shared__ int atom[TILE_BLOCK]; // in the sorted order
   using Sum = std::conditional<sizeof(real) == sizeof(float), int, long long>::type;
   constexpr Sum TOP = (Sum)1 << (8 * sizeof(Sum) - 2);
   __shared__ Sum sum[NF][TILE_BLOCK];
   __shared__ real umax[TILE_BLOCK / WARP_SIZE];
   const int me = threadIdx.x;

   for (int t = blockIdx.x; t < nakpl + niak; t += gridDim.x) {
      const UPairTile tile = list.tiles[t];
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

      int s;
      if (me < WARP_SIZE)
         s = min(ty * WARP_SIZE + me, n - 1);
      else if (excl)
         s = min(tx * WARP_SIZE + me - WARP_SIZE, n - 1);
      else
         s = lst[(t - nakpl) * WARP_SIZE + me - WARP_SIZE];
      real x = sorted[s].x, y = sorted[s].y, z = sorted[s].z;
      if (ilocal) {
         x -= c.x, y -= c.y, z -= c.z;
         IMG::img2(x, y, z, TINKER_IMAGE_ARGS);
      }
      atom[me] = s, xs[me] = x, ys[me] = y, zs[me] = z;
      real umy[NF];
      packLoad<NF>(u, s, umy);

      // Bounds the fields of the tile at hand: the dipoles the solver iterates on get smaller by orders of magnitude.
      // A slot is in 32 pairs at most, so no sum exceeds TOP. A dipole that is not finite makes the bound infinite.
      real um = 0;
      #pragma unroll
      for (int f = 0; f < NF; ++f) {
         sum[f][me] = 0;
         ((real*)&us[f % 3][me])[f / 3] = umy[f];
         const real a = REAL_ABS(umy[f]);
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
      const real scale = bound > 0 ? (real)TOP / bound : 0;
      const real unscale = bound <= FLT_MAX ? bound * ((real)1 / TOP) : (real)NAN;

      for (int m = me; m < tile.count; m += TILE_BLOCK) {
         const int pr = list.pairs[tile.first + m];
         const real2 cc = list.coefs[tile.first + m];
         const int si = pr >> 5 & (WARP_SIZE - 1);
         const int sk = WARP_SIZE + (pr & (WARP_SIZE - 1));
         real xr = xs[sk] - xs[si];
         real yr = ys[sk] - ys[si];
         real zr = zs[sk] - zs[si];
         if (not ilocal)
            IMG::img2(xr, yr, zr, TINKER_IMAGE_ARGS);

         real ui[NF], uk[NF], fi[NF], fk[NF];
         #pragma unroll
         for (int c = 0; c < 3; ++c) {
            const Sets vi = us[c][si], vk = us[c][sk];
            #pragma unroll
            for (int j = 0; j < NSET; ++j)
               ui[3 * j + c] = ((const real*)&vi)[j], uk[3 * j + c] = ((const real*)&vk)[j];
         }
         const bool hot = pr & UPAIR_HOT;
         const real c1 = cc.x * (hot ? 1 : scale);
         const real c2 = cc.y * (hot ? 1 : scale);
         upairFields(xr, yr, zr, c1, c2, ui, uk, fi, fk);
         if (hot) {
            fieldAdd<NF>(field, n, atom[si], fi);
            fieldAdd<NF>(field, n, atom[sk], fk);
         } else {
            #pragma unroll
            for (int f = 0; f < NF; ++f) {
               tileAdd(&sum[f][si], fi[f]);
               tileAdd(&sum[f][sk], fk[f]);
            }
         }
      }
      __syncthreads();

      Sum any = 0;
      #pragma unroll
      for (int f = 0; f < NF; ++f)
         any |= sum[f][me];
      if (any or not(unscale <= FLT_MAX)) { // or if the bound is infinite, which makes the fields of the tile NaN
         #pragma unroll
         for (int f = 0; f < NF; ++f)
            atomic_add(sum[f][me] * unscale, &field[s + f * n]);
      }
      __syncthreads();
   }
}

// Puts the dipoles in z, and clears the fields and the scalars.
template <int NSET>
__global__
void pcgStart_cu1(int n, const Spatial::SortedAtom* restrict sorted, PcgDipoles<const real> u, PcgVectors v,
   PcgScalars* restrict scalars, const unsigned* restrict need, PcgReport* restrict report)
{
   constexpr int NF = 3 * NSET;
   if (blockIdx.x == 0 and threadIdx.x == 0) {
      *scalars = PcgScalars();
      report->need[0] = need[0], report->need[1] = need[1];
   }
   for (int s = ITHREAD; s < n; s += STRIDE) {
      const int i = sorted[s].unsorted;
      real a[NF];
      #pragma unroll
      for (int f = 0; f < NF; ++f) {
         a[f] = u.of[f / 3][i][f % 3];
         v.field[s + f * n] = 0;
      }
      packStore<NF>(v.z, s, a);
   }
}

// The operator on z of an atom, number s in the sorted order, whose field from the pairs is in v.field. The rest of its
// field is \c term z - \c grad, of the mesh. FIRST: z has the dipoles u to start from, and this sets u and the
// residual, r = (udir - S u) / alpha + field, where S is polscale for exchange polarization. If not: w = A z, that is
// S z / alpha - field, and adds to z w.
template <int NSET, bool FIRST>
__device__
inline void pcgApplyAtom(int n, int i, int s, real term, const real3 (&grad)[NSET], const PcgAtoms& a,
   const PcgVectors& v, real (&zw)[NSET])
{
   constexpr int NF = 3 * NSET;
   real z[NF], f[NF];
   packLoad<NF>(v.z, s, z);
   #pragma unroll
   for (int j = 0; j < NF; j += 3) {
      const real3 g = grad[j / 3];
      f[j] = term * z[j] - g.x + v.field[s + j * n];
      f[j + 1] = term * z[j + 1] - g.y + v.field[s + (j + 1) * n];
      f[j + 2] = term * z[j + 2] - g.z + v.field[s + (j + 2) * n];
   }
   real sz[NF];
   #pragma unroll
   for (int c = 0; c < NF; ++c)
      sz[c] = z[c];
   if (NSET == 1 and a.polscl) {
      const auto& m = a.polscl[i];
      #pragma unroll
      for (int c = 0; c < 3; ++c)
         sz[c] = z[0] * m[0][c] + z[1] * m[1][c] + z[2] * m[2][c];
   }
   constexpr int NSTATE = pcgStates(NSET);
   real pinv[NSTATE];
   #pragma unroll
   for (int j = 0; j < NSTATE; ++j)
      pinv[j] = a.polinv[j][i];
   if CONSTEXPR (FIRST) {
      real pol[NSTATE];
      #pragma unroll
      for (int j = 0; j < NSTATE; ++j)
         pol[j] = a.pol[j][i];
      const real zero[NF] = {0};
      real r[NF];
      #pragma unroll
      for (int c = 0; c < NF; ++c) {
         const real dir = a.dir[c / 3][i][c % 3];
         r[c] = pol[c / 6] != 0 ? (dir - sz[c]) * pinv[c / 6] + f[c] : 0;
      }
      packStore<NF>(v.u, s, z);
      packStore<NF>(v.p, s, zero);
      packStore<NF>(v.q, s, zero);
      residualStore<NF>(v.r, s, r, pol);
   } else {
      real w[NF];
      #pragma unroll
      for (int c = 0; c < NF; ++c)
         w[c] = pinv[c / 6] * sz[c] - f[c];
      packStore<NF>(v.w, s, w);
      packDot<NF>(z, w, zw);
   }
}

// After the atoms of pcgApplyAtom(): del = z w, and the coefficients of the iteration.
template <int NSET>
__device__
inline void pcgApplySum(const real (&zw)[NSET], double (*restrict part)[PACK_WARPS], PcgScalars* restrict scalars)
{
   packSum<NSET>(zw, part, scalars->del);
   if (threadIdx.x == 0 and lastBlock(&scalars->nblock))
      pcgStep<NSET>(scalars);
}

// The operator, which takes the field of the mesh from the brick.
template <class WIN, int NSET, bool FIRST>
__global__
void pcgApplyEwald_cu1(BrickParam param, const int* restrict offset, const BrickAtom* restrict atoms,
   const real* restrict qgrid, const real* restrict qgrid2, int n, real term, const int* restrict bnum, PcgAtoms a,
   PcgVectors v, PcgScalars* restrict scalars)
{
   extern __shared__ real4 brickset[]; // for real4 points
   real* restrict brick = (real*)brickset;
   __shared__ double part[NSET][PACK_WARPS];
   real zw[NSET] = {0};
   brick_load<WIN, NSET, NSET == 1>(param, qgrid, brick, qgrid2);
   const int iend = offset[blockIdx.x + 1];
   for (int ia = brick_first<WIN::bsorder>(offset); ia < iend; ia += brick_stride<WIN::bsorder>()) {
      const int i = atoms[ia].i;
      real tuv[NSET][4];
      brick_fphi<WIN>(atoms[ia], brick, tuv);
      real3 grad[NSET];
      #pragma unroll
      for (int j = 0; j < NSET; ++j)
         grad[j] = brick_cartesian(param, tuv[j]);
      pcgApplyAtom<NSET, FIRST>(n, i, bnum[i], term, grad, a, v, zw);
   }
   if CONSTEXPR (not FIRST)
      pcgApplySum<NSET>(zw, part, scalars);
}

// Adds the field of the mesh of NSET sets, the first of which is number \c set, to \c field. This is for the
// windows whose brick has no room for all of the sets, and for dual topology without uindConvolve2_cu().
template <class WIN, int NSET>
__global__
void pcgMesh_cu1(BrickParam param, const int* restrict offset, const BrickAtom* restrict atoms,
   const real* restrict qgrid, int n, const int* restrict bnum, int set, real* restrict field)
{
   extern __shared__ real brick[];
   brick_load<WIN, NSET, false>(param, qgrid, brick);
   const int iend = offset[blockIdx.x + 1];
   for (int ia = brick_first<WIN::bsorder>(offset); ia < iend; ia += brick_stride<WIN::bsorder>()) {
      real tuv[NSET][4];
      brick_fphi<WIN>(atoms[ia], brick, tuv);
      #pragma unroll
      for (int j = 0; j < NSET; ++j) {
         const real3 grad = brick_cartesian(param, tuv[j]);
         const int s = bnum[atoms[ia].i] + 3 * (set + j) * n;
         field[s] -= grad.x;
         field[s + n] -= grad.y;
         field[s + 2 * n] -= grad.z;
      }
   }
}

// The operator when the field of the mesh, if there is one, is in v.field as well.
template <int NSET, bool FIRST>
__global__
void pcgApply_cu1(int n, real term, const Spatial::SortedAtom* restrict sorted, PcgAtoms a, PcgVectors v,
   PcgScalars* restrict scalars)
{
   __shared__ double part[NSET][PACK_WARPS];
   real zw[NSET] = {0};
   for (int s = ITHREAD; s < n; s += STRIDE) {
      const real3 grad[NSET] = {};
      pcgApplyAtom<NSET, FIRST>(n, sorted[s].unsorted, s, term, grad, a, v, zw);
   }
   if CONSTEXPR (not FIRST)
      pcgApplySum<NSET>(zw, part, scalars);
}

// One factor of the preconditioner, alpha (c r - T y), where T is the coupling of the atoms in the rows without Ewald.
// FIRST: for y = c2 alpha r, to y. If not: for the y that this has left, to z, with gam = r z and the fields cleared.
template <int NSET, bool FIRST>
__global__
void pcgPrecond_cu1(int n, real c, real c2, UPairRows rows, PcgVectors v, PcgScalars* restrict scalars)
{
   constexpr int NF = 3 * NSET;
   constexpr int NSTATE = pcgStates(NSET);
   constexpr int NU = UPairRows::NU; // neighbors whose loads are under way together
   __shared__ double part[NSET][PACK_WARPS];
   real d[NSET] = {0};
   for (int s = ITHREAD; s < n; s += STRIDE) {
      real r[NF], z[NF], pol[NSTATE];
      residualLoad<NF>(v.r, s, r, pol);
      #pragma unroll
      for (int f = 0; f < NF; ++f)
         z[f] = c * r[f];
      const int m = min(rows.count[s], rows.width); // the host has yet to check whether the row did fit
      for (int e = 0; e < m; e += NU) {
         real4 h[NU];
         int k[NU];
         real b[NU][NF];
         #pragma unroll
         for (int j = 0; j < NU; ++j) {
            const UPairRows::Bond bond = rows.bond[(e + j) * n + s];
            const int kj = rows.atom[(e + j) * n + s];
            const float2 xy = __half22float2(bond.xy), zc = __half22float2(bond.zc);
            const bool in = e + j < m;
            k[j] = in ? kj : s;
            h[j] = in ? make_real4(xy.x, xy.y, zc.x, zc.y) : make_real4(0, 0, 0, 0);
         }
         #pragma unroll
         for (int j = 0; j < NU; ++j) {
            if CONSTEXPR (FIRST) {
               real polk[NSTATE];
               residualLoad<NF>(v.r, k[j], b[j], polk);
               #pragma unroll
               for (int f = 0; f < NF; ++f)
                  b[j][f] *= c2 * polk[f / 6];
            } else {
               packLoad<NF>(v.y, k[j], b[j]);
            }
         }
         #pragma unroll
         for (int j = 0; j < NU; ++j)
            #pragma unroll
            for (int f = 0; f < NF; f += 3) {
               const real g = h[j].x * b[j][f] + h[j].y * b[j][f + 1] + h[j].z * b[j][f + 2];
               z[f] += g * h[j].x - h[j].w * b[j][f];
               z[f + 1] += g * h[j].y - h[j].w * b[j][f + 1];
               z[f + 2] += g * h[j].z - h[j].w * b[j][f + 2];
            }
      }
      #pragma unroll
      for (int f = 0; f < NF; ++f)
         z[f] *= pol[f / 6];
      packStore<NF>(FIRST ? v.y : v.z, s, z);
      if CONSTEXPR (not FIRST) {
         packDot<NF>(r, z, d);
         #pragma unroll
         for (int f = 0; f < NF; ++f)
            v.field[s + f * n] = 0;
      }
   }
   if CONSTEXPR (not FIRST)
      packSum<NSET>(d, part, scalars->gam);
}

template <int NSET>
__global__
void pcgUpdate_cu1(int n, PcgVectors v, PcgScalars* restrict scalars, double* restrict report)
{
   constexpr int NF = 3 * NSET;
   __shared__ double part[NSET][PACK_WARPS];
   real d[NSET] = {0};
   real alp[NSET], bet[NSET];
   #pragma unroll
   for (int j = 0; j < NSET; ++j)
      alp[j] = scalars->alp[j], bet[j] = scalars->bet[j];
   for (int s = ITHREAD; s < n; s += STRIDE) {
      real z[NF], w[NF], p[NF], q[NF], u[NF], r[NF], pol[pcgStates(NSET)];
      packLoad<NF>(v.z, s, z);
      packLoad<NF>(v.w, s, w);
      packLoad<NF>(v.p, s, p);
      packLoad<NF>(v.q, s, q);
      packLoad<NF>(v.u, s, u);
      residualLoad<NF>(v.r, s, r, pol);
      #pragma unroll
      for (int c = 0; c < NF; ++c) {
         p[c] = z[c] + bet[c / 3] * p[c];
         q[c] = w[c] + bet[c / 3] * q[c];
         u[c] += alp[c / 3] * p[c];
         r[c] = pol[c / 6] != 0 ? r[c] - alp[c / 3] * q[c] : 0;
      }
      packDot<NF>(r, r, d);
      packStore<NF>(v.p, s, p);
      packStore<NF>(v.q, s, q);
      packStore<NF>(v.u, s, u);
      residualStore<NF>(v.r, s, r, pol);
   }
   packSum<NSET>(d, part, scalars->rr);
   if (threadIdx.x == 0 and lastBlock(&scalars->nblock)) {
      const volatile PcgScalars* c = scalars;
      for (int j = 0; j < NSET; ++j)
         report[j] = c->rr[j];
   }
}

// The dipoles after the last step, which goes \c peek times alp0 along z + bet p.
template <int NSET>
__global__
void pcgFinish_cu1(int n, const Spatial::SortedAtom* restrict sorted, real peek, PcgVectors v,
   const PcgScalars* restrict scalars, PcgDipoles<real> out)
{
   constexpr int NF = 3 * NSET;
   real alp[NSET], bet[NSET];
   for (int j = 0; j < NSET; ++j) {
      const double gam0 = scalars->gam0[j];
      alp[j] = peek * scalars->alp0[j];
      bet[j] = gam0 > 0 ? scalars->gam[j] / gam0 : 0;
   }
   for (int s = ITHREAD; s < n; s += STRIDE) {
      const int i = sorted[s].unsorted;
      real u[NF], z[NF], p[NF];
      packLoad<NF>(v.u, s, u);
      packLoad<NF>(v.z, s, z);
      packLoad<NF>(v.p, s, p);
      #pragma unroll
      for (int c = 0; c < NF; ++c)
         out.of[c / 3][i][c % 3] = u[c] + alp[c / 3] * (z[c] + bet[c / 3] * p[c]);
   }
}

// The energy of the dipoles that solve the equations, from those of the last step before the peek, u, their residual r,
// and z, which the preconditioner made of r. It is exact but for the error of the preconditioner in r A^-1 r.
template <int NSET>
__global__
void pcgEnergy_cu1(int n, EnergyBuffer restrict ebuf, const Spatial::SortedAtom* restrict sorted, real f, PcgAtoms a,
   PcgVectors v)
{
   constexpr int NF = 3 * NSET;
   const int ithread = ITHREAD;
   for (int s = ithread; s < n; s += STRIDE) {
      const int i = sorted[s].unsorted;
      real u[NF], z[NF], r[NF], pol[pcgStates(NSET)];
      packLoad<NF>(v.u, s, u);
      packLoad<NF>(v.z, s, z);
      residualLoad<NF>(v.r, s, r, pol);
      real e = 0;
      #pragma unroll
      for (int c = 0; c < 3; ++c)
         e += a.polinv[0][i] * a.dir[NSET - 1][i][c] * u[c] + u[NF - 3 + c] * r[c] + r[NF - 3 + c] * z[c];
      atomic_add(f * e, ebuf, ithread);
   }
}

// Copies the vectors of the sets from the sorted order, or adds them. Component c of atom s is v[s*es+c*cs].
template <bool ADD>
__global__
void pcgUnsort_cu1(int n, const Spatial::SortedAtom* restrict sorted, const real* restrict v, int es, int cs,
   real (*restrict a)[3], real (*restrict ap)[3])
{
   for (int s = ITHREAD; s < n; s += STRIDE) {
      const int i = sorted[s].unsorted;
      #pragma unroll
      for (int c = 0; c < 3; ++c) {
         a[i][c] = (ADD ? a[i][c] : 0) + v[s * es + c * cs];
         if (ap)
            ap[i][c] = (ADD ? ap[i][c] : 0) + v[s * es + (c + 3) * cs];
      }
   }
}

namespace {
PcgScalars* pcgScalars()
{
   return static_cast<PcgScalars*>(dptr_buf);
}

PcgReport* pcgReport()
{
   return static_cast<PcgReport*>(pinned_buf);
}

void pcgReserve(int nset)
{
   pv.nset = nset;
   if (pv.natom == n and pv.maxset >= nset)
      return;
   darray::renew(pv.natom, 3 * nset * n, pv.u, pv.y, pv.p, pv.q, pv.w, pv.z, pv.field);
   darray::renew(pv.natom, residualQuads(nset) * n, pv.r);
   pv.natom = n;
   pv.maxset = nset;
}

template <int NSET>
void pcgField(const UPairList& list)
{
   const auto& st = *mspatial_v2_unit;
   const int nparallel
      = std::max(st.nakpl + st.niak, std::min(gpuGridSize(TILE_BLOCK), (list.nscaled - 1) / TILE_BLOCK + 1));
   boxShapeDispatch(box_shape, [&](auto img) {
      launch_k2s(g::s0, TILE_BLOCK, nparallel * TILE_BLOCK, pcgField_cu1<decltype(img), NSET>, //
         n, TINKER_IMAGE_ARGS, list, st.sorted, st.nakpl, st.iakpl, st.niak, st.iak, st.lst, st.akc, pv.z, pv.field);
   });
}

template <int NSET>
void pcgStart(const UPairList& list, const PcgDipoles<const real>& u)
{
   launch_k1s(g::s0, n, pcgStart_cu1<NSET>, //
      n, mspatial_v2_unit->sorted, u, pv, pcgScalars(), list.need, pcgReport());
}

template <int NSET, bool FIRST>
void pcgApply(const UPairList& list, const PcgAtoms& a)
{
   const auto& st = *mspatial_v2_unit;
   pcgField<NSET>(list);
   real term = 0;
   bool done = false;
   if (useEwald()) {
      const PMEUnit pu = ppme_unit;
      term = ewaldSelf(pu->aewald).s1;
      if (NSET == PCG_SETS and uindConvolve2_cu(pu, pv.z, st.bnum)) {
         const Bricks& b = bricksOfGrid(pu, g::s0);
         brickWindow<5>(pu, [&](auto win) {
            using WIN = decltype(win);
            if CONSTEXPR (NSET == PCG_SETS and BrickSets<WIN>::FOUR)
               launchBrickGather<WIN::bsorder>(g::s0, b, NSET, pu->qgrid, pcgApplyEwald_cu1<WIN, NSET, FIRST>, //
                  b.grid2, n, term, st.bnum, a, pv, pcgScalars());
         });
         return;
      }
      // otherwise the mesh takes the two sets of a state at a time
      constexpr int NMESH = NSET > 1 ? 2 : 1;
      for (int first = 0; first < NSET; first += NMESH) {
         const real* z = pv.z + 3 * first;
         uindConvolve_cu(pu, z, NMESH == 2 ? z + 3 : nullptr, 3 * NSET, st.bnum);
         const Bricks& b = bricksOfGrid(pu, g::s0);
         brickWindow<5>(pu, [&](auto win) {
            using WIN = decltype(win);
            constexpr int bsorder = WIN::bsorder;
            constexpr int NB = NMESH <= BrickSets<WIN>::NSET ? NMESH : 1; // sets of a brick
            if CONSTEXPR (NSET == NB) {
               launchBrickGather<bsorder>(g::s0, b, NSET, pu->qgrid, pcgApplyEwald_cu1<WIN, NSET, FIRST>, //
                  nullptr, n, term, st.bnum, a, pv, pcgScalars());
               done = true;
            } else {
               for (int set = 0; set < NMESH; set += NB)
                  launchBrickGather<bsorder>(g::s0, b, NB, pu->qgrid + set, pcgMesh_cu1<WIN, NB>, //
                     n, st.bnum, first + set, pv.field);
            }
         });
      }
   }
   if (not done)
      launch_k1s(g::s0, n, pcgApply_cu1<NSET, FIRST>, n, term, st.sorted, a, pv, pcgScalars());
}

template <int NSET>
void pcgPrecond(const UPairList& list)
{
   const auto c = precondPolynomial();
   if (list.rows.off2 >= 0) // or else the rows, which take what this makes, are empty
      launch_k1s(g::s0, n, pcgPrecond_cu1<NSET, true>, n, c[1], c[2], list.rows, pv, pcgScalars());
   launch_k1s(g::s0, n, pcgPrecond_cu1<NSET, false>, n, c[0], 0, list.rows, pv, pcgScalars());
}

// Whether the arrays of the list were large enough; if not, \c u still has the guess.
template <int NSET>
bool pcgSolve(UfieldModel model, const PcgDipoles<real>& u, const PcgAtoms& a)
{
   const auto& st = *mspatial_v2_unit;
   const UPairList& list = upairList(model);
   PcgReport& report = *pcgReport();
   pcgStart<NSET>(list, {u.of[0], u.of[1], u.of[2], u.of[3]});
   pcgApply<NSET, true>(list, a);
   pcgPrecond<NSET>(list);

   const bool debug = inform::debug;
   const int politer = polpot::politer;
   const real poleps = polpot::poleps;
   const real pcgpeek = polpcg::pcgpeek;
   const int maxiter = 100; // see also subroutine induce0a in induce.f
   const int miniter = std::min(3, n);
   real eps;
   int iter = 0;
   int worst = 0; // the set with the largest residual
   bool done = false;
   while (not done) {
      ++iter;
      pcgApply<NSET, false>(list, a);
      launch_k1s(g::s0, n, pcgUpdate_cu1<NSET>, n, pv, pcgScalars(), report.rr);
      // no wait for the residual while it cannot end the loop
      const bool check = debug or iter >= miniter or iter >= politer;
      if (check)
         check_rt(cudaEventRecord(pcg_event, g::s0));
      pcgPrecond<NSET>(list);
      if (not check)
         continue;
      check_rt(cudaEventSynchronize(pcg_event));
      if (not upairCheck(report.need))
         return false;

      double rr = 0;
      for (int j = 0; j < NSET; ++j)
         if (not std::isnan(rr) and not(report.rr[j] <= rr))
            rr = report.rr[j], worst = j;
      eps = units::debye * std::sqrt(rr / n);
      if (debug) {
         if (iter == 1) {
            print(stdout,
               "\n Determination of SCF Induced Dipole Moments\n\n"
               "    Iter    RMS Residual (Debye)\n\n");
         }
         print(stdout, " %8d       %-16.10f\n", iter, eps);
      }
      done = (eps < poleps and iter >= miniter) or iter >= politer;
   }
   launch_k1s(g::s0, n, pcgFinish_cu1<NSET>, n, st.sorted, pcgpeek, pv, pcgScalars(), u);

   if (debug) {
      print(stdout,
         " Induced Dipoles :    Iterations %4d      RMS "
         "Residual %14.10f\n",
         iter, eps);
   }

   // terminate the calculation if dipoles failed to converge
   if (iter >= maxiter) {
      // those of the state that is farther from it
      real(*rsd)[3] = work01_, (*rsdp)[3] = NSET > 1 ? work02_ : nullptr;
      const real* r = (const real*)pv.r + worst / 2 * 6;
      launch_k1s(g::s0, n, pcgUnsort_cu1<false>, n, st.sorted, r, 4 * residualQuads(NSET), 1, rsd, rsdp);
      induceNotConverged(rsd, rsdp);
   }
   return true;
}
}

// The equations of the state at hand.
static PcgAtoms pcgAtoms(const real (*polscl)[3][3] = nullptr)
{
   return {{polarity}, {polarity_inv}, polscl, {udir, udirp}};
}

void pcgSolve_cu(UfieldModel model, real (*uind)[3], real (*uinp)[3], const real (*polscl)[3][3])
{
   const int nset = upairSets(model);
   pcgReserve(nset);
   auto* solve = nset == 2 ? pcgSolve<2> : pcgSolve<1>;
   while (not solve(model, {uind, uinp}, pcgAtoms(polscl)))
      ;
}

void pcgSolveDt_cu(const PcgState (&s)[2])
{
   pcgReserve(PCG_SETS);
   const PcgAtoms a = {{s[0].polarity, s[1].polarity}, {s[0].polarity_inv, s[1].polarity_inv}, nullptr,
      {s[0].udir, s[0].udirp, s[1].udir, s[1].udirp}};
   while (not pcgSolve<PCG_SETS>(UfieldModel::AMOEBA, {s[0].uind, s[0].uinp, s[1].uind, s[1].uinp}, a))
      ;
}

void pcgEnergy_cu(EnergyBuffer eout)
{
   assert(pv.nset < PCG_SETS);
   const real f = -0.5 * electric / dielec;
   launch_k1b(g::s0, n, pv.nset == 2 ? pcgEnergy_cu1<2> : pcgEnergy_cu1<1>, //
      n, eout, mspatial_v2_unit->sorted, f, pcgAtoms(), pv);
}

// pcgStart() with a complete list, for the functions below.
static const UPairList& pcgStartChecked(UfieldModel model, const real (*uind)[3], const real (*uinp)[3])
{
   const int nset = upairSets(model);
   pcgReserve(nset);
   do {
      (nset == 2 ? pcgStart<2> : pcgStart<1>)(upairList(model), {uind, uinp});
      waitFor(g::q0);
   } while (not upairCheck(pcgReport()->need));
   return upairList(model);
}

void pcgField_cu(UfieldModel model, const real (*uind)[3], const real (*uinp)[3], real (*field)[3], real (*fieldp)[3])
{
   const int nset = upairSets(model);
   const UPairList& list = pcgStartChecked(model, uind, uinp);
   (nset == 2 ? pcgField<2> : pcgField<1>)(list);
   launch_k1s(g::s0, n, pcgUnsort_cu1<true>, n, mspatial_v2_unit->sorted, pv.field, 1, n, field, fieldp);
}

template <int NSET>
__global__
void pcgResidual_cu1(int n, const real* restrict pol, const Spatial::SortedAtom* restrict sorted, PcgVectors v)
{
   for (int s = ITHREAD; s < n; s += STRIDE) {
      real r[3 * NSET];
      packLoad<3 * NSET>(v.z, s, r);
      residualStore<3 * NSET>(v.r, s, r, {pol[sorted[s].unsorted]});
   }
}

// Only for the tests.
void pcgPrecond_cu(UfieldModel model, const real (*rsd)[3], const real (*rsdp)[3], real (*zrsd)[3], real (*zrsdp)[3])
{
   const int nset = upairSets(model);
   const UPairList& list = pcgStartChecked(model, rsd, rsdp);
   const auto* sorted = mspatial_v2_unit->sorted;
   launch_k1s(g::s0, n, nset == 2 ? pcgResidual_cu1<2> : pcgResidual_cu1<1>, n, polarity, sorted, pv);
   (nset == 2 ? pcgPrecond<2> : pcgPrecond<1>)(list);
   launch_k1s(g::s0, n, pcgUnsort_cu1<false>, n, sorted, pv.z, 3 * nset, 1, zrsd, zrsdp);
}

void pcgData_cu(RcOp op)
{
   upairData_cu(op);

   if (op & RcOp::DEALLOC) {
      darray::deallocate(pv.u, pv.y, pv.p, pv.q, pv.w, pv.z, pv.field, pv.r);
      pv = PcgVectors();
      check_rt(cudaEventDestroy(pcg_event));
   }

   if (op & RcOp::ALLOC)
      check_rt(cudaEventCreateWithFlags(&pcg_event, cudaEventDisableTiming));
}
}

namespace tinker {
// The direct induced dipoles.
__global__
static void pcgUdir2_cu1(int n, const real* restrict polarity, real (*restrict udir)[3], real (*restrict udirp)[3],
   const real (*restrict field)[3], const real (*restrict fieldp)[3])
{
   for (int i = ITHREAD; i < n; i += STRIDE) {
      real poli = polarity[i];
      #pragma unroll
      for (int j = 0; j < 3; ++j) {
         udir[i][j] = poli * field[i][j];
         udirp[i][j] = poli * fieldp[i][j];
      }
   }
}

void induceStart1_cu(const real (*field)[3], const real (*fieldp)[3], real (*uind)[3], real (*uinp)[3])
{
   launch_k1s(g::s0, n, pcgUdir2_cu1, n, polarity, udir, udirp, field, fieldp);

   const UGuess guess = induceGuess();
   if (guess == UGuess::PREDICT) {
      ulspredSum(uind, uinp);
   } else if (guess == UGuess::DIRECT) {
      darray::copy(g::q0, n, uind, udir);
      darray::copy(g::q0, n, uinp, udirp);
   } else {
      darray::zero(g::q0, n, uind, uinp);
   }
}

void induceMutualPcg1_cu(real (*uind)[3], real (*uinp)[3])
{
   auto* field = work01_;
   auto* fieldp = work02_;

   dfield(field, fieldp);
   induceStart1_cu(field, fieldp, uind, uinp);
   pcgSolve_cu(UfieldModel::AMOEBA, uind, uinp, nullptr);
}
}
