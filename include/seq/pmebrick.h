#pragma once
#include "ff/prolate.h"
#include "math/libfunc.h"
#include "math/realn.h"
#include "seq/seq.h"

// Spreading and interpolation by bricks of the PME grid.
//
// An atom belongs to the brick that its stencil starts in, and the atoms are sorted by brick once per set of
// coordinates. A block of threads spreads the atoms of one brick in shared memory and stores it padded with the
// bsorder-1 points that their stencils reach beyond it; brickSum_cu1 then adds the padded bricks up in the grid. No
// atomics are needed. A block interpolates at the atoms of one brick from a copy of it in shared memory.
//
// The kernels are templates of the window, a SplineWindow or a ProlateWindow of 4 to 8 points.
// ff/pmebrick.h launches them.

#ifdef __CUDACC__
namespace tinker {
/// \addtogroup pme
/// \{
extern __constant__ MeshWindow mesh_window_dev;

/// \brief The B-spline of order ORDER.
template <int ORDER>
struct SplineWindow
{
   static constexpr int bsorder = ORDER;
   static constexpr int NCOEF = ORDER; ///< Number of coefficients.

   /// The coefficients of derivative \c l at point \c k.
   __device__
   static const real* coef(int l, int k)
   {
      return mesh_window_dev.spline[bsorder - MeshWindow::MINORDER][l][k];
   }
};

/// \brief The prolate window with ORDER points.
template <int ORDER>
struct ProlateWindow
{
   static constexpr int bsorder = ORDER;
   static constexpr int NCOEF = MeshWindow::NWIN;

   __device__
   static const real* coef(int l, int k)
   {
      return mesh_window_dev.prolate[l][k];
   }
};

/// \brief The position of a site in its brick in grid spacings, and its atom number.
struct BrickAtom
{
   real x, y, z;
   int i;
};

/// \brief One axis of the grid. Its size need not be a multiple of the number of bricks, whose sizes then differ by
/// one.
struct BrickAxis
{
   int nfft;
   int nbrick;
   int npad; ///< Points of the largest padded brick.
   real3 recip;
};

struct BrickParam
{
   BrickAxis ax1, ax2, ax3;
   int bsorder; ///< Points of the window along an axis.
   int npad;    ///< Points of a padded brick.
   int nshare;  ///< Blocks that share the atoms of a brick; more than one where a coarse grid has few bricks.
};

/// \brief The quotient of two small integers, neither negative; \c inv is 1.0f over the divisor.
__device__
inline int brick_divide(int i, float inv)
{
   return __float2int_rd((i + 0.5f) * inv);
}

/// \brief The brick of grid point \c igrid along an axis.
__device__
inline int brick_of_grid(const BrickAxis& ax, int igrid)
{
   return igrid * ax.nbrick / ax.nfft;
}

/// \brief The first grid point of brick \c ibrick along an axis.
__device__
inline int brick_start(const BrickAxis& ax, int ibrick)
{
   return (ibrick * ax.nfft + ax.nbrick - 1) / ax.nbrick;
}

/// \brief Where grid point \c igrid is along an axis, in units of the pads, in either of the padded bricks that may
/// reach it: its own and the one before. The second is negative if that brick is too far.
__device__
inline int2 brick_reach(const BrickAxis& ax, int bsorder, int igrid, int brickstride, int padstride)
{
   const int ibrick = brick_of_grid(ax, igrid);
   const int ipad = igrid - brick_start(ax, ibrick);
   const int jbrick = ibrick ? ibrick - 1 : ax.nbrick - 1;
   const int jpad = igrid - brick_start(ax, jbrick) + (ibrick ? 0 : ax.nfft);
   return make_int2(ibrick * brickstride + ipad * padstride,
      ipad < bsorder - 1 ? jbrick * brickstride + jpad * padstride : -1);
}

/// \brief The value of grid point \c igrid1, \c igrid2, \c igrid3 for each of the NSET sets in \c pad: the sum over the
/// padded bricks that reach it. A brick is at least bsorder-1 points wide, so along each axis these are only the one of
/// the point and the one before.
template <int NSET>
__device__
inline void brick_point(const BrickParam& p, const real* restrict pad, int igrid1, int igrid2, int igrid3,
   real (&restrict sum)[NSET])
{
   const int next = p.npad * p.nshare; // from one brick to another
   const int2 at1 = brick_reach(p.ax1, p.bsorder, igrid1, next, 1);
   const int2 at2 = brick_reach(p.ax2, p.bsorder, igrid2, next * p.ax1.nbrick, p.ax1.npad);
   const int2 at3 = brick_reach(p.ax3, p.bsorder, igrid3, next * p.ax1.nbrick * p.ax2.nbrick, p.ax1.npad * p.ax2.npad);
   #pragma unroll
   for (int iset = 0; iset < NSET; ++iset)
      sum[iset] = 0;
   for (int k = 0; k < p.nshare; ++k) {
      // all loads are under way before the first of them is needed
      real v[8][NSET];
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
         const int i1 = j & 1 ? at1.y : at1.x;
         const int i2 = j & 2 ? at2.y : at2.x;
         const int i3 = j & 4 ? at3.y : at3.x;
         const bool in = (i1 | i2 | i3) >= 0;
         const int i = i1 + i2 + i3 + k * p.npad;
         if CONSTEXPR (NSET == 2) {
            const real2 q = in ? ((const real2*)pad)[i] : make_real2(0, 0);
            v[j][0] = q.x, v[j][NSET - 1] = q.y;
         } else {
            v[j][0] = in ? pad[i] : 0;
         }
      }
      #pragma unroll
      for (int j = 0; j < 8; ++j)
         #pragma unroll
         for (int iset = 0; iset < NSET; ++iset)
            sum[iset] += v[j][iset];
   }
}

/// \brief The staggered walk over the stencils of the atoms of a warp.
///
/// Every lane has an atom of its own, whose stencil has one row along x in each of the bsorder^2 residue classes of
/// (y,z) modulo bsorder. All lanes go through the classes in the same order, but each starts at a class of its own, so
/// at any step their rows are of different classes, and no two lanes ever meet at a point, wherever their atoms are.
///
/// A 64-bit access of a warp to shared memory takes two clocks if each half of the warp stays out of its own way, for
/// which its lanes should be at different ones of the 16 pairs of banks. So half a warp has atoms in 2*bsorder lanes,
/// which at any step are in all classes of y for two consecutive classes of z, and index() puts those in different
/// pairs.
template <int bsorder>
struct BrickWalk
{
   static_assert(4 <= bsorder and bsorder <= 8,
      "Half a warp has room for 2*bsorder atoms, and rowZ() for four to eight points.");
   static constexpr int NHALF = 2 * bsorder; ///< Lanes of half a warp with an atom.
   static constexpr int NLANE = 2 * NHALF;   ///< Lanes of a warp with an atom.
   static constexpr int NWIDE = 2;           ///< A padded brick is at most NWIDE*bsorder points wide.
   static constexpr int NROW = bsorder > 7 ? 64 : 16 * (bsorder - 3); ///< Reals set aside for the classes.
   static constexpr int LDX = NROW * NWIDE * NWIDE;                   ///< From one x to the next.

   /// The number of the atom of a lane among the NLANE of a warp, or -1.
   __device__
   static int slot(int lane)
   {
      const int half = lane % 16;
      return half < NHALF ? half + (lane / 16) * NHALF : -1;
   }

   __device__
   static int rowY(int iy)
   {
      return iy < bsorder ? iy : iy - bsorder + NROW;
   }

   __device__
   static int rowZ(int iz)
   {
      const int base = iz < bsorder ? 0 : NROW * NWIDE;
      iz -= iz < bsorder ? 0 : bsorder;
      if CONSTEXPR (bsorder >= 6)
         return base + 8 * iz;
      else if CONSTEXPR (bsorder == 5)
         return base + (iz == 4 ? 10 : 5 * iz + (iz >= 2 ? 6 : 0));
      else
         return base + 4 * iz;
   }

   /// Where a point of the padded brick is in shared memory.
   __device__
   static int index(int ix, int iy, int iz)
   {
      return rowY(iy) + rowZ(iz) + LDX * ix;
   }

   /// The point that a walk from class \c iclass comes to first in a stencil from \c igrid.
   __device__
   static int first(int iclass, int igrid)
   {
      const int k = iclass - igrid % bsorder;
      return k < 0 ? k + bsorder : k;
   }
};

/// \brief The window for a site that is a fraction \c w past a grid point: \c thetai[l][k] is derivative l at point k
/// of its stencil.
template <int LEVEL, class WIN>
__device__
inline void brick_theta(real w, real (&restrict thetai)[LEVEL][WIN::bsorder])
{
   constexpr int bsorder = WIN::bsorder;
   constexpr int neven = (WIN::NCOEF - 1) / 2 * 2; // the highest even power
   constexpr int nodd = WIN::NCOEF / 2 * 2 - 1;    // the highest odd power
   const real v = 2 * w - 1;
   const real v2 = v * v;
   #pragma unroll
   for (int l = 0; l < LEVEL; ++l) {
      #pragma unroll
      for (int k = 0; k < (bsorder + 1) / 2; ++k) {
         const real* coef = WIN::coef(l, k);
         real even = coef[neven];
         real odd = coef[nodd];
         #pragma unroll
         for (int i = neven - 2; i >= 0; i -= 2)
            even = even * v2 + coef[i];
         #pragma unroll
         for (int i = nodd - 2; i > 0; i -= 2)
            odd = odd * v2 + coef[i];
         odd *= v;
         // points k and bsorder-1-k mirror each other
         thetai[l][bsorder - 1 - k] = l % 2 ? odd - even : even - odd;
         thetai[l][k] = even + odd;
      }
   }
}

/// \brief Turns \c thetai, so that point (k+first)%bsorder of the stencil becomes point k.
template <int LEVEL, int bsorder>
__device__
inline void brick_rotate(real (&restrict thetai)[LEVEL][bsorder], int first)
{
   #pragma unroll
   for (int l = 0; l < LEVEL; ++l) {
      #pragma unroll
      for (int bit = 4; bit > 0; bit /= 2) {
         real temp[bsorder];
         #pragma unroll
         for (int k = 0; k < bsorder; ++k)
            temp[k] = (first & bit) ? thetai[l][(k + bit) % bsorder] : thetai[l][k];
         #pragma unroll
         for (int k = 0; k < bsorder; ++k)
            thetai[l][k] = temp[k];
      }
   }
}

/// \brief The derivatives in x, y, and z of the 20 terms of fphi, two bits a term:
/// 000 100 010 001 200 020 002 110 101 011 300 030 003 210 201 120 021 102 012 111
constexpr unsigned long long BRICK_DERIV_X = 293805834756ull;
constexpr unsigned long long BRICK_DERIV_Y = 354414774288ull;
constexpr unsigned long long BRICK_DERIV_Z = 451290669120ull;
__device__
constexpr int brick_deriv(unsigned long long deriv, int m)
{
   return (int)((deriv >> (2 * m)) & 3);
}

/// \brief Copies the padded brick of a block from the grid to shared memory, and ends with a barrier.
/// \tparam WIN    The window.
/// \tparam NSET   Number of potentials: one, the two of the real and imaginary parts, or four, of two grids.
/// \tparam REAL   The grid is real, with the padded rows of fftbackOneSet(). If not, one potential is every other real.
/// \param qgrid   The grid.
/// \param brick   [out] The shared memory of launchBrickGather().
/// \param qgrid2  The second grid.
template <class WIN, int NSET, bool REAL>
__device__
inline void brick_load(const BrickParam& p, const real* restrict qgrid, real* restrict brick,
   const real* restrict qgrid2 = nullptr)
{
   const int nfft1 = p.ax1.nfft;
   const int nfft2 = p.ax2.nfft;
   const int nfft3 = p.ax3.nfft;
   const int ldx = REAL ? 2 * (nfft1 / 2 + 1) : nfft1;
   const int ibrick = blockIdx.x / p.nshare;
   const int ibrick23 = ibrick / p.ax1.nbrick;
   const int ibrick3 = ibrick23 / p.ax2.nbrick;
   const int start1 = brick_start(p.ax1, ibrick - ibrick23 * p.ax1.nbrick);
   const int start2 = brick_start(p.ax2, ibrick23 - ibrick3 * p.ax2.nbrick);
   const int start3 = brick_start(p.ax3, ibrick3);
   const int npad1 = p.ax1.npad;
   const int npad2 = p.ax2.npad;
   const int npad = p.npad;
   for (int i = threadIdx.x; i < npad; i += blockDim.x) {
      const int i23 = i / npad1;
      const int ix = i - i23 * npad1;
      const int iz = i23 / npad2;
      const int iy = i23 - iz * npad2;
      int igrid1 = start1 + ix;
      int igrid2 = start2 + iy;
      int igrid3 = start3 + iz;
      igrid1 -= (igrid1 >= nfft1 ? nfft1 : 0);
      igrid2 -= (igrid2 >= nfft2 ? nfft2 : 0);
      igrid3 -= (igrid3 >= nfft3 ? nfft3 : 0);
      const int igrid = igrid1 + ldx * (igrid2 + nfft2 * igrid3);
      const int index = BrickWalk<WIN::bsorder>::index(ix, iy, iz);
      if CONSTEXPR (NSET == 4) {
         const real2 q = ((const real2*)qgrid)[igrid], q2 = ((const real2*)qgrid2)[igrid];
         ((real4*)brick)[index] = make_real4(q.x, q.y, q2.x, q2.y);
      } else if CONSTEXPR (NSET == 2)
         ((real2*)brick)[index] = ((const real2*)qgrid)[igrid];
      else
         brick[index] = qgrid[REAL ? igrid : 2 * igrid];
   }
   __syncthreads();
}

/// \brief The first of the atoms that a thread interpolates at. The others follow brick_stride() apart, up to the last
/// atom of the block, <tt>offset[blockIdx.x+1]</tt>; some lanes have none.
template <int bsorder>
__device__
inline int brick_first(const int* restrict offset)
{
   using Walk = BrickWalk<bsorder>;
   const int slot = Walk::slot(threadIdx.x % WARP_SIZE);
   const int iwarp = threadIdx.x / WARP_SIZE;
   return slot < 0 ? offset[blockIdx.x + 1] : offset[blockIdx.x] + iwarp * Walk::NLANE + slot;
}

template <int bsorder>
__device__
inline int brick_stride()
{
   return blockDim.x / WARP_SIZE * BrickWalk<bsorder>::NLANE;
}

/// \brief The potentials at an atom from brick_load().
/// \tparam WIN    The window.
/// \tparam NTUV   Number of terms: 4, 10, or 20, with up to 1, 2, or 3 derivatives.
/// \param tuv     [out] The terms of fphi, in grid spacings.
template <class WIN, int NSET, int NTUV>
__device__
inline void brick_fphi(const BrickAtom& atom, const real* restrict brick, real (&restrict tuv)[NSET][NTUV])
{
   constexpr int bsorder = WIN::bsorder;
   using Walk = BrickWalk<bsorder>;
   constexpr int LEVEL = NTUV == 20 ? 4 : (NTUV == 10 ? 3 : 2);
   constexpr int NTU = LEVEL * (LEVEL + 1) / 2;
   const int slot = Walk::slot(threadIdx.x % WARP_SIZE);

   // the window in the order of the walk, and where its rows are
   const int igrid1 = (int)atom.x;
   const int igrid2 = (int)atom.y;
   const int igrid3 = (int)atom.z;
   real thetai1[LEVEL][bsorder], thetai2[LEVEL][bsorder], thetai3[LEVEL][bsorder];
   brick_theta<LEVEL, WIN>(atom.x - igrid1, thetai1);
   brick_theta<LEVEL, WIN>(atom.y - igrid2, thetai2);
   brick_theta<LEVEL, WIN>(atom.z - igrid3, thetai3);
   const int first2 = Walk::first(slot % bsorder, igrid2);
   const int first3 = Walk::first(slot / bsorder % bsorder, igrid3);
   brick_rotate<LEVEL, bsorder>(thetai2, first2);
   brick_rotate<LEVEL, bsorder>(thetai3, first3);
   int ybase[bsorder], zbase[bsorder];
   #pragma unroll
   for (int k = 0; k < bsorder; ++k) {
      const int k2 = k + first2;
      const int k3 = k + first3;
      ybase[k] = Walk::rowY(igrid2 + k2 - (k2 >= bsorder ? bsorder : 0));
      zbase[k] = Walk::rowZ(igrid3 + k3 - (k3 >= bsorder ? bsorder : 0));
   }

   #pragma unroll
   for (int iset = 0; iset < NSET; ++iset)
      #pragma unroll
      for (int m = 0; m < NTUV; ++m)
         tuv[iset][m] = 0;
   #pragma unroll
   for (int iz = 0; iz < bsorder; ++iz) {
      // i derivatives in x and j in y are term j*LEVEL - j*(j-1)/2 + i
      real tu[NSET][NTU];
      #pragma unroll
      for (int iset = 0; iset < NSET; ++iset)
         #pragma unroll
         for (int m = 0; m < NTU; ++m)
            tu[iset][m] = 0;
      #pragma unroll
      for (int iy = 0; iy < bsorder; ++iy) {
         const int base = Walk::LDX * igrid1 + ybase[iy] + zbase[iz];
         real t[NSET][LEVEL];
         #pragma unroll
         for (int iset = 0; iset < NSET; ++iset)
            #pragma unroll
            for (int i = 0; i < LEVEL; ++i)
               t[iset][i] = 0;
         #pragma unroll
         for (int ix = 0; ix < bsorder; ++ix) {
            real tq[4];
            if CONSTEXPR (NSET == 4) {
               const real4 q = ((const real4*)brick)[base + Walk::LDX * ix];
               tq[0] = q.x, tq[1] = q.y, tq[2] = q.z, tq[3] = q.w;
            } else if CONSTEXPR (NSET == 2) {
               const real2 q = ((const real2*)brick)[base + Walk::LDX * ix];
               tq[0] = q.x;
               tq[1] = q.y;
            } else {
               tq[0] = brick[base + Walk::LDX * ix];
            }
            #pragma unroll
            for (int iset = 0; iset < NSET; ++iset)
               #pragma unroll
               for (int i = 0; i < LEVEL; ++i)
                  t[iset][i] += tq[iset] * thetai1[i][ix];
         }
         #pragma unroll
         for (int iset = 0; iset < NSET; ++iset)
            #pragma unroll
            for (int j = 0; j < LEVEL; ++j)
               #pragma unroll
               for (int i = 0; i < LEVEL - j; ++i)
                  tu[iset][j * LEVEL - j * (j - 1) / 2 + i] += t[iset][i] * thetai2[j][iy];
      }
      #pragma unroll
      for (int iset = 0; iset < NSET; ++iset)
         #pragma unroll
         for (int m = 0; m < NTUV; ++m) {
            const int i = brick_deriv(BRICK_DERIV_X, m);
            const int j = brick_deriv(BRICK_DERIV_Y, m);
            const int k = brick_deriv(BRICK_DERIV_Z, m);
            tuv[iset][m] += tu[iset][j * LEVEL - j * (j - 1) / 2 + i] * thetai3[k][iz];
         }
   }
}

/// \brief The Cartesian gradient of a potential from terms 1 to 3 of brick_fphi().
__device__
inline real3 brick_cartesian(const BrickParam& p, const real* restrict tuv)
{
   const BrickAxis &a = p.ax1, &b = p.ax2, &c = p.ax3;
   const real du1 = a.nfft * tuv[1];
   const real du2 = b.nfft * tuv[2];
   const real du3 = c.nfft * tuv[3];
   return make_real3(a.recip.x * du1 + b.recip.x * du2 + c.recip.x * du3,
      a.recip.y * du1 + b.recip.y * du2 + c.recip.y * du3, a.recip.z * du1 + b.recip.z * du2 + c.recip.z * du3);
}
/// \}
}
#endif
