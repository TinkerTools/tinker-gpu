#include "ff/box.h"
#include "ff/pmebrick.h"
#include "seq/launch.h"
#include "tool/accasync.h"
#include "tool/darray.h"
#include <algorithm>
#include <cmath>
#include <vector>

// Fourier transforms of many short lines by one block, in its shared memory. The forward ones take the lines in their
// natural order and leave the frequencies where the butterflies put them; the inverse ones run the same passes
// backwards. A convolution needs no other order, as long as its factors have the same one.

namespace tinker {
namespace {
// How to transform lines of n points: a pass for each factor of n.
struct BlockFftAxis
{
   static constexpr int MAXPASS = 7;
   int n;
   int npass;
   int radix[MAXPASS]; ///< In the order of the forward transform: 2, 3, 4, 5, 6 or 8.
   real2* tw;          ///< exp(-2 pi i k/n) for k from 0 to n-1.
};
}

__device__
inline real2 operator+(real2 a, real2 b)
{
   return make_real2(a.x + b.x, a.y + b.y);
}

__device__
inline real2 operator-(real2 a, real2 b)
{
   return make_real2(a.x - b.x, a.y - b.y);
}

__device__
inline real2 complexMul(real2 a, real2 b)
{
   return make_real2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

__device__
inline real2 complexConj(real2 a)
{
   return make_real2(a.x, -a.y);
}

// -i times s a.
__device__
inline real2 complexMinusI(real2 a, real s = 1)
{
   return make_real2(s * a.y, -s * a.x);
}

// The forward transforms of a few points.
__device__
inline void blockButterfly(real2 (&restrict v)[2])
{
   const real2 a = v[0];
   v[0] = a + v[1], v[1] = a - v[1];
}

__device__
inline void blockButterfly(real2 (&restrict v)[3])
{
   constexpr real c = -0.5, s = 0.86602540378443864676; // cos and sin of 120 degrees
   const real2 a = v[1] + v[2], t = complexMinusI(v[1] - v[2], s);
   const real2 m = make_real2(v[0].x + c * a.x, v[0].y + c * a.y);
   v[0] = v[0] + a, v[1] = m + t, v[2] = m - t;
}

__device__
inline void blockButterfly(real2 (&restrict v)[4])
{
   const real2 a = v[0] + v[2], b = v[0] - v[2];
   const real2 c = v[1] + v[3], d = complexMinusI(v[1] - v[3]);
   v[0] = a + c, v[1] = b + d, v[2] = a - c, v[3] = b - d;
}

__device__
inline void blockButterfly(real2 (&restrict v)[5])
{
   constexpr real c1 = 0.30901699437494742410, s1 = 0.95105651629515357212;  // of 72 degrees
   constexpr real c2 = -0.80901699437494742410, s2 = 0.58778525229247312917; // of 144 degrees
   const real2 a1 = v[1] + v[4], b1 = v[1] - v[4];
   const real2 a2 = v[2] + v[3], b2 = v[2] - v[3];
   const real2 m1 = make_real2(v[0].x + c1 * a1.x + c2 * a2.x, v[0].y + c1 * a1.y + c2 * a2.y);
   const real2 m2 = make_real2(v[0].x + c2 * a1.x + c1 * a2.x, v[0].y + c2 * a1.y + c1 * a2.y);
   const real2 t1 = complexMinusI(make_real2(s1 * b1.x + s2 * b2.x, s1 * b1.y + s2 * b2.y));
   const real2 t2 = complexMinusI(make_real2(s2 * b1.x - s1 * b2.x, s2 * b1.y - s1 * b2.y));
   v[0] = v[0] + a1 + a2, v[1] = m1 + t1, v[2] = m2 + t2, v[3] = m2 - t2, v[4] = m1 - t1;
}

__device__
inline void blockButterfly(real2 (&restrict v)[6])
{
   constexpr real h = 0.86602540378443864676;
   real2 a[3] = {v[0] + v[3], v[1] + v[4], v[2] + v[5]};
   real2 b[3] = {v[0] - v[3], complexMul(v[1] - v[4], make_real2(0.5, -h)),
      complexMul(v[2] - v[5], make_real2(-0.5, -h))};
   blockButterfly(a);
   blockButterfly(b);
   v[0] = a[0], v[1] = b[0], v[2] = a[1], v[3] = b[1], v[4] = a[2], v[5] = b[2];
}

__device__
inline void blockButterfly(real2 (&restrict v)[8])
{
   constexpr real h = 0.70710678118654752440;
   const real2 d1 = v[1] - v[5], d3 = v[3] - v[7];
   real2 a[4] = {v[0] + v[4], v[1] + v[5], v[2] + v[6], v[3] + v[7]};
   real2 b[4] = {v[0] - v[4], make_real2(h * (d1.x + d1.y), h * (d1.y - d1.x)), complexMinusI(v[2] - v[6]),
      make_real2(h * (d3.y - d3.x), -h * (d3.x + d3.y))};
   blockButterfly(a);
   blockButterfly(b);
   v[0] = a[0], v[1] = b[0], v[2] = a[1], v[3] = b[1], v[4] = a[2], v[5] = b[2], v[6] = a[3], v[7] = b[3];
}

// One pass of blockFft(), over transforms of len points, which are n/len in every line.
template <int R, bool INVERSE>
__device__
inline void blockFftPass(real2* restrict s, int n, const real2* restrict tw, int len, int es, int nline, int ls)
{
   const int m = len / R;
   const int nb = n / R; // butterflies of a line
   const int step = n / len;
   // the inner loop goes over what is closer together, the points or the lines
   const bool linefast = ls < es;
   const int nfast = linefast ? nline : nb;
   const float invfast = 1.0f / nfast;
   const float invm = 1.0f / m;
   for (int b = threadIdx.x; b < nb * nline; b += blockDim.x) {
      const int slow = brick_divide(b, invfast);
      const int fast = b - slow * nfast;
      const int line = linefast ? fast : slow;
      const int ib = linefast ? slow : fast;
      const int j0 = brick_divide(ib, invm); // which of the transforms
      const int j = ib - j0 * m;
      real2* restrict q = s + line * ls + (j0 * len + j) * es;
      real2 v[R];
      // the inverse transform is the conjugate of the forward one of the conjugates
      #pragma unroll
      for (int r = 0; r < R; ++r) {
         v[r] = q[r * m * es];
         if CONSTEXPR (INVERSE) {
            v[r] = complexConj(v[r]);
            if (r > 0)
               v[r] = complexMul(v[r], tw[r * j * step]);
         }
      }
      blockButterfly(v);
      #pragma unroll
      for (int r = 0; r < R; ++r) {
         if CONSTEXPR (INVERSE)
            v[r] = complexConj(v[r]);
         else if (r > 0)
            v[r] = complexMul(v[r], tw[r * j * step]);
         q[r * m * es] = v[r];
      }
   }
}

// Transforms nline lines in place, by all threads of the block, and ends with a barrier. Point e of line
// l is s[e*es+l*ls]. tw is a copy of BlockFftAxis::tw, best in shared memory. The inverse transform is not
// divided by n.
template <bool INVERSE>
__device__
inline void blockFft(real2* restrict s, const BlockFftAxis& ax, const real2* restrict tw, int es, int nline, int ls)
{
   int len = INVERSE ? 1 : ax.n;
   for (int ip = 0; ip < ax.npass; ++ip) {
      const int r = ax.radix[INVERSE ? ax.npass - 1 - ip : ip];
      if CONSTEXPR (INVERSE)
         len *= r;
      if (r == 2)
         blockFftPass<2, INVERSE>(s, ax.n, tw, len, es, nline, ls);
      else if (r == 3)
         blockFftPass<3, INVERSE>(s, ax.n, tw, len, es, nline, ls);
      else if (r == 4)
         blockFftPass<4, INVERSE>(s, ax.n, tw, len, es, nline, ls);
      else if (r == 5)
         blockFftPass<5, INVERSE>(s, ax.n, tw, len, es, nline, ls);
      else if (r == 6)
         blockFftPass<6, INVERSE>(s, ax.n, tw, len, es, nline, ls);
      else
         blockFftPass<8, INVERSE>(s, ax.n, tw, len, es, nline, ls);
      if CONSTEXPR (not INVERSE)
         len /= r;
      __syncthreads();
   }
}
}

// The convolution of a small PME grid in three kernels. A block of meshPlane_cu1 sums the padded bricks of one xy plane
// and transforms it; a block of meshLine_cu1 takes some lines along z through their transform, the product with the
// influence function, and the inverse transform; and a block of meshBack_cu1 transforms a plane back. Each of them
// reads and writes the grid once, where the FFT library and pmeConv() go over it a dozen times.
//
// A line and a plane have to fit in the shared memory of a block.

namespace tinker {
namespace {
constexpr int MESH_NMAX = 128;                // most points of an axis
constexpr int MESH_LINES = WARP_SIZE;         // lines of a block of meshLine_cu1
constexpr int MESH_PLANE_BLOCK = 768;         // threads of a block for a plane; few registers are left for each
constexpr int MESH_LINE_BLOCK = 256;          // and for some lines
constexpr size_t MESH_SHARED_MAX = 48 * 1024; // bytes of shared memory of a block

struct MeshFft
{
   BlockFftAxis ax1, ax2, ax3;
   int* pos1; // where the transform along x leaves a frequency
};
}

__device__
inline void meshTwiddle(const BlockFftAxis& ax, real2* restrict tw)
{
   for (int i = threadIdx.x; i < ax.n; i += blockDim.x)
      tw[i] = ax.tw[i];
}

// The spectrum of two sets is that of a complex grid, with every axis in the order of blockFft(). That of one set is
// the half spectrum of a real grid, nfft1/2+1 frequencies long along x, where they are in their natural order.
template <int NSET>
__global__
__launch_bounds__(MESH_PLANE_BLOCK)
void meshPlane_cu1(BrickParam p, MeshFft f, const real* restrict pad, real2* restrict grid)
{
   extern __shared__ real4 shared[];
   __shared__ real2 tw1[MESH_NMAX], tw2[MESH_NMAX];
   real2* restrict s = (real2*)shared;
   meshTwiddle(f.ax1, tw1);
   meshTwiddle(f.ax2, tw2);
   const int nfft1 = f.ax1.n, nfft2 = f.ax2.n;
   const int iz = blockIdx.x;
   if CONSTEXPR (NSET == 2) {
      for (int i = threadIdx.x; i < nfft1 * nfft2; i += blockDim.x) {
         const int iy = i / nfft1;
         real sum[NSET];
         brick_point<NSET>(p, pad, i - iy * nfft1, iy, iz, sum);
         s[i] = make_real2(sum[0], sum[NSET - 1]);
      }
      __syncthreads();
      blockFft<false>(s, f.ax1, tw1, 1, nfft2, nfft1);
      blockFft<false>(s, f.ax2, tw2, nfft1, nfft1, 1);
      real4* restrict out = (real4*)(grid + iz * nfft1 * nfft2);
      for (int i = threadIdx.x; i < nfft1 * nfft2 / 2; i += blockDim.x)
         out[i] = shared[i];
   } else {
      // two rows are the real and imaginary parts of a complex one
      const int nx = nfft1 / 2 + 1;
      for (int i = threadIdx.x; i < nfft1 * nfft2; i += blockDim.x) {
         const int iy = i / nfft1, ix = i - iy * nfft1;
         real sum[NSET];
         brick_point<NSET>(p, pad, ix, iy, iz, sum);
         ((real*)s)[2 * (iy / 2 * nfft1 + ix) + iy % 2] = sum[0];
      }
      __syncthreads();
      blockFft<false>(s, f.ax1, tw1, 1, nfft2 / 2, nfft1);
      real2* restrict t = s + nfft1 * (nfft2 / 2);
      for (int i = threadIdx.x; i < nx * (nfft2 / 2); i += blockDim.x) {
         const int iy = i / nx, k = i - iy * nx;
         const real2* restrict row = s + iy * nfft1;
         const real2 a = row[f.pos1[k]], b = complexConj(row[f.pos1[k ? nfft1 - k : 0]]);
         const real2 re = a + b, im = complexMinusI(a - b);
         t[2 * iy * nx + k] = make_real2((real)0.5 * re.x, (real)0.5 * re.y);
         t[(2 * iy + 1) * nx + k] = make_real2((real)0.5 * im.x, (real)0.5 * im.y);
      }
      __syncthreads();
      blockFft<false>(t, f.ax2, tw2, nx, nx, 1);
      real2* restrict out = grid + iz * nx * nfft2;
      for (int i = threadIdx.x; i < nx * nfft2; i += blockDim.x)
         out[i] = t[i];
   }
}

// A thread takes two lines at a time. The number of lines is even.
__global__
void meshLine_cu1(MeshFft f, int nline, const real* restrict influence, real2* restrict grid)
{
   extern __shared__ real4 shared[];
   __shared__ real2 tw3[MESH_NMAX];
   real2* restrict s = (real2*)shared;
   meshTwiddle(f.ax3, tw3);
   constexpr int HALF = MESH_LINES / 2;
   const int n = f.ax3.n;
   const int first = blockIdx.x * MESH_LINES;
   const int nl = min(MESH_LINES, nline - first);
   real2* restrict factor = s + n * MESH_LINES;
   for (int i = threadIdx.x; i < n * HALF; i += blockDim.x) {
      const int iz = i / HALF, l = 2 * (i % HALF);
      const bool in = l < nl;
      const int at = iz * nline + first + (in ? l : 0);
      shared[i] = in ? *(const real4*)&grid[at] : make_real4(0, 0, 0, 0);
      factor[i] = *(const real2*)&influence[at];
   }
   __syncthreads();
   blockFft<false>(s, f.ax3, tw3, MESH_LINES, MESH_LINES, 1);
   for (int i = threadIdx.x; i < n * HALF; i += blockDim.x) {
      const real2 c = factor[i];
      const real4 v = shared[i];
      shared[i] = make_real4(c.x * v.x, c.x * v.y, c.y * v.z, c.y * v.w);
   }
   __syncthreads();
   blockFft<true>(s, f.ax3, tw3, MESH_LINES, MESH_LINES, 1);
   for (int i = threadIdx.x; i < n * HALF; i += blockDim.x) {
      const int iz = i / HALF, l = 2 * (i % HALF);
      if (l < nl)
         *(real4*)&grid[iz * nline + first + l] = shared[i];
   }
}

// The inverse of meshPlane_cu1. Leaves the potential where fftback() and fftbackOneSet() do.
template <int NSET>
__global__
__launch_bounds__(MESH_PLANE_BLOCK)
void meshBack_cu1(MeshFft f, real2* restrict grid)
{
   extern __shared__ real4 shared[];
   __shared__ real2 tw1[MESH_NMAX], tw2[MESH_NMAX];
   real2* restrict s = (real2*)shared;
   meshTwiddle(f.ax1, tw1);
   meshTwiddle(f.ax2, tw2);
   const int nfft1 = f.ax1.n, nfft2 = f.ax2.n;
   const int iz = blockIdx.x;
   if CONSTEXPR (NSET == 2) {
      real4* restrict plane = (real4*)(grid + iz * nfft1 * nfft2);
      for (int i = threadIdx.x; i < nfft1 * nfft2 / 2; i += blockDim.x)
         shared[i] = plane[i];
      __syncthreads();
      blockFft<true>(s, f.ax2, tw2, nfft1, nfft1, 1);
      blockFft<true>(s, f.ax1, tw1, 1, nfft2, nfft1);
      for (int i = threadIdx.x; i < nfft1 * nfft2 / 2; i += blockDim.x)
         plane[i] = shared[i];
   } else {
      const int nx = nfft1 / 2 + 1;
      real2* restrict t = s + nfft1 * (nfft2 / 2);
      real2* restrict plane = grid + iz * nx * nfft2;
      for (int i = threadIdx.x; i < nx * nfft2; i += blockDim.x)
         t[i] = plane[i];
      __syncthreads();
      blockFft<true>(t, f.ax2, tw2, nx, nx, 1);
      for (int i = threadIdx.x; i < nx * (nfft2 / 2); i += blockDim.x) {
         const int iy = i / nx, k = i - iy * nx;
         real2* restrict row = s + iy * nfft1;
         real2 a = t[2 * iy * nx + k], b = t[(2 * iy + 1) * nx + k];
         if (k == 0 or 2 * k == nfft1) // their own conjugates
            a.y = 0, b.y = 0;
         else
            row[f.pos1[nfft1 - k]] = make_real2(a.x + b.y, b.x - a.y);
         row[f.pos1[k]] = make_real2(a.x - b.y, a.y + b.x);
      }
      __syncthreads();
      blockFft<true>(s, f.ax1, tw1, 1, nfft2 / 2, nfft1);
      real* restrict out = (real*)plane;
      for (int i = threadIdx.x; i < nfft1 * nfft2; i += blockDim.x) {
         const int iy = i / nfft1, ix = i - iy * nfft1;
         out[iy * 2 * nx + ix] = ((const real*)s)[2 * (iy / 2 * nfft1 + ix) + iy % 2];
      }
   }
}

__global__
void meshOnes_cu1(int n, real2* restrict grid)
{
   for (int i = ITHREAD; i < n; i += STRIDE)
      grid[i] = make_real2(1, 0);
}

// The real parts of a spectrum, in the order of meshLine_cu1. freq has the frequencies of an axis in that order; that
// of x is null for the half spectrum.
__global__
void meshOrder_cu1(int nx, int nfft2, int nfft3, const int* restrict freq1, const int* restrict freq2,
   const int* restrict freq3, const real2* restrict grid, real* restrict influence)
{
   for (int i = ITHREAD; i < nx * nfft2 * nfft3; i += STRIDE) {
      const int i23 = i / nx, i3 = i23 / nfft2;
      const int i1 = i - i23 * nx, i2 = i23 - i3 * nfft2;
      influence[i] = grid[(freq1 ? freq1[i1] : i1) + nx * (freq2[i2] + nfft2 * freq3[i3])].x;
   }
}

namespace {
// What the kernels need of a PME unit besides its grid, made when it is first used.
struct MeshPlan
{
   bool made, supported;
   MeshFft f;
   int* freq[3];
   real* influence[2]; // for one and two sets
   BoxShape shape[2];  // of the box it is for
   real3 recip1[2], recip2[2], recip3[2];
};
std::vector<MeshPlan> mesh_plans; // by the number of the unit

// The fewest factors of m that blockFft() has a butterfly for, the largest first; false if there are none.
bool meshFactors(int m, std::vector<int>& factors)
{
   factors.clear();
   if (m == 1)
      return true;
   bool found = false;
   for (int r : {8, 6, 5, 4, 3, 2}) {
      std::vector<int> rest;
      if (m % r == 0 and meshFactors(m / r, rest) and (not found or rest.size() + 1 < factors.size())) {
         found = true;
         factors.assign(1, r);
         factors.insert(factors.end(), rest.begin(), rest.end());
      }
   }
   return found;
}

template <class T>
T* meshUpload(const std::vector<T>& v)
{
   T* p;
   darray::allocate(v.size(), &p);
   darray::copyin(g::q0, v.size(), p, v.data());
   waitFor(g::q0);
   return p;
}

// Sets up the transform of n points, the frequencies in the order that it leaves them, and, if pos is not null, the
// place of each frequency.
bool meshAxis(int n, BlockFftAxis& ax, int*& freq, int** pos)
{
   std::vector<int> factors;
   if (n > MESH_NMAX or n % 2 or not meshFactors(n, factors) or factors.size() > BlockFftAxis::MAXPASS)
      return false;
   ax.n = n;
   ax.npass = factors.size();
   std::copy(factors.begin(), factors.end(), ax.radix);

   // point r1 n/R1 + r2 n/(R1 R2) + ... has frequency r1 + R1 (r2 + R2 (r3 + ...
   std::vector<int> vfreq(n), vpos(n);
   for (int i = 0; i < n; ++i) {
      int len = n, rest = i, k = 0, weight = 1;
      for (int r : factors) {
         len /= r;
         k += rest / len * weight;
         rest %= len;
         weight *= r;
      }
      vfreq[i] = k;
      vpos[k] = i;
   }
   std::vector<real2> vtw(n);
   for (int k = 0; k < n; ++k)
      vtw[k] = make_real2(std::cos(2 * M_PI * k / n), -std::sin(2 * M_PI * k / n));
   freq = meshUpload(vfreq);
   if (pos)
      *pos = meshUpload(vpos);
   ax.tw = meshUpload(vtw);
   return true;
}

MeshPlan& meshPlan(PMEUnit u)
{
   MeshPlan& m = mesh_plans[(int)u];
   if (not m.made) {
      m.made = true;
      m.supported = meshAxis(u->nfft1, m.f.ax1, m.freq[0], &m.f.pos1)
         and meshAxis(u->nfft2, m.f.ax2, m.freq[1], nullptr) and meshAxis(u->nfft3, m.f.ax3, m.freq[2], nullptr);
   }
   return m;
}
}

static bool sameReal3(const real3& a, const real3& b)
{
   return a.x == b.x and a.y == b.y and a.z == b.z;
}

// The factors of pmeConv(), which a spectrum of ones takes from it. Uses the grid of the unit.
static void meshInfluence(PMEUnit u, MeshPlan& m, int nset)
{
   const int is = nset - 1;
   if (m.influence[is] and m.shape[is] == box_shape and sameReal3(m.recip1[is], recipa)
      and sameReal3(m.recip2[is], recipb) and sameReal3(m.recip3[is], recipc))
      return;
   const int nx = nset == 2 ? u->nfft1 : u->nfft1 / 2 + 1;
   const int ntot = nx * u->nfft2 * u->nfft3;
   if (not m.influence[is])
      darray::allocate(ntot, &m.influence[is]);
   m.shape[is] = box_shape;
   m.recip1[is] = recipa, m.recip2[is] = recipb, m.recip3[is] = recipc;
   real2* grid = reinterpret_cast<real2*>(u->qgrid);
   launch_k1s(g::s0, ntot, meshOnes_cu1, ntot, grid);
   if (nset == 2)
      pmeConv(u);
   else
      pmeConvOneSet(u);
   launch_k1s(g::s0, ntot, meshOrder_cu1, nx, u->nfft2, u->nfft3, nset == 2 ? m.freq[0] : nullptr, m.freq[1],
      m.freq[2], grid, m.influence[is]);
}

// Bytes of dynamic shared memory of the blocks.
static size_t meshPlaneSize(PMEUnit u, int nset)
{
   const int nfft1 = u->nfft1, nfft2 = u->nfft2;
   return sizeof(real2) * (nset == 2 ? nfft1 * nfft2 : nfft1 * (nfft2 / 2) + (nfft1 / 2 + 1) * nfft2);
}

static size_t meshLineSize(PMEUnit u)
{
   return (sizeof(real2) + sizeof(real)) * u->nfft3 * MESH_LINES;
}

bool meshSupported_cu(PMEUnit u, int nset)
{
   constexpr size_t twiddle = sizeof(real2) * MESH_NMAX;
   return meshPlan(u).supported and meshPlaneSize(u, nset) + 2 * twiddle <= MESH_SHARED_MAX
      and meshLineSize(u) + twiddle <= MESH_SHARED_MAX;
}

bool meshConvolve_cu(PMEUnit u, const Bricks& b, int nset, bool second)
{
   if (not meshSupported_cu(u, nset))
      return false;

   MeshPlan& m = meshPlan(u);
   // This overwrites the grid of the unit if it has to make the influence function. For a second pair it never does:
   // the first has just made it, and the grid holds the potential of the first.
   meshInfluence(u, m, nset);
   real2* grid = reinterpret_cast<real2*>(second ? b.grid2 : u->qgrid);
   const real* pad = second ? b.pad + (size_t)nset * b.param.npad * b.nblock : b.pad;
   const size_t plane = meshPlaneSize(u, nset), lines = meshLineSize(u);
   const int nline = (nset == 2 ? u->nfft1 : u->nfft1 / 2 + 1) * u->nfft2;
   const int np = MESH_PLANE_BLOCK * u->nfft3;
   const int nl = MESH_LINE_BLOCK * ((nline + MESH_LINES - 1) / MESH_LINES);
   auto ker1 = nset == 2 ? meshPlane_cu1<2> : meshPlane_cu1<1>;
   launch_k3s(g::s0, plane, MESH_PLANE_BLOCK, np, ker1, b.param, m.f, pad, grid);
   launch_k3s(g::s0, lines, MESH_LINE_BLOCK, nl, meshLine_cu1, m.f, nline, m.influence[nset - 1], grid);
   auto ker3 = nset == 2 ? meshBack_cu1<2> : meshBack_cu1<1>;
   launch_k3s(g::s0, plane, MESH_PLANE_BLOCK, np, ker3, m.f, grid);
   return true;
}

void meshData_cu(RcOp op)
{
   if (op & RcOp::DEALLOC) {
      for (MeshPlan& m : mesh_plans) {
         darray::deallocate(m.f.ax1.tw, m.f.ax2.tw, m.f.ax3.tw, m.f.pos1);
         darray::deallocate(m.freq[0], m.freq[1], m.freq[2], m.influence[0], m.influence[1]);
      }
      mesh_plans.clear();
   }

   if (op & RcOp::ALLOC)
      mesh_plans.assign(PMEUnit::size(), MeshPlan());
}
}
