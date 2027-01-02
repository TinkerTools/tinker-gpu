#include "ff/pmebrick.h"
#include "ff/amoeba/emplar.h"
#include "ff/atom.h"
#include "ff/box.h"
#include "ff/dlmda.h"
#include "ff/elec.h"
#include "ff/potent.h"
#include "seq/add.h"
#include "seq/prolate.h"
#include "tool/accasync.h"
#include "tool/darray.h"
#include <algorithm>
#include <cassert>
#include <type_traits>
#include <vector>

namespace tinker {
__constant__ Prolate prolate_dev;
__constant__ ProlateDisp prolate_disp_dev;
__constant__ MeshWindow mesh_window_dev;

// On the stream of the kernels: a synchronous copy goes to the default one and may return before it is done.
template <class T>
static void constantUpload(const T& symbol, const T& value)
{
   check_rt(cudaMemcpyToSymbolAsync(symbol, &value, sizeof(T), 0, cudaMemcpyHostToDevice, g::s0));
   check_rt(cudaStreamSynchronize(g::s0));
}

void prolateUpload_cu(const Prolate& p, const ProlateDisp& d, const MeshWindow& w)
{
   constantUpload(prolate_dev, p);
   constantUpload(prolate_disp_dev, d);
   constantUpload(mesh_window_dev, w);
}
}

namespace tinker {
// The brick of a site along one axis; pos is its position there in grid spacings.
__device__
inline int brickOfSite(const BrickAxis& ax, int bsorder, real xi, real yi, real zi, real& restrict pos)
{
   real w = xi * ax.recip.x + yi * ax.recip.y + zi * ax.recip.z;
   w = w + 0.5f - REAL_FLOOR(w + 0.5f);
   const real fr = ax.nfft * w;
   int igrid = REAL_FLOOR(fr);
   w = fr - igrid;
   igrid = igrid - bsorder + 1;
   igrid += (igrid < 0 ? ax.nfft : 0);
   const int ibrick = brick_of_grid(ax, igrid);
   igrid -= brick_start(ax, ibrick);
   pos = igrid + w;
   // rounding must not carry w to the next grid point
   if (pos >= igrid + 1)
      pos = igrid + (real)0.999999;
   return ibrick;
}

__global__
void brickAssign_cu1(int n, BrickParam p, const real* restrict x, const real* restrict y, const real* restrict z,
   int* restrict count, int2* restrict slot, BrickAtom* restrict temp)
{
   for (int i = ITHREAD; i < n; i += STRIDE) {
      const real xi = x[i];
      const real yi = y[i];
      const real zi = z[i];
      BrickAtom atom;
      const int ibrick1 = brickOfSite(p.ax1, p.bsorder, xi, yi, zi, atom.x);
      const int ibrick2 = brickOfSite(p.ax2, p.bsorder, xi, yi, zi, atom.y);
      const int ibrick3 = brickOfSite(p.ax3, p.bsorder, xi, yi, zi, atom.z);
      atom.i = i;
      // the blocks of a brick share its atoms evenly, and with them the atomics on the counters
      const int iblock = (ibrick1 + p.ax1.nbrick * (ibrick2 + p.ax2.nbrick * ibrick3)) * p.nshare + i % p.nshare;
      temp[i] = atom;
      slot[i] = make_int2(iblock, atomicAdd(&count[iblock], 1));
   }
}

// Threads of the one block of brickScan_cu1.
constexpr int BRICK_SCAN = 512;

// The first atom of each block. Also clears count for the next assignment.
__global__
void brickScan_cu1(int nblock, int* restrict count, int* restrict offset)
{
   __shared__ int sum[2][BRICK_SCAN];
   const int ithread = threadIdx.x;
   const int nchunk = (nblock + BRICK_SCAN - 1) / BRICK_SCAN;
   const int start = min(ithread * nchunk, nblock);
   const int stop = min(start + nchunk, nblock);
   int total = 0;
   for (int i = start; i < stop; ++i)
      total += count[i];
   sum[0][ithread] = total;
   __syncthreads();

   int in = 0;
   for (int d = 1; d < BRICK_SCAN; d *= 2) {
      sum[1 - in][ithread] = sum[in][ithread] + (ithread >= d ? sum[in][ithread - d] : 0);
      in = 1 - in;
      __syncthreads();
   }

   int next = sum[in][ithread] - total;
   if (ithread == 0)
      offset[nblock] = sum[in][BRICK_SCAN - 1];
   for (int i = start; i < stop; ++i) {
      const int c = count[i];
      offset[i] = next;
      next += c;
      count[i] = 0;
   }
}

__global__
void brickSort_cu1(int n, const int* restrict offset, const int2* restrict slot, const BrickAtom* restrict temp,
   BrickAtom* restrict atoms)
{
   for (int i = ITHREAD; i < n; i += STRIDE)
      atoms[offset[slot[i].x] + slot[i].y] = temp[i];
}

// T: MPOLE spreads the multipoles fmp in ptr1, and in ptr2 for the second set; UIND the Cartesian dipoles in ptr1, and
// in ptr2 for the second set, or those of four sets one after the other in ptr1, of which 0 and 1 go to the first half
// of pad and 2 and 3 to the second; PCHG the charges, or the coefficients of dispersion, in ptr1, of the atoms for
// which doffset is grid0 or of all if it is null. stride and order are those of uindConvolve_cu(), for UIND only.
//
// The bsorder warps of a block share a brick. Each has the points of one class of x modulo bsorder, and goes over all
// atoms, which were staged with their window in the order of the walk (BrickWalk).
template <class WIN, class T, int NSET>
__global__
void brickSpread_cu1(BrickParam p, const int* restrict offset, const BrickAtom* restrict atoms,
   const real* restrict ptr1, const real* restrict ptr2, int stride, const int* restrict order,
   const int* restrict doffset, int grid0, real* restrict pad)
{
   constexpr int bsorder = WIN::bsorder;
   using Walk = BrickWalk<bsorder>;
   using point_t = typename std::conditional<NSET == 4, real4,
      typename std::conditional<NSET == 2, real2, real>::type>::type; // a point of the brick
   constexpr bool IS_MPOLE = eq<T, MPOLE>();
   constexpr bool IS_UIND = eq<T, UIND>();
   constexpr bool IS_PCHG = eq<T, PCHG>();
   constexpr int LEVEL = IS_MPOLE ? 3 : (IS_UIND ? 2 : 1);
   constexpr int L1 = LEVEL > 1 ? 1 : 0; // the first and second derivatives, where there are any
   constexpr int L2 = LEVEL - 1;
   constexpr int NTERM = IS_MPOLE ? 10 * NSET : (IS_UIND ? 3 * NSET : 1); // moments of an atom

   // The atoms staged at a time, up to three warps of them, by what the brick leaves of the 48 KB of shared memory.
   constexpr int NLANE = Walk::NLANE;
   constexpr int BRICK_BYTES = Walk::LDX * Walk::NWIDE * bsorder * sizeof(point_t);
   constexpr int ROOM = 48 * 1024 - 64 - BRICK_BYTES;
   constexpr int WARP_BYTES = NLANE
      * (3 * bsorder * sizeof(real2) + (IS_MPOLE ? 3 * bsorder * sizeof(real) : 0) + (NTERM + 1) / 2 * sizeof(real2)
         + 4 * bsorder + 4);
   constexpr int NSTAGE = ROOM >= 3 * WARP_BYTES
      ? 3 * NLANE
      : (ROOM >= 2 * WARP_BYTES ? 2 * NLANE : (ROOM >= WARP_BYTES ? NLANE : NLANE / 2));
   constexpr int NORDER2 = IS_MPOLE ? bsorder : 1;
   constexpr int NSTAGE2 = IS_MPOLE ? NSTAGE : 1;
   extern __shared__ real4 dynshared[];
   // the window and its derivative, by class of x, and by step of the walk in y and z
   __shared__ real2 stheta[3][bsorder][NSTAGE];
   // the second derivative
   __shared__ real sd2theta[3][NORDER2][NSTAGE2];
   __shared__ real2 smoment[NTERM / 2 + NTERM % 2][NSTAGE];
   __shared__ int srow[bsorder][NSTAGE]; // where the rows are, in y and z
   __shared__ int sigrid1[NSTAGE];
   // a launch that asks for more does not run, and only a debug build reports it
   static_assert(sizeof(stheta) + sizeof(sd2theta) + sizeof(smoment) + sizeof(srow) + sizeof(sigrid1)
            + BRICK_BYTES <= 48 * 1024,
      "A brick does not fit in shared memory.");

   point_t* restrict brick = (point_t*)dynshared;
   const int ithread = threadIdx.x;
   const int ilane = ithread % WARP_SIZE;
   const int iwarp = ithread / WARP_SIZE;
   const int npad1 = p.ax1.npad;
   const int npad2 = p.ax2.npad;
   for (int i = ithread; i < Walk::LDX * npad1; i += bsorder * WARP_SIZE)
      brick[i] = point_t();
   // without atoms, the loop below has no barrier before the copy to pad
   __syncthreads();

   const int iend = offset[blockIdx.x + 1];
   for (int istart = offset[blockIdx.x]; istart < iend; istart += NSTAGE) {
      const int nstage = min(NSTAGE, iend - istart);

      // stage one atom per thread
      if (ithread < nstage) {
         const BrickAtom atom = atoms[istart + ithread];
         if CONSTEXPR (IS_MPOLE) {
            #pragma unroll
            for (int m = 0; m < NTERM; m += 2) {
               const real* restrict fmp = (m < 10 ? ptr1 : ptr2) + 10 * atom.i + m % 10;
               smoment[m / 2][ithread] = make_real2(fmp[0], fmp[1]);
            }
         } else if CONSTEXPR (IS_UIND) {
            // the fractional dipoles of the first set, then of the others
            real fuind[3 * NSET + 1] = {0};
            #pragma unroll
            for (int iset = 0; iset < NSET; ++iset) {
               const real* restrict cind = NSET == 4 ? ptr1 + 3 * iset : (iset ? ptr2 : ptr1);
               const int at = stride * (order ? order[atom.i] : atom.i);
               const real ux = cind[at], uy = cind[at + 1], uz = cind[at + 2];
               fuind[3 * iset] = p.ax1.nfft * (p.ax1.recip.x * ux + p.ax1.recip.y * uy + p.ax1.recip.z * uz);
               fuind[3 * iset + 1] = p.ax2.nfft * (p.ax2.recip.x * ux + p.ax2.recip.y * uy + p.ax2.recip.z * uz);
               fuind[3 * iset + 2] = p.ax3.nfft * (p.ax3.recip.x * ux + p.ax3.recip.y * uy + p.ax3.recip.z * uz);
            }
            #pragma unroll
            for (int m = 0; m < NTERM; m += 2)
               smoment[m / 2][ithread] = make_real2(fuind[m], fuind[m + 1]);
         } else {
            real chgi = ptr1[atom.i];
            if (doffset and doffset[atom.i] != grid0)
               chgi = 0;
            smoment[0][ithread] = make_real2(chgi, 0);
         }

         const int igrid1 = (int)atom.x;
         const int igrid2 = (int)atom.y;
         const int igrid3 = (int)atom.z;
         const int iatom = ithread % NLANE;
         const int first2 = Walk::first(iatom % bsorder, igrid2);
         const int first3 = Walk::first(iatom / bsorder % bsorder, igrid3);
         sigrid1[ithread] = igrid1;
         #pragma unroll
         for (int a = 0; a < 3; ++a) {
            const real w = a == 0 ? atom.x - igrid1 : (a == 1 ? atom.y - igrid2 : atom.z - igrid3);
            const int first = a == 0 ? Walk::first(0, igrid1) : (a == 1 ? first2 : first3);
            real thetai[LEVEL][bsorder];
            brick_theta<LEVEL, WIN>(w, thetai);
            #pragma unroll
            for (int k = 0; k < bsorder; ++k) {
               const int j = k - first + (k < first ? bsorder : 0);
               stheta[a][j][ithread] = make_real2(thetai[0][k], thetai[L1][k]);
               if CONSTEXPR (IS_MPOLE)
                  sd2theta[a][IS_MPOLE ? j : 0][IS_MPOLE ? ithread : 0] = thetai[L2][k];
            }
         }
         #pragma unroll
         for (int k = 0; k < bsorder; ++k) {
            const int k2 = k + first2;
            const int k3 = k + first3;
            srow[k][ithread] = Walk::rowY(igrid2 + k2 - (k2 >= bsorder ? bsorder : 0))
               | Walk::rowZ(igrid3 + k3 - (k3 >= bsorder ? bsorder : 0)) << 16;
         }
      }
      __syncthreads();

      // spread them, a warp of atoms at a time
      for (int jstart = 0; jstart < nstage; jstart += NLANE) {
         const int nwalk = min(NLANE, nstage - jstart);
         const int slot = Walk::slot(ilane);
         const bool walks = slot >= 0 and slot < nwalk;
         // few atoms have a charge in the grid of a ligand, or of the lambda derivatives
         if CONSTEXPR (IS_PCHG)
            if (not __any_sync(ALL_LANES, walks and smoment[0][jstart + slot].x != 0))
               continue;
         if (walks) {
            const unsigned lanes
               = ((1u << min(nwalk, Walk::NHALF)) - 1) | ((1u << max(nwalk - Walk::NHALF, 0)) - 1) << 16;
            const int ia = jstart + slot;
            const int igrid1 = sigrid1[ia];
            const int ix = Walk::first(iwarp, igrid1);
            real t[LEVEL], u[LEVEL][bsorder], f[NTERM];
            int ybase[bsorder], zbase[bsorder];
            const real2 theta1 = stheta[0][iwarp][ia];
            t[0] = theta1.x;
            t[L1] = L1 ? theta1.y : theta1.x;
            if CONSTEXPR (IS_MPOLE)
               t[L2] = sd2theta[0][IS_MPOLE ? iwarp : 0][IS_MPOLE ? ia : 0];
            #pragma unroll
            for (int k = 0; k < bsorder; ++k) {
               const real2 theta2 = stheta[1][k][ia];
               u[0][k] = theta2.x;
               u[L1][k] = L1 ? theta2.y : theta2.x;
               if CONSTEXPR (IS_MPOLE)
                  u[L2][k] = sd2theta[1][IS_MPOLE ? k : 0][IS_MPOLE ? ia : 0];
            }
            #pragma unroll
            for (int m = 0; m < NTERM; m += 2) {
               const real2 moment = smoment[m / 2][ia];
               f[m] = moment.x;
               if (m + 1 < NTERM)
                  f[m + 1 < NTERM ? m + 1 : 0] = moment.y;
            }
            #pragma unroll
            for (int k = 0; k < bsorder; ++k) {
               const int row = srow[k][ia];
               ybase[k] = row & 0xffff;
               zbase[k] = row >> 16;
            }

            point_t* restrict column = brick + Walk::LDX * (igrid1 + ix);
            #pragma unroll
            for (int iz = 0; iz < bsorder; ++iz) {
               // the row at iy takes term0 * u0 + term1 * u1 (+ term2 * u2)
               const real2 theta3 = stheta[2][iz][ia];
               const real v0 = theta3.x;
               const real v1 = theta3.y;
               real term0[NSET], term1[NSET], term2[NSET] = {0};
               if CONSTEXPR (IS_MPOLE) {
                  constexpr int X = IS_MPOLE ? MPL_PME_X : 0;
                  constexpr int Y = IS_MPOLE ? MPL_PME_Y : 0;
                  constexpr int Z = IS_MPOLE ? MPL_PME_Z : 0;
                  constexpr int XX = IS_MPOLE ? MPL_PME_XX : 0;
                  constexpr int YY = IS_MPOLE ? MPL_PME_YY : 0;
                  constexpr int ZZ = IS_MPOLE ? MPL_PME_ZZ : 0;
                  constexpr int XY = IS_MPOLE ? MPL_PME_XY : 0;
                  constexpr int XZ = IS_MPOLE ? MPL_PME_XZ : 0;
                  constexpr int YZ = IS_MPOLE ? MPL_PME_YZ : 0;
                  const real v2 = sd2theta[2][IS_MPOLE ? iz : 0][IS_MPOLE ? ia : 0];
                  #pragma unroll
                  for (int iset = 0; iset < NSET; ++iset) {
                     const real* m = f + (IS_MPOLE ? 10 * iset : 0);
                     term0[iset] = v0 * (m[0] * t[0] + m[X] * t[L1] + m[XX] * t[L2])
                        + v1 * (m[Z] * t[0] + m[XZ] * t[L1]) + v2 * m[ZZ] * t[0];
                     term1[iset] = v0 * (m[Y] * t[0] + m[XY] * t[L1]) + v1 * m[YZ] * t[0];
                     term2[iset] = v0 * m[YY] * t[0];
                  }
               } else if CONSTEXPR (IS_UIND) {
                  constexpr int Y = IS_UIND ? 1 : 0;
                  constexpr int Z = IS_UIND ? 2 : 0;
                  #pragma unroll
                  for (int iset = 0; iset < NSET; ++iset) {
                     term0[iset] = v0 * (f[3 * iset] * t[L1]) + v1 * (f[3 * iset + Z] * t[0]);
                     term1[iset] = v0 * (f[3 * iset + Y] * t[0]);
                  }
               } else {
                  term0[0] = v0 * f[0] * t[0];
                  term1[0] = 0;
               }
               point_t* restrict row = column + zbase[iz];
               #pragma unroll
               for (int iy = 0; iy < bsorder; ++iy) {
                  if CONSTEXPR (NSET == 4) {
                     real4 q = ((real4*)row)[ybase[iy]];
                     q.x += term0[0] * u[0][iy] + term1[0] * u[L1][iy];
                     q.y += term0[1 % NSET] * u[0][iy] + term1[1 % NSET] * u[L1][iy];
                     q.z += term0[2 % NSET] * u[0][iy] + term1[2 % NSET] * u[L1][iy];
                     q.w += term0[NSET - 1] * u[0][iy] + term1[NSET - 1] * u[L1][iy];
                     ((real4*)row)[ybase[iy]] = q;
                  } else if CONSTEXPR (NSET == 2) {
                     real2 q = ((real2*)row)[ybase[iy]];
                     q.x += term0[0] * u[0][iy] + term1[0] * u[L1][iy];
                     q.y += term0[NSET - 1] * u[0][iy] + term1[NSET - 1] * u[L1][iy];
                     if CONSTEXPR (IS_MPOLE) {
                        q.x += term2[0] * u[L2][iy];
                        q.y += term2[NSET - 1] * u[L2][iy];
                     }
                     ((real2*)row)[ybase[iy]] = q;
                  } else {
                     real q = ((real*)row)[ybase[iy]];
                     q += term0[0] * u[0][iy];
                     if CONSTEXPR (IS_MPOLE or IS_UIND)
                        q += term1[0] * u[L1][iy];
                     if CONSTEXPR (IS_MPOLE)
                        q += term2[0] * u[L2][iy];
                     ((real*)row)[ybase[iy]] = q;
                  }
                  // the next step may load what another lane has just stored
                  __syncwarp(lanes);
               }
            }
         }
      }
      __syncthreads();
   }

   using out_t = typename std::conditional<NSET == 1, real, real2>::type;
   out_t* restrict out = (out_t*)pad + blockIdx.x * (size_t)p.npad;
   out_t* restrict out2 = out + gridDim.x * (size_t)p.npad; // of the second pair
   const float inv1 = 1.0f / npad1;
   const float inv2 = 1.0f / npad2;
   for (int i = ithread; i < p.npad; i += bsorder * WARP_SIZE) {
      const int i23 = brick_divide(i, inv1);
      const int iz = brick_divide(i23, inv2);
      const int ix = i - i23 * npad1;
      const int iy = i23 - iz * npad2;
      const point_t q = brick[Walk::index(ix, iy, iz)];
      out[i] = *(const out_t*)&q;
      if CONSTEXPR (NSET == 4)
         out2[i] = ((const out_t*)&q)[NSET == 4 ? 1 : 0];
   }
}

// REAL: qgrid is the real input of an in-place real-to-complex FFT.
// second: pad has the second set alone, and qgrid the first one.
template <int NSET, bool REAL>
__global__
void brickSum_cu1(BrickParam p, const real* restrict pad, real* restrict qgrid, bool second)
{
   const int nfft1 = p.ax1.nfft;
   const int nfft2 = p.ax2.nfft;
   const int nfft3 = p.ax3.nfft;
   const int ntot = nfft1 * nfft2 * nfft3;
   const int ldx = 2 * (nfft1 / 2 + 1);
   for (int i = ITHREAD; i < ntot; i += STRIDE) {
      const int i23 = i / nfft1;
      const int igrid1 = i - i23 * nfft1;
      const int igrid3 = i23 / nfft2;
      const int igrid2 = i23 - igrid3 * nfft2;
      real sum[NSET];
      brick_point<NSET>(p, pad, igrid1, igrid2, igrid3, sum);
      if CONSTEXPR (REAL) {
         qgrid[igrid1 + ldx * i23] = sum[0];
      } else if (second) {
         qgrid[2 * i + 1] = sum[0];
      } else {
         qgrid[2 * i] = sum[0];
         qgrid[2 * i + 1] = NSET > 1 ? sum[NSET - 1] : 0;
      }
   }
}
}

namespace tinker {
template <class WIN, bool REAL>
__global__
void fphiMpole_cu1(BrickParam p, const int* restrict offset, const BrickAtom* restrict atoms,
   const real* restrict qgrid, real (*restrict fphi)[20])
{
   extern __shared__ real brick[];
   brick_load<WIN, 1, REAL>(p, qgrid, brick);
   const int iend = offset[blockIdx.x + 1];
   for (int ia = brick_first<WIN::bsorder>(offset); ia < iend; ia += brick_stride<WIN::bsorder>()) {
      const int i = atoms[ia].i;
      real tuv[1][20];
      brick_fphi<WIN>(atoms[ia], brick, tuv);
      #pragma unroll
      for (int m = 0; m < 20; ++m)
         fphi[i][m] = tuv[0][m];
   }
}

// The potentials of the two sets, and all derivatives of their sum. That of one set alone (REAL) is twice its own. If
// the sets come one by one, the second adds its part to the sum.
template <class WIN, int NSET, bool REAL>
__global__
void fphiUind_cu1(BrickParam p, const int* restrict offset, const BrickAtom* restrict atoms,
   const real* restrict qgrid, real (*restrict fdip_phi1)[10], real (*restrict fdip_phi2)[10],
   real (*restrict fdip_sum_phi)[20], bool second)
{
   extern __shared__ real brick[];
   brick_load<WIN, NSET, REAL>(p, qgrid, brick);
   const int iend = offset[blockIdx.x + 1];
   for (int ia = brick_first<WIN::bsorder>(offset); ia < iend; ia += brick_stride<WIN::bsorder>()) {
      const int i = atoms[ia].i;
      real tuv[NSET][20];
      brick_fphi<WIN>(atoms[ia], brick, tuv);
      #pragma unroll
      for (int m = 0; m < 10; ++m) {
         fdip_phi1[i][m] = m ? tuv[0][m] : 0;
         if CONSTEXPR (NSET == 2)
            fdip_phi2[i][m] = m ? tuv[NSET - 1][m] : 0;
      }
      #pragma unroll
      for (int m = 0; m < 20; ++m)
         if CONSTEXPR (NSET == 2 or REAL)
            fdip_sum_phi[i][m] = tuv[0][m] + tuv[NSET - 1][m];
         else
            fdip_sum_phi[i][m] = tuv[0][m] + (second ? fdip_sum_phi[i][m] : 0);
   }
}

// The reciprocal space and self fields of the induced dipoles; sets the fields.
template <class WIN, int NSET, bool REAL>
__global__
void ufieldEwaldFphi_cu1(BrickParam p, const int* restrict offset, const BrickAtom* restrict atoms,
   const real* restrict qgrid, real term, const real (*restrict uind)[3], const real (*restrict uinp)[3],
   real (*restrict field)[3], real (*restrict fieldp)[3])
{
   extern __shared__ real brick[];
   brick_load<WIN, NSET, REAL>(p, qgrid, brick);
   const int iend = offset[blockIdx.x + 1];
   for (int ia = brick_first<WIN::bsorder>(offset); ia < iend; ia += brick_stride<WIN::bsorder>()) {
      const int i = atoms[ia].i;
      real tuv[NSET][4];
      brick_fphi<WIN>(atoms[ia], brick, tuv);
      #pragma unroll
      for (int iset = 0; iset < NSET; ++iset) {
         const real3 grad = brick_cartesian(p, tuv[iset]);
         const real(*restrict u)[3] = iset ? uinp : uind;
         real(*restrict f)[3] = iset ? fieldp : field;
         f[i][0] = term * u[i][0] - grad.x;
         f[i][1] = term * u[i][1] - grad.y;
         f[i][2] = term * u[i][2] - grad.z;
      }
   }
}
}

namespace tinker {
static std::vector<Bricks> brick_sets;

// With more atoms than twice this in a brick, blocks share them.
constexpr int BRICK_ATOMS = 80;

static Bricks* brickFind(PMEUnit u, bool charge)
{
   for (Bricks& b : brick_sets) {
      const BrickParam& p = b.param;
      if (p.ax1.nfft == u->nfft1 and p.ax2.nfft == u->nfft2 and p.ax3.nfft == u->nfft3 and p.bsorder == u->bsorder
         and b.charge == charge)
         return &b;
   }
   return nullptr;
}

static BrickAxis brickAxis(int nfft, int bsorder)
{
   assert(meshFits(nfft, bsorder)); // pmeCheckGrid()
   BrickAxis ax;
   ax.nfft = nfft;
   ax.nbrick = (nfft + bsorder) / (bsorder + 1);
   ax.npad = (nfft + ax.nbrick - 1) / ax.nbrick + bsorder - 1;
   return ax;
}

// The units of one grid size and window order share the bricks; nset is the most reals a point that they spread: one,
// two, or four for two grids.
static void brickAlloc(PMEUnit u, bool charge, int nset)
{
   if (not u.valid() or brickFind(u, charge))
      return;
   Bricks b;
   BrickParam& p = b.param;
   p.bsorder = u->bsorder;
   p.ax1 = brickAxis(u->nfft1, u->bsorder);
   p.ax2 = brickAxis(u->nfft2, u->bsorder);
   p.ax3 = brickAxis(u->nfft3, u->bsorder);
   p.npad = p.ax1.npad * p.ax2.npad * p.ax3.npad;
   const int nbrick = p.ax1.nbrick * p.ax2.nbrick * p.ax3.nbrick;
   p.nshare = std::max(1, std::min(8, n / (BRICK_ATOMS * nbrick)));
   b.charge = charge;
   b.nblock = nbrick * p.nshare;
   darray::allocate(b.nblock, &b.count);
   darray::allocate(b.nblock + 1, &b.offset);
   darray::allocate(n, &b.slot, &b.temp, &b.atoms);
   b.nset = nset;
   darray::allocate((size_t)nset * p.npad * b.nblock, &b.pad);
   b.grid2 = nullptr;
   if (nset == 4)
      darray::allocate((size_t)2 * u->nfft1 * u->nfft2 * u->nfft3, &b.grid2);
   brick_sets.push_back(b);
}

// The most sets of induced dipoles that are spread at once: those of both end states of dual topology, which
// meshConvolve_cu() takes two at a time, or else those of one.
static int brickUindSets()
{
   int nset = 2;
   if (use_emdt and emplarMayFuse() and ppme_unit.valid() and meshSupported_cu(ppme_unit, 2))
      brickWindow<5>(ppme_unit, [&](auto win) { nset = BrickSets<decltype(win)>::FOUR ? 4 : 2; });
   return nset;
}

void meshData_cu(RcOp);
void brickData_cu(RcOp op)
{
   meshData_cu(op);
   if (op & RcOp::DEALLOC) {
      for (Bricks& b : brick_sets)
         darray::deallocate(b.count, b.offset, b.slot, b.temp, b.atoms, b.pad, b.grid2);
      brick_sets.clear();
   }

   if (op & RcOp::ALLOC) {
      brickAlloc(ppme_unit, false, brickUindSets()); // first, since it has the most reals a point
      if (use(Potent::CHARGE))
         brickAlloc(epme_unit, true, 1);
      if (use(Potent::MPOLE))
         brickAlloc(epme_unit, false, 1);
      brickAlloc(dpme_unit, false, 1);
   }

   if (op & RcOp::INIT) {
      for (Bricks& b : brick_sets) {
         darray::zero(g::q0, b.nblock, b.count);
         b.epoch = xyz_epoch - 1;
      }
   }
}

const Bricks& bricksOfGrid(PMEUnit u, cudaStream_t stream, bool charge)
{
   Bricks* found = brickFind(u, charge);
   if (found == nullptr)
      TINKER_THROW("No bricks were set up for this PME grid.");
   Bricks& b = *found;
   BrickParam& p = b.param;
   if (b.epoch != xyz_epoch) { // the box is part of the epoch
      b.epoch = xyz_epoch;
      p.ax1.recip = recipa;
      p.ax2.recip = recipb;
      p.ax3.recip = recipc;
      launch_k1s(stream, n, brickAssign_cu1, n, p, x, y, z, b.count, b.slot, b.temp);
      launch_k2s(stream, BRICK_SCAN, BRICK_SCAN, brickScan_cu1, b.nblock, b.count, b.offset);
      launch_k1s(stream, n, brickSort_cu1, n, b.offset, b.slot, b.temp, b.atoms);
   }
   return b;
}
}

namespace tinker {
// From the atoms to the padded bricks.
template <class WIN, class T, int NSET>
static void brickPads(cudaStream_t stream, const Bricks& b, const real* ptr1, const real* ptr2, int stride,
   const int* order, const int* doffset, int grid0)
{
   constexpr int bsorder = WIN::bsorder;
   constexpr int BLOCK = bsorder * WARP_SIZE;
   auto ker = brickSpread_cu1<WIN, T, NSET>;
   launch_k3s(stream, brickSharedSize<bsorder>(b.param, NSET), BLOCK, BLOCK * b.nblock, ker, //
      b.param, b.offset, b.atoms, ptr1, ptr2, stride, order, doffset, grid0, b.pad);
}

// From the padded bricks to the grid.
template <int NSET, bool REAL>
static void brickSum(cudaStream_t stream, const Bricks& b, real* qgrid, bool second = false)
{
   const BrickParam& p = b.param;
   launch_k1s(stream, p.ax1.nfft * p.ax2.nfft * p.ax3.nfft, brickSum_cu1<NSET, REAL>, p, b.pad, qgrid, second);
}

void gridPchgOneSet_cu(PMEUnit u, real* pchg, real* grid)
{
   auto stream = use_pme_stream ? g::spme : g::s0;
   const Bricks& b = bricksOfGrid(u, stream, true);
   brickWindow<4>(u, [&](auto win) {
      using WIN = decltype(win);
      brickPads<WIN, PCHG, 1>(stream, b, pchg, nullptr, 0, nullptr, nullptr, 0);
   });
   brickSum<1, true>(stream, b, grid ? grid : u->qgrid);
}

void gridDispSlots_cu(PMEUnit u, real* csix, const int* offset, int nslot, int stride, real* grids)
{
   const Bricks& b = bricksOfGrid(u, g::s0);
   brickSpline<4>(u, [&](auto win) {
      using WIN = decltype(win);
      for (int s = 0; s < nslot; ++s) {
         brickPads<WIN, PCHG, 1>(g::s0, b, csix, nullptr, 0, nullptr, offset, s * stride);
         brickSum<1, true>(g::s0, b, grids + s * stride);
      }
   });
}

void gridMpole_cu(PMEUnit u, real (*fmp)[10])
{
   const Bricks& b = bricksOfGrid(u, g::s0);
   brickWindow<5>(u, [&](auto win) {
      using WIN = decltype(win);
      brickPads<WIN, MPOLE, 1>(g::s0, b, (const real*)fmp, nullptr, 0, nullptr, nullptr, 0);
   });
   brickSum<1, false>(g::s0, b, u->qgrid);
}

// From the dipoles to the grid. With convolve, on to the potential if meshConvolve_cu() can do that; returns whether it
// has.
static bool uindGrid(PMEUnit u, const real* cind, const real* cinp, int stride, const int* order, bool convolve)
{
   const Bricks& b = bricksOfGrid(u, g::s0);
   bool convolved = false;
   brickWindow<5>(u, [&](auto win) {
      using WIN = decltype(win);
      constexpr int NSET = BrickSets<WIN>::NSET;
      if (cinp == nullptr) {
         brickPads<WIN, UIND, 1>(g::s0, b, cind, nullptr, stride, order, nullptr, 0);
         convolved = convolve and meshConvolve_cu(u, b, 1);
         if (not convolved)
            brickSum<1, true>(g::s0, b, u->qgrid);
         return;
      }
      brickPads<WIN, UIND, NSET>(g::s0, b, cind, cinp, stride, order, nullptr, 0);
      convolved = convolve and NSET == 2 and meshConvolve_cu(u, b, 2);
      if (not convolved)
         brickSum<NSET, false>(g::s0, b, u->qgrid);
      if (NSET == 1) {
         brickPads<WIN, UIND, NSET>(g::s0, b, cinp, nullptr, stride, order, nullptr, 0);
         brickSum<NSET, false>(g::s0, b, u->qgrid, true);
      }
   });
   return convolved;
}

void gridCuind_cu(PMEUnit u, const real (*cind)[3], const real (*cinp)[3])
{
   uindGrid(u, (const real*)cind, (const real*)cinp, 3, nullptr, false);
}

void uindConvolve_cu(PMEUnit u, const real* cind, const real* cinp, int stride, const int* order)
{
   if (not uindGrid(u, cind, cinp, stride, order, true))
      pmeConvolveFft(u, cinp ? 2 : 1);
}

bool uindConvolve2_cu(PMEUnit u, const real* cind, const int* order)
{
   const Bricks& b = bricksOfGrid(u, g::s0);
   if (b.nset != 4)
      return false;
   brickWindow<5>(u, [&](auto win) {
      using WIN = decltype(win);
      constexpr int NSET = BrickSets<WIN>::FOUR ? 4 : 1; // the kernel with four is not compiled for other windows
      brickPads<WIN, UIND, NSET>(g::s0, b, cind, nullptr, 3 * NSET, order, nullptr, 0);
   });
   return meshConvolve_cu(u, b, 2) and meshConvolve_cu(u, b, 2, true);
}

void uindPotential_cu(PMEUnit u, const real (*cind)[3], const real (*cinp)[3])
{
   uindConvolve_cu(u, (const real*)cind, (const real*)cinp, 3, nullptr);
}

void mpolePotential_cu(PMEUnit u, real (*fmp)[10], real (*fphi)[20])
{
   const Bricks& b = bricksOfGrid(u, g::s0);
   brickWindow<5>(u, [&](auto win) {
      using WIN = decltype(win);
      brickPads<WIN, MPOLE, 1>(g::s0, b, (const real*)fmp, nullptr, 0, nullptr, nullptr, 0);
      if (not meshConvolve_cu(u, b, 1)) {
         brickSum<1, true>(g::s0, b, u->qgrid);
         pmeConvolveFft(u, 1);
      }
      launchBrickGather<WIN::bsorder>(g::s0, b, 1, u->qgrid, fphiMpole_cu1<WIN, true>, fphi);
   });
}

// mpolePotential_cu() of two sets with one pass over the grid, if a brick has room for both and meshConvolve_cu() can
// do it. At the atoms, a kernel for both is no faster.
void mpolePotential2_cu(PMEUnit u, const real (*fmp1)[10], const real (*fmp2)[10], real (*fphi1)[20], real (*fphi2)[20],
   bool& done)
{
   done = false;
   if (not meshSupported_cu(u, 2))
      return;
   const Bricks& b = bricksOfGrid(u, g::s0);
   brickWindow<5>(u, [&](auto win) {
      using WIN = decltype(win);
      constexpr int NSET = BrickSets<WIN>::NSET;
      if (NSET != 2)
         return;
      brickPads<WIN, MPOLE, NSET>(g::s0, b, (const real*)fmp1, (const real*)fmp2, 0, nullptr, nullptr, 0);
      meshConvolve_cu(u, b, 2);
      launchBrickGather<WIN::bsorder>(g::s0, b, 1, u->qgrid, fphiMpole_cu1<WIN, false>, fphi1);
      launchBrickGather<WIN::bsorder>(g::s0, b, 1, u->qgrid + 1, fphiMpole_cu1<WIN, false>, fphi2);
      done = true;
   });
}

void fphiMpole_cu(PMEUnit u, real (*fphi)[20])
{
   const Bricks& b = bricksOfGrid(u, g::s0);
   brickWindow<5>(u, [&](auto win) {
      using WIN = decltype(win);
      launchBrickGather<WIN::bsorder>(g::s0, b, 1, u->qgrid, fphiMpole_cu1<WIN, false>, fphi);
   });
}

void fphiUind_cu(PMEUnit u, real (*fdip_phi1)[10], real (*fdip_phi2)[10], real (*fdip_sum_phi)[20])
{
   const Bricks& b = bricksOfGrid(u, g::s0);
   const real* qgrid = u->qgrid;
   brickWindow<5>(u, [&](auto win) {
      using WIN = decltype(win);
      constexpr int bsorder = WIN::bsorder;
      constexpr int NSET = BrickSets<WIN>::NSET;
      if (fdip_phi2) {
         auto ker = fphiUind_cu1<WIN, NSET, false>;
         launchBrickGather<bsorder>(g::s0, b, NSET, qgrid, ker, fdip_phi1, fdip_phi2, fdip_sum_phi, false);
         if (NSET == 1)
            launchBrickGather<bsorder>(g::s0, b, NSET, qgrid + 1, ker, fdip_phi2, nullptr, fdip_sum_phi, true);
      } else {
         auto ker = fphiUind_cu1<WIN, 1, true>;
         launchBrickGather<bsorder>(g::s0, b, 1, qgrid, ker, fdip_phi1, nullptr, fdip_sum_phi, false);
      }
   });
}

void ufieldEwaldFphi_cu(PMEUnit u, const real (*uind)[3], const real (*uinp)[3], real (*field)[3], real (*fieldp)[3])
{
   const real term = ewaldSelf(u->aewald).s1;
   const Bricks& b = bricksOfGrid(u, g::s0);
   const real* qgrid = u->qgrid;
   brickWindow<5>(u, [&](auto win) {
      using WIN = decltype(win);
      constexpr int bsorder = WIN::bsorder;
      constexpr int NSET = BrickSets<WIN>::NSET;
      if (uinp) {
         auto ker = ufieldEwaldFphi_cu1<WIN, NSET, false>;
         launchBrickGather<bsorder>(g::s0, b, NSET, qgrid, ker, term, uind, uinp, field, fieldp);
         if (NSET == 1)
            launchBrickGather<bsorder>(g::s0, b, NSET, qgrid + 1, ker, term, uinp, nullptr, fieldp, nullptr);
      } else {
         auto ker = ufieldEwaldFphi_cu1<WIN, 1, true>;
         launchBrickGather<bsorder>(g::s0, b, 1, qgrid, ker, term, uind, nullptr, field, nullptr);
      }
   });
}
}
