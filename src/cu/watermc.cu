#include "ff/watermccheap.h"
#include "seq/launch.h"
#include "seq/watermccheap.h"
#include "tool/error.h"
#include <algorithm>

namespace tinker {
__global__
void waterMcSite_cu1(WaterMcCheapTerms t, WaterMcCheapDev p, WaterMcCheapBody w, int nori, const real* restrict rot,
   real* restrict site)
{
   for (int i = ITHREAD; i < 3 * nori; i += STRIDE) {
      const int o = i / 3;
      waterMcCheapSite(t, p, w, i - 3 * o, rot + 9 * o, site + (size_t)i * WMC_NSITE);
   }
}

__global__
void waterMcNear_cu1(int npos, int nnb, int nunit, real rc2, TINKER_IMAGE_PARAMS, const real* restrict pos,
   const int* restrict nbi, const real* restrict nbr, int* restrict near)
{
   for (int i = ITHREAD; i < npos * nnb; i += STRIDE) {
      const int ip = i / nnb, k = i - ip * nnb;
      const real* r = nbr + k * WMC_NNB;
      real xr = r[0] - pos[3 * ip], yr = r[1] - pos[3 * ip + 1], zr = r[2] - pos[3 * ip + 2];
      if (image2(xr, yr, zr) < rc2)
         near[ip * nunit + nbi[k * WMC_NNBI + WMC_IUNIT]] = 1;
   }
}

// Lists the neighbors of the units near each position in order, one warp for a
// position.
__global__
void waterMcList_cu1(int npos, int nnb, int nunit, const int* restrict nbi, const int* restrict near,
   int* restrict list, int* restrict nlist)
{
   const int lane = threadIdx.x;
   for (int i = blockIdx.x; i < npos; i += gridDim.x) {
      int m = 0;
      for (int k0 = 0; k0 < nnb; k0 += WARP_SIZE) {
         const int k = k0 + lane;
         const int in = k < nnb and near[i * nunit + nbi[k * WMC_NNBI + WMC_IUNIT]];
         const unsigned int mask = __ballot_sync(ALL_LANES, in);
         if (in)
            list[(size_t)i * nnb + m + __popc(mask & ((1u << lane) - 1))] = k;
         m += __popc(mask);
      }
      if (lane == 0)
         nlist[i] = m;
   }
}

// Adds up each of the M sums over the threads of a block into that of thread 0,
// in a fixed order.
template <int BD, int M>
__device__
inline void blockSum(double (&s)[M][BD])
{
   for (int h = BD / 2; h > 0; h >>= 1) {
      if (threadIdx.x < h)
         for (int q = 0; q < M; ++q)
            s[q][threadIdx.x] += s[q][threadIdx.x + h];
      __syncthreads();
   }
}

// One block sums one orientation, in a fixed order, so that a hop comes out
// the same from run to run. (The hop back finds the same structure from
// multipoles rotated anew, so the two agree to round-off, not to the bit.)
template <int BD>
__global__
void waterMcCheap_cu1(WaterMcCheapTerms t, WaterMcCheapDev p, int nori, int nrot, int nnb, TINKER_IMAGE_PARAMS,
   const real* restrict pos, const real* restrict site, const int* restrict nbi, const real* restrict nbr,
   const int* restrict list, const int* restrict nlist, double* restrict u, int* restrict hit)
{
   __shared__ double su[1][BD];
   for (int o = blockIdx.x; o < nori; o += gridDim.x) {
      const real* ws = site + (size_t)o * 3 * WMC_NSITE;
      const int ip = o / nrot;
      double acc = 0;
      int h = 0;
      for (int m = threadIdx.x; m < nlist[ip]; m += BD) {
         const int k = list[(size_t)ip * nnb + m];
         const int* ni = nbi + k * WMC_NNBI;
         real nb[WMC_NNB];
         waterMcCheapFrom(nbr + k * WMC_NNB, pos + 3 * ip, TINKER_IMAGE_ARGS, nb);
         for (int w = 0; w < 3; ++w)
            acc += waterMcCheapPair(t, p, ws + w * WMC_NSITE, t.a[w], ni[WMC_IATOM], ni[WMC_ICLASS], nb, h);
      }
      su[0][threadIdx.x] = acc;
      const int hhit = __syncthreads_or(h == WMC_HIT);
      const int hany = __syncthreads_or(h != WMC_CLEAR);
      h = hhit ? WMC_HIT : (hany ? WMC_EDGE : WMC_CLEAR);
      blockSum<BD, 1>(su);
      if (threadIdx.x == 0) {
         u[o] = t.s * su[0][0];
         hit[o] = h;
      }
      __syncthreads();
   }
}

void waterMcCheap_cu(const WaterMcCheapTerms& t, const WaterMcCheapDev& p, const WaterMcCheapBatch& b)
{
   const int nori = b.npos * b.nrot;
   if (nori == 0)
      return;
   launch_k1s(g::s0, 3 * nori, waterMcSite_cu1, t, p, b.body, nori, b.rot, b.site);
   if (b.nnb > 0)
      launch_k1s(g::s0, b.npos * b.nnb, waterMcNear_cu1, b.npos, b.nnb, b.nunit, b.rc * b.rc, TINKER_IMAGE_ARGS, b.pos,
         b.nbi, b.nbr, b.near);
   waterMcList_cu1<<<std::min(b.npos, 65535), WARP_SIZE, 0, g::s0>>>(b.npos, b.nnb, b.nunit, b.nbi, b.near, b.list,
      b.nlist);
   constexpr int BD = 64;
   const int ngrid = std::min(nori, 65535);
   waterMcCheap_cu1<BD><<<ngrid, BD, 0, g::s0>>>(t, p, nori, b.nrot, b.nnb, TINKER_IMAGE_ARGS, b.pos, b.site, b.nbi,
      b.nbr, b.list, b.nlist, b.u, b.hit);
}

// The field on each neighbor from the other atoms but those of the water and of
// its own polarization group; one block sums one neighbor.
template <int BD>
__global__
void waterMcEnv_cu1(WaterMcCheapTerms t, WaterMcCheapDev p, int nnb, int nsrc, TINKER_IMAGE_PARAMS,
   const int* restrict nbi, const real* restrict nbr, const int* restrict srci, const real* restrict srcx,
   real* restrict env)
{
   __shared__ double sf[3][BD];
   for (int k = blockIdx.x; k < nnb; k += gridDim.x) {
      const int* ni = nbi + k * WMC_NNBI;
      const real* r = nbr + k * WMC_NNB;
      real3 f = make_real3(0, 0, 0);
      for (int s = threadIdx.x; s < nsrc; s += BD) {
         if (srci[2 * s + 1] == ni[WMC_IGROUP])
            continue;
         real xr = r[WMC_ND] - srcx[3 * s], yr = r[WMC_ND + 1] - srcx[3 * s + 1], zr = r[WMC_ND + 2] - srcx[3 * s + 2];
         image(xr, yr, zr);
         waterMcField(t, p, srci[2 * s], ni[WMC_IATOM], p.rpole[srci[2 * s]], xr, yr, zr, f);
      }
      sf[0][threadIdx.x] = f.x, sf[1][threadIdx.x] = f.y, sf[2][threadIdx.x] = f.z;
      __syncthreads();
      blockSum<BD, 3>(sf);
      if (threadIdx.x < 3)
         env[3 * k + threadIdx.x] = sf[threadIdx.x][0];
      __syncthreads();
   }
}

// Adds the energy of the induced dipoles to each orientation, of which one block
// sums one.
template <int BD>
__global__
void waterMcPolar_cu1(WaterMcCheapTerms t, WaterMcCheapDev p, int nori, int nrot, int nnb, TINKER_IMAGE_PARAMS,
   const real* restrict pos, const real* restrict site, const int* restrict nbi, const real* restrict nbr,
   const int* restrict list, const int* restrict nlist, const real* restrict env, double* restrict u)
{
   __shared__ double s[10][BD]; // the fields on the water atoms, and al F^2 of the neighbors
   for (int o = blockIdx.x; o < nori; o += gridDim.x) {
      const int ip = o / nrot;
      double acc = 0;
      real fw[9] = {0};
      for (int m = threadIdx.x; m < nlist[ip]; m += BD) {
         const int k = list[(size_t)ip * nnb + m];
         const int* ni = nbi + k * WMC_NNBI;
         real nb[WMC_NNB];
         waterMcCheapFrom(nbr + k * WMC_NNB, pos + 3 * ip, TINKER_IMAGE_ARGS, nb);
         acc += waterMcPolarPair(t, p, site + (size_t)o * 3 * WMC_NSITE, ni[WMC_IATOM], nb, env + 3 * k, fw);
      }
      for (int q = 0; q < 9; ++q)
         s[q][threadIdx.x] = fw[q];
      s[9][threadIdx.x] = acc;
      __syncthreads();
      blockSum<BD, 10>(s);
      if (threadIdx.x == 0) {
         double sum = s[9][0];
         for (int q = 0; q < 9; ++q)
            sum += t.al[q / 3] * s[q][0] * s[q][0];
         u[o] -= 0.5 * t.spol * t.f * sum;
      }
      __syncthreads();
   }
}

void waterMcPolar_cu(const WaterMcCheapTerms& t, const WaterMcCheapDev& p, const WaterMcCheapBatch& b)
{
   const int nori = b.npos * b.nrot;
   if (nori == 0 or b.nnb == 0)
      return;
   constexpr int BD = 64;
   waterMcEnv_cu1<BD><<<std::min(b.nnb, 65535), BD, 0, g::s0>>>(t, p, b.nnb, b.nsrc, TINKER_IMAGE_ARGS, b.nbi, b.nbr,
      b.srci, b.srcx, b.env);
   waterMcPolar_cu1<BD><<<std::min(nori, 65535), BD, 0, g::s0>>>(t, p, nori, b.nrot, b.nnb, TINKER_IMAGE_ARGS, b.pos,
      b.site, b.nbi, b.nbr, b.list, b.nlist, b.env, b.u);
}

// Sets the bits of the voxels each atom covers: once for one atom or more, and
// twice for two or more. Each thread takes one row of one atom, of which the
// box around the sphere of the atom has nrow*nrow, and finds its ends as
// WaterShell::forEachRow() does.
__global__
void waterMcCover_cu1(int natom, int nrow, WaterMcGrid gr, const double (*restrict atom)[4],
   unsigned long long* restrict once, unsigned long long* restrict twice)
{
   const int nn = natom * nrow * nrow;
   for (int t = ITHREAD; t < nn; t += STRIDE) {
      const double* a = atom[t / (nrow * nrow)];
      const int kx = t / nrow % nrow, ky = t % nrow;
      const double rad = a[3], rad2 = rad * rad;
      const int ix = max(0, (int)floor((a[0] - rad + gr.half) / gr.h)) + kx;
      const int iy = max(0, (int)floor((a[1] - rad + gr.half) / gr.h)) + ky;
      if (ix >= gr.n or iy >= gr.n)
         continue;
      const double dx = -gr.half + (ix + 0.5) * gr.h - a[0];
      const double dy = -gr.half + (iy + 0.5) * gr.h - a[1];
      const double d2 = dx * dx + dy * dy;
      if (d2 > rad2)
         continue;
      const double s = sqrt(rad2 - d2), u = a[2] + gr.half;
      int lo = max((int)floor((u - s) / gr.h - 0.5), 0);
      int hi = min((int)floor((u + s) / gr.h - 0.5) + 1, gr.n - 1);
      auto out = [&](int iz) {
         const double dz = -gr.half + (iz + 0.5) * gr.h - a[2];
         return d2 + dz * dz > rad2;
      };
      while (lo <= hi and out(lo))
         ++lo;
      while (lo <= hi and out(hi))
         --hi;
      for (int k = lo / 64; lo <= hi and k <= hi / 64; ++k) {
         const int b0 = max(lo - 64 * k, 0), b1 = min(hi - 64 * k, 63);
         const unsigned long long m = (~0ull >> (63 - b1)) & (~0ull << b0);
         const size_t i = ((size_t)ix * gr.n + iy) * gr.nw + k;
         const unsigned long long old = atomicOr(&once[i], m);
         if (old & m)
            atomicOr(&twice[i], old & m);
      }
   }
}

void waterMcCover_cu(int natom, double rmax, const WaterMcGrid& gr, const double (*atom)[4],
   unsigned long long* once, unsigned long long* twice)
{
   const int nrow = (int)(2 * rmax / gr.h) + 2;
   launch_k1s(g::s0, natom * nrow * nrow, waterMcCover_cu1, natom, nrow, gr, atom, once, twice);
}
}
