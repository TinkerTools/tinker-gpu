#include "ff/watermccheap.h"
#include "seq/watermccheap.h"

namespace tinker {
void waterMcCheap_acc(const WaterMcCheapTerms& t0, const WaterMcCheapDev& p0, const WaterMcCheapBatch& b)
{
   // copies by value, which firstprivate takes to the device; of a reference
   // it would take the host address
   const WaterMcCheapTerms t = t0;
   const WaterMcCheapDev p = p0;
   const WaterMcCheapBody body = b.body;
   const int npos = b.npos, nrot = b.nrot, nnb = b.nnb, nunit = b.nunit;
   const int nori = npos * nrot;
   const real rc2 = b.rc * b.rc;
   const real* pos = b.pos;
   const real* rot = b.rot;
   const int* nbi = b.nbi;
   const real* nbr = b.nbr;
   real* site = b.site;
   int* near = b.near;
   double* u = b.u;
   int* hit = b.hit;
   #pragma acc parallel loop independent collapse(2) async\
               deviceptr(rot,site) firstprivate(t,p,body)
   for (int o = 0; o < nori; ++o)
      for (int k = 0; k < 3; ++k)
         waterMcCheapSite(t, p, body, k, rot + 9 * o, site + (size_t)(3 * o + k) * WMC_NSITE);

   #pragma acc parallel loop independent collapse(2) async\
               deviceptr(pos,nbi,nbr,near)
   for (int i = 0; i < npos; ++i) {
      for (int k = 0; k < nnb; ++k) {
         const real* r = nbr + k * WMC_NNB;
         real xr = r[0] - pos[3 * i], yr = r[1] - pos[3 * i + 1], zr = r[2] - pos[3 * i + 2];
         if (image2(xr, yr, zr) < rc2) {
            #pragma acc atomic write
            near[i * nunit + nbi[k * WMC_NNBI + WMC_IUNIT]] = 1;
         }
      }
   }

   #pragma acc parallel loop gang independent async\
               deviceptr(pos,site,nbi,nbr,near,u,hit) firstprivate(t,p)
   for (int o = 0; o < nori; ++o) {
      const real* ws = site + (size_t)o * 3 * WMC_NSITE;
      const int i = o / nrot;
      double acc = 0;
      int h = 0;
      #pragma acc loop vector reduction(+:acc) reduction(max:h)
      for (int k = 0; k < nnb; ++k) {
         const int* ni = nbi + k * WMC_NNBI;
         int hk = 0;
         double e = 0;
         if (near[i * nunit + ni[WMC_IUNIT]]) {
            real nb[WMC_NNB];
            waterMcCheapFrom(nbr + k * WMC_NNB, pos + 3 * i, TINKER_IMAGE_ARGS, nb);
            #pragma acc loop seq
            for (int w = 0; w < 3; ++w)
               e += waterMcCheapPair(t, p, ws + w * WMC_NSITE, t.a[w], ni[WMC_IATOM], ni[WMC_ICLASS], nb, hk);
         }
         acc += e;
         h = h > hk ? h : hk;
      }
      u[o] = t.s * acc;
      hit[o] = h;
   }
}

void waterMcPolar_acc(const WaterMcCheapTerms& t0, const WaterMcCheapDev& p0, const WaterMcCheapBatch& b)
{
   const WaterMcCheapTerms t = t0;
   const WaterMcCheapDev p = p0;
   const int nrot = b.nrot, nnb = b.nnb, nunit = b.nunit, nsrc = b.nsrc;
   const int nori = b.npos * nrot;
   const real* pos = b.pos;
   const real* site = b.site;
   const int* nbi = b.nbi;
   const real* nbr = b.nbr;
   const int* near = b.near;
   const int* srci = b.srci;
   const real* srcx = b.srcx;
   real* env = b.env;
   double* u = b.u;

   // the field on each neighbor from the other atoms but those of the water
   // and of its own polarization group
   #pragma acc parallel loop gang independent async\
               deviceptr(nbi,nbr,srci,srcx,env) firstprivate(t,p)
   for (int k = 0; k < nnb; ++k) {
      const int* ni = nbi + k * WMC_NNBI;
      const real* r = nbr + k * WMC_NNB;
      double ex = 0, ey = 0, ez = 0;
      #pragma acc loop vector reduction(+:ex,ey,ez)
      for (int s = 0; s < nsrc; ++s) {
         real3 f = make_real3(0, 0, 0);
         if (srci[2 * s + 1] != ni[WMC_IGROUP]) {
            real xr = r[WMC_ND] - srcx[3 * s];
            real yr = r[WMC_ND + 1] - srcx[3 * s + 1];
            real zr = r[WMC_ND + 2] - srcx[3 * s + 2];
            image(xr, yr, zr);
            waterMcField(t, p, srci[2 * s], ni[WMC_IATOM], p.rpole[srci[2 * s]], xr, yr, zr, f);
         }
         ex += f.x;
         ey += f.y;
         ez += f.z;
      }
      env[3 * k + 0] = ex;
      env[3 * k + 1] = ey;
      env[3 * k + 2] = ez;
   }

   #pragma acc parallel loop gang independent async\
               deviceptr(pos,site,nbi,nbr,near,env,u) firstprivate(t,p)
   for (int o = 0; o < nori; ++o) {
      const real* ws = site + (size_t)o * 3 * WMC_NSITE;
      const int i = o / nrot;
      double acc = 0;
      double x0 = 0, y0 = 0, z0 = 0, x1 = 0, y1 = 0, z1 = 0, x2 = 0, y2 = 0, z2 = 0;
      #pragma acc loop vector reduction(+:acc,x0,y0,z0,x1,y1,z1,x2,y2,z2)
      for (int k = 0; k < nnb; ++k) {
         const int* ni = nbi + k * WMC_NNBI;
         real fw[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
         double e = 0;
         if (near[i * nunit + ni[WMC_IUNIT]]) {
            real nb[WMC_NNB];
            waterMcCheapFrom(nbr + k * WMC_NNB, pos + 3 * i, TINKER_IMAGE_ARGS, nb);
            e = waterMcPolarPair(t, p, ws, ni[WMC_IATOM], nb, env + 3 * k, fw);
         }
         acc += e;
         x0 += fw[0], y0 += fw[1], z0 += fw[2];
         x1 += fw[3], y1 += fw[4], z1 += fw[5];
         x2 += fw[6], y2 += fw[7], z2 += fw[8];
      }
      acc += t.al[0] * (x0 * x0 + y0 * y0 + z0 * z0) + t.al[1] * (x1 * x1 + y1 * y1 + z1 * z1)
         + t.al[2] * (x2 * x2 + y2 * y2 + z2 * z2);
      u[o] -= 0.5 * t.spol * t.f * acc;
   }
}
}
