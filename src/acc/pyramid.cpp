#include "ff/atom.h"
#include "ff/dlmda.h"
#include "ff/modamoeba.h"
#include "ff/modhippo.h"
#include "ff/potent.h"
#include "ff/pyramid.h"
#include "seq/add.h"
#include "seq/pyrscatter.h"

// The OpenACC per-site pyramid kernels, on the routines of seq/pyramid.h as
// src/cu/pyramid.cu.

namespace tinker {
void pyramidGeometry_acc()
{
   int npyr = npyrsite;
   #pragma acc parallel loop independent async deviceptr(pyrsite,pyrgeo,pyrbad,x,y,z)
   for (int k = 0; k < npyr; ++k) {
      real dst = pyrGeomSite(k, pyrsite, pyrgeo, x, y, z);
      // which center it was is found on the host
      if (pyrDegenerate(pyrsite[k], dst))
         pyrbad[0] = 1;
   }
}

void pyramidRotate_acc(PyrSrc src, const int* group, RdtMask active)
{
   int npyr = npyrsite;
   bool orig = src == PyrSrc::ORIG or src == PyrSrc::MASKED;
   const real* dq = orig and use(Potent::CHGFLX) ? pdelta : nullptr;
   const real* sc = (src == PyrSrc::POLE) ? pyrsc : nullptr;
   const real(*inp)[MPL_TOTAL] = (src == PyrSrc::POLE) ? pole : (src == PyrSrc::REPEL) ? repole : poleorig;
   real(*out)[MPL_TOTAL] = (src == PyrSrc::REPEL) ? rrepole : rpole;
   real(*dm)[MPL_TOTAL] = (src == PyrSrc::REPEL) ? pyrdmr : pyrdm;
   const int* grp = (src == PyrSrc::MASKED) ? group : nullptr;
   #pragma acc parallel loop independent async\
               deviceptr(pyrsite,pyrgeo,pyrc,sc,inp,out,dm,dq,grp)
   for (int k = 0; k < npyr; ++k) {
      int i = pyrsite[k].atom;
      if (not grp or grpLive(active, grp[i])) {
         real s = sc ? sc[k] : 1;
         pyrSiteRotate(k, i, pyrsite, pyrgeo, pyrc, s, inp, out, dm);
         if (dq)
            out[i][MPL_PME_0] += dq[i];
      } else {
         #pragma acc loop seq
         for (int j = 0; j < MPL_TOTAL; ++j)
            dm[k][j] = 0;
      }
   }
}

void pyramidScale_acc(const int* grp, real s1, real s2)
{
   int npyr = npyrsite;
   #pragma acc parallel loop independent async deviceptr(pyrsite,pyrsc,grp)
   for (int k = 0; k < npyr; ++k) {
      int g = grp[pyrsite[k].atom];
      if (g)
         pyrsc[k] = g == 1 ? s1 : s2;
   }
}

// see pyramidForce_cu1
template <bool DO_V>
static void pyramidForce_acc1(VirialBuffer vir, const real* dedu, grad_prec* gx, grad_prec* gy, grad_prec* gz,
   const real* tqx, const real* tqy, const real* tqz)
{
   int npyr = npyrsite;
   auto bufsize = bufferSize();
   #pragma acc parallel loop independent async\
               deviceptr(vir,dedu,gx,gy,gz,x,y,z,pyrsite,pyrgeo,tqx,tqy,tqz)
   for (int k = 0; k < npyr; ++k) {
      int i = pyrsite[k].atom;
      real trq[3] = {tqx[i], tqy[i], tqz[i]};
      real d = dedu ? dedu[i] : 0;
      real frc[4][3], v[6];
      pyrSiteForce(pyrsite[k], pyrgeo[k], x, y, z, trq, d, frc);
      pyrSiteScatter(pyrsite[k], frc, x, y, z, gx, gy, gz, DO_V, v);
      if CONSTEXPR (DO_V)
         atomic_add(v[0], v[1], v[2], v[3], v[4], v[5], vir, k & (bufsize - 1));
   }
}

void pyramidForce_acc(int vers, const real* dedu, grad_prec* gx, grad_prec* gy, grad_prec* gz, const real* tqx,
   const real* tqy, const real* tqz, VirialBuffer vir)
{
   if (vers & calc::virial)
      pyramidForce_acc1<true>(vir, dedu, gx, gy, gz, tqx, tqy, tqz);
   else
      pyramidForce_acc1<false>(nullptr, dedu, gx, gy, gz, tqx, tqy, tqz);
}

// see pyramidField_cu1
void pyramidField_acc(PyrField kind, const real* phi, const real* dphi, real wa, real wb, real* dldedu)
{
   int npyr = npyrsite;
   bool ufld = kind == PyrField::UFLD;
   #pragma acc parallel loop independent async\
               deviceptr(pyrsite,pyrdm,phi,dphi,pyrdedu,dldedu)
   for (int k = 0; k < npyr; ++k) {
      int i = pyrsite[k].atom;
      real d;
      if (ufld)
         d = pyrUfldDot(pyrdm[k], &phi[3 * i], &dphi[6 * i]);
      else
         d = pyrDot(&phi[10 * i], pyrdm[k]);
      pyrdedu[i] += wa * d;
      if (dldedu)
         dldedu[i] += wb * d;
   }
}

void pyramidMpoleSelf_acc(real fterm, real term, real wa, real wb, real* dldedu)
{
   int npyr = npyrsite;
   #pragma acc parallel loop independent async\
               deviceptr(pyrsite,pyrdm,rpole,pyrdedu,dldedu)
   for (int k = 0; k < npyr; ++k) {
      int i = pyrsite[k].atom;
      real d = pyrMpoleSelfDot(rpole[i], pyrdm[k], fterm, term);
      pyrdedu[i] += wa * d;
      if (dldedu)
         dldedu[i] += wb * d;
   }
}

void pyramidPolarSelf_acc(real term, const real (*ui)[3], const real (*up)[3], real wa, real wb, real* dldedu)
{
   int npyr = npyrsite;
   #pragma acc parallel loop independent async\
               deviceptr(pyrsite,pyrdm,ui,up,pyrdedu,dldedu)
   for (int k = 0; k < npyr; ++k) {
      int i = pyrsite[k].atom;
      real d = pyrPolarSelfDot(pyrdm[k], ui, up, i, term);
      pyrdedu[i] += wa * d;
      if (dldedu)
         dldedu[i] += wb * d;
   }
}

void pyramidExfield_acc(real f, real ex, real ey, real ez, real wa, real wb, real* dldedu)
{
   int npyr = npyrsite;
   #pragma acc parallel loop independent async deviceptr(pyrsite,pyrdm,pyrdedu,dldedu)
   for (int k = 0; k < npyr; ++k) {
      int i = pyrsite[k].atom;
      real d = pyrExfieldDot(pyrdm[k], f, ex, ey, ez);
      pyrdedu[i] += wa * d;
      if (dldedu)
         dldedu[i] += wb * d;
   }
}
}
