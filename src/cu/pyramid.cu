#include "ff/atom.h"
#include "ff/dlmda.h"
#include "ff/modamoeba.h"
#include "ff/modhippo.h"
#include "ff/potent.h"
#include "ff/pyramid.h"
#include "seq/add.h"
#include "seq/launch.h"
#include "seq/pyrscatter.h"

// The per-site pyramid kernels; their bodies are the routines of
// seq/pyramid.h, which src/acc/pyramid.cpp shares.

namespace tinker {
__global__
static void pyramidGeometry_cu1(int npyr, const PyrSite* restrict site, PyrGeo* restrict geo, int* restrict bad,
   const real* restrict x, const real* restrict y, const real* restrict z)
{
   for (int k = ITHREAD; k < npyr; k += STRIDE) {
      real dst = pyrGeomSite(k, site, geo, x, y, z);
      // which center it was is found on the host
      if (pyrDegenerate(site[k], dst))
         *bad = 1;
   }
}

void pyramidGeometry_cu()
{
   launch_k1s(g::s0, npyrsite, pyramidGeometry_cu1, npyrsite, pyrsite, pyrgeo, pyrbad, x, y, z);
}

// Overwrites the rotated multipoles of the pyramid sites, which the rotation
// kernels left in the identity frame, with M(u) in the site frame; with
// group, only the sites of the active groups, the others keeping the zeros
// the masked rotation wrote.
__global__
static void pyramidRotate_cu1(int npyr, const PyrSite* restrict site, const PyrGeo* restrict geo,
   const real (*restrict corr)[MPL_TOTAL], const real* restrict sc, const real (*restrict pole)[MPL_TOTAL],
   real (*restrict rpole)[MPL_TOTAL], real (*restrict dm)[MPL_TOTAL], const real* restrict dq,
   const int* restrict group, RdtMask active)
{
   for (int k = ITHREAD; k < npyr; k += STRIDE) {
      int i = site[k].atom;
      if (group and not grpLive(active, group[i])) {
         for (int j = 0; j < MPL_TOTAL; ++j)
            dm[k][j] = 0;
         continue;
      }
      real s = sc ? sc[k] : 1;
      pyrSiteRotate(k, i, site, geo, corr, s, pole, rpole, dm);
      if (dq)
         rpole[i][MPL_PME_0] += dq[i];
   }
}

void pyramidRotate_cu(PyrSrc src, const int* group, RdtMask active)
{
   bool orig = src == PyrSrc::ORIG or src == PyrSrc::MASKED;
   const real* dq = orig and use(Potent::CHGFLX) ? pdelta : nullptr;
   const real* sc = (src == PyrSrc::POLE) ? pyrsc : nullptr;
   const real(*inp)[MPL_TOTAL] = (src == PyrSrc::POLE) ? pole : (src == PyrSrc::REPEL) ? repole : poleorig;
   real(*out)[MPL_TOTAL] = (src == PyrSrc::REPEL) ? rrepole : rpole;
   real(*dm)[MPL_TOTAL] = (src == PyrSrc::REPEL) ? pyrdmr : pyrdm;
   const int* grp = (src == PyrSrc::MASKED) ? group : nullptr;
   launch_k1s(g::s0, npyrsite, pyramidRotate_cu1, npyrsite, pyrsite, pyrgeo, pyrc, sc, inp, out, dm, dq, grp, active);
}

__global__
static void pyramidScale_cu1(int npyr, const PyrSite* restrict site, real* restrict sc, const int* restrict grp,
   real s1, real s2)
{
   for (int k = ITHREAD; k < npyr; k += STRIDE) {
      int g = grp[site[k].atom];
      if (g)
         sc[k] = g == 1 ? s1 : s2;
   }
}

void pyramidScale_cu(const int* grp, real s1, real s2)
{
   launch_k1s(g::s0, npyrsite, pyramidScale_cu1, npyrsite, pyrsite, pyrsc, grp, s1, s2);
}

// The torque of each site and its dE/du as forces on its triple atoms and
// center, and their virial relative to the site (pyrtorq, dpyrsum).
template <bool DO_V>
__global__
static void pyramidForce_cu1(int npyr, VirialBuffer restrict vir, grad_prec* restrict gx, grad_prec* restrict gy,
   grad_prec* restrict gz, const real* restrict x, const real* restrict y, const real* restrict z,
   const PyrSite* restrict site, const PyrGeo* restrict geo, const real* restrict tqx, const real* restrict tqy,
   const real* restrict tqz, const real* restrict dedu)
{
   int ithread = ITHREAD;
   for (int k = ithread; k < npyr; k += STRIDE) {
      const PyrSite& s = site[k];
      int i = s.atom;
      real trq[3] = {tqx[i], tqy[i], tqz[i]};
      real d = dedu ? dedu[i] : 0;
      real frc[4][3], v[6];
      pyrSiteForce(s, geo[k], x, y, z, trq, d, frc);
      pyrSiteScatter(s, frc, x, y, z, gx, gy, gz, DO_V, v);
      if CONSTEXPR (DO_V)
         atomic_add(v[0], v[1], v[2], v[3], v[4], v[5], vir, ithread);
   }
}

void pyramidForce_cu(int vers, const real* dedu, grad_prec* gx, grad_prec* gy, grad_prec* gz, const real* tqx,
   const real* tqy, const real* tqz, VirialBuffer vir)
{
   if (vers & calc::virial)
      launch_k1b(g::s0, npyrsite, pyramidForce_cu1<true>, npyrsite, vir, gx, gy, gz, x, y, z, pyrsite, pyrgeo, tqx,
         tqy, tqz, dedu);
   else
      launch_k1s(g::s0, npyrsite, pyramidForce_cu1<false>, npyrsite, nullptr, gx, gy, gz, x, y, z, pyrsite, pyrgeo,
         tqx, tqy, tqz, dedu);
}

// The contraction of a potential at each site with its dM/du: UFLD with phi
// ufld[3] and dphi dufld[6] (dpyrfld), PHI with phi in the cphi order
// (dpyrphi); times wa to dedu and wb to dldedu.
__global__
static void pyramidField_cu1(int npyr, PyrField kind, const PyrSite* restrict site,
   const real (*restrict dm)[MPL_TOTAL], const real* restrict phi, const real* restrict dphi, real wa, real wb,
   real* restrict dedu, real* restrict dldedu)
{
   for (int k = ITHREAD; k < npyr; k += STRIDE) {
      int i = site[k].atom;
      real d;
      if (kind == PyrField::UFLD)
         d = pyrUfldDot(dm[k], &phi[3 * i], &dphi[6 * i]);
      else
         d = pyrDot(&phi[10 * i], dm[k]);
      dedu[i] += wa * d;
      if (dldedu)
         dldedu[i] += wb * d;
   }
}

void pyramidField_cu(PyrField kind, const real* phi, const real* dphi, real wa, real wb, real* dldedu)
{
   launch_k1s(g::s0, npyrsite, pyramidField_cu1, npyrsite, kind, pyrsite, pyrdm, phi, dphi, wa, wb, pyrdedu, dldedu);
}

__global__
static void pyramidMpoleSelf_cu1(int npyr, const PyrSite* restrict site, const real (*restrict dm)[MPL_TOTAL],
   const real (*restrict rpole)[MPL_TOTAL], real fterm, real term, real wa, real wb, real* restrict dedu,
   real* restrict dldedu)
{
   for (int k = ITHREAD; k < npyr; k += STRIDE) {
      int i = site[k].atom;
      real d = pyrMpoleSelfDot(rpole[i], dm[k], fterm, term);
      dedu[i] += wa * d;
      if (dldedu)
         dldedu[i] += wb * d;
   }
}

void pyramidMpoleSelf_cu(real fterm, real term, real wa, real wb, real* dldedu)
{
   launch_k1s(g::s0, npyrsite, pyramidMpoleSelf_cu1, npyrsite, pyrsite, pyrdm, rpole, fterm, term, wa, wb, pyrdedu,
      dldedu);
}

__global__
static void pyramidPolarSelf_cu1(int npyr, const PyrSite* restrict site, const real (*restrict dm)[MPL_TOTAL],
   const real (*restrict uind)[3], const real (*restrict uinp)[3], real term, real wa, real wb, real* restrict dedu,
   real* restrict dldedu)
{
   for (int k = ITHREAD; k < npyr; k += STRIDE) {
      int i = site[k].atom;
      real d = pyrPolarSelfDot(dm[k], uind, uinp, i, term);
      dedu[i] += wa * d;
      if (dldedu)
         dldedu[i] += wb * d;
   }
}

void pyramidPolarSelf_cu(real term, const real (*ui)[3], const real (*up)[3], real wa, real wb, real* dldedu)
{
   launch_k1s(g::s0, npyrsite, pyramidPolarSelf_cu1, npyrsite, pyrsite, pyrdm, ui, up, term, wa, wb, pyrdedu, dldedu);
}

__global__
static void pyramidExfield_cu1(int npyr, const PyrSite* restrict site, const real (*restrict dm)[MPL_TOTAL], real f,
   real ex, real ey, real ez, real wa, real wb, real* restrict dedu, real* restrict dldedu)
{
   for (int k = ITHREAD; k < npyr; k += STRIDE) {
      int i = site[k].atom;
      real d = pyrExfieldDot(dm[k], f, ex, ey, ez);
      dedu[i] += wa * d;
      if (dldedu)
         dldedu[i] += wb * d;
   }
}

void pyramidExfield_cu(real f, real ex, real ey, real ez, real wa, real wb, real* dldedu)
{
   launch_k1s(g::s0, npyrsite, pyramidExfield_cu1, npyrsite, pyrsite, pyrdm, f, ex, ey, ez, wa, wb, pyrdedu, dldedu);
}

// The group weighted per-site derivatives of a lambda run: the sites carry
// the scale of their group, as their torques do.
__global__
static void pyramidFieldGroup_cu1(int npyr, const PyrSite* restrict site, const real (*restrict dm)[MPL_TOTAL],
   const real* restrict phi, const real* restrict dlphi, const int* restrict grp, PyrGroupWeights w,
   real* restrict dedu, real* restrict dldedu)
{
   for (int k = ITHREAD; k < npyr; k += STRIDE) {
      int i = site[k].atom;
      int g = grp[i];
      real d = pyrDot(&phi[10 * i], dm[k]);
      dedu[i] += w.a[g] * d;
      if (dldedu) {
         real dl = w.b[g] * d;
         if (dlphi)
            dl += w.c[g] * pyrDot(&dlphi[10 * i], dm[k]);
         dldedu[i] += dl;
      }
   }
}

void pyramidFieldGroup_cu(const real* phi, const real* dlphi, const int* grp, PyrGroupWeights w, real* dldedu)
{
   launch_k1s(g::s0, npyrsite, pyramidFieldGroup_cu1, npyrsite, pyrsite, pyrdm, phi, dlphi, grp, w, pyrdedu, dldedu);
}

__global__
static void pyramidMpoleSelfGroup_cu1(int npyr, const PyrSite* restrict site, const real (*restrict dm)[MPL_TOTAL],
   const real (*restrict rpole)[MPL_TOTAL], real fterm, real term, const int* restrict grp, PyrGroupWeights w,
   real* restrict dedu, real* restrict dldedu)
{
   for (int k = ITHREAD; k < npyr; k += STRIDE) {
      int i = site[k].atom;
      int g = grp[i];
      real d = pyrMpoleSelfDot(rpole[i], dm[k], fterm, term);
      dedu[i] += w.a[g] * d;
      if (dldedu)
         dldedu[i] += w.b[g] * d;
   }
}

void pyramidMpoleSelfGroup_cu(real fterm, real term, const int* grp, PyrGroupWeights w, real* dldedu)
{
   launch_k1s(g::s0, npyrsite, pyramidMpoleSelfGroup_cu1, npyrsite, pyrsite, pyrdm, rpole, fterm, term, grp, w, pyrdedu,
      dldedu);
}

__global__
static void pyramidExfieldGroup_cu1(int npyr, const PyrSite* restrict site, const real (*restrict dm)[MPL_TOTAL],
   real f, real ex, real ey, real ez, const int* restrict grp, PyrGroupWeights w, real* restrict dedu,
   real* restrict dldedu)
{
   for (int k = ITHREAD; k < npyr; k += STRIDE) {
      int i = site[k].atom;
      int g = grp[i];
      real d = pyrExfieldDot(dm[k], f, ex, ey, ez);
      dedu[i] += w.a[g] * d;
      if (dldedu)
         dldedu[i] += w.b[g] * d;
   }
}

void pyramidExfieldGroup_cu(real f, real ex, real ey, real ez, const int* grp, PyrGroupWeights w, real* dldedu)
{
   launch_k1s(g::s0, npyrsite, pyramidExfieldGroup_cu1, npyrsite, pyrsite, pyrdm, f, ex, ey, ez, grp, w, pyrdedu,
      dldedu);
}
}
