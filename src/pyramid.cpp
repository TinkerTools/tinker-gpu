#include "ff/pyramid.h"
#include "ff/amoeba/mpolestate.h"
#include "ff/atom.h"
#include "ff/pme.h"
#include "ff/potent.h"
#include "math/const.h"
#include "seq/pyramid.h"
#include "tool/darray.h"
#include "tool/error.h"
#include "tool/externfunc.h"
#include <tinker/detail/mpole.hh>
#include <tinker/detail/pyramid.hh>

#include <vector>

// Pyramid multipole sites (pyramid.f, kpyramid.f, dpyramid.f). The Fortran
// setup builds the sites; here their frames and pyramidalities are kept on
// the device, the multipoles M(u) are rotated, and the derivatives with u
// that the energy terms gather follow their torques: they are zeroed with
// trq and dltrq, and turned into forces where the torques are.

namespace tinker {
namespace {
constexpr unsigned long long NEVER = ~0ull;
// Coordinates the cached frames and pyramidalities were built at.
unsigned long long geo_epoch = NEVER;
// Host copy of the sites, for the testing offsets and the error message.
std::vector<PyrSite> site_host;
// Host copy of pyrdedu for the testing sum.
std::vector<real> dedu_host;
}

bool pyramidOn()
{
   return npyrsite > 0;
}

PyrSite pyramidSiteFromFortran(int i)
{
   PyrSite s;
   s.atom = i;
   s.cen = pyramid::pyrcen[i] - 1;
   for (int j = 0; j < 3; ++j)
      s.tri[j] = pyramid::pyrtri[3 * i + j] - 1;
   char m = pyramid::pyrmeas[i][0];
   s.meas = (m == 'H') ? PYR_H : (m == 'A') ? PYR_A : PYR_V;
   s.bnd = pyramid::pyrbnd[i] ? 1 : 0;
   s.qref = pyramid::pyrqref[i];
   s.udel = pyramid::pyrudel[i];
   return s;
}

static void pyramidSitesToDevice()
{
   darray::copyin(g::q0, npyrsite, pyrsite, site_host.data());
   waitFor(g::q0);
   geo_epoch = NEVER;
}

void pyramidData(RcOp op)
{
   if (op & RcOp::DEALLOC) {
      if (npyrsite > 0) {
         darray::deallocate(pyrsite, pyrslot, pyrc, pyrsc, pyrgeo, pyrdm, pyrdedu, pyrbad);
         if (pyrdmr)
            darray::deallocate(pyrdmr);
         if (pyrdldedu)
            darray::deallocate(pyrdldedu);
      }
      npyrsite = 0;
      site_host.clear();
      dedu_host.clear();
      geo_epoch = NEVER;
   }

   if (op & RcOp::ALLOC) {
      bool used = use(Potent::MPOLE) or use(Potent::POLAR) or use(Potent::REPULS);
      npyrsite = (pyramid::use_pyramid and used) ? pyramid::npyr : 0;
      pyrsite = nullptr;
      pyrslot = nullptr;
      pyrc = nullptr;
      pyrsc = nullptr;
      pyrgeo = nullptr;
      pyrdm = nullptr;
      pyrdmr = nullptr;
      pyrdedu = nullptr;
      pyrdldedu = nullptr;
      pyrbad = nullptr;
      if (npyrsite > 0) {
         darray::allocate(npyrsite, &pyrsite, &pyrc, &pyrsc, &pyrgeo, &pyrdm);
         if (use(Potent::REPULS))
            darray::allocate(npyrsite, &pyrdmr);
         darray::allocate(n, &pyrslot, &pyrdedu);
         // the lambda derivatives with u follow the lambda torques
         if (dltrqx)
            darray::allocate(n, &pyrdldedu);
         darray::allocate(1, &pyrbad);
      }
   }

   if ((op & RcOp::INIT) and npyrsite > 0) {
      site_host.resize(npyrsite);
      std::vector<int> slot(n, -1);
      std::vector<double> corr(MPL_TOTAL * npyrsite), sc(npyrsite);
      for (int k = 0; k < npyrsite; ++k) {
         int i = pyramid::ipyr[k] - 1;
         site_host[k] = pyramidSiteFromFortran(i);
         slot[i] = k;
         // Tinker c = 0, dx = 1, dy = 2, dz = 3, qxx = 4, qxy = 5, qxz = 6,
         // qyy = 8, qyz = 9, qzz = 12
         const double* c = &pyramid::pyrc[mpole::maxpole * i];
         double* b = &corr[MPL_TOTAL * k];
         b[MPL_PME_0] = c[0];
         b[MPL_PME_X] = c[1];
         b[MPL_PME_Y] = c[2];
         b[MPL_PME_Z] = c[3];
         b[MPL_PME_XX] = c[4];
         b[MPL_PME_XY] = c[5];
         b[MPL_PME_XZ] = c[6];
         b[MPL_PME_YY] = c[8];
         b[MPL_PME_YZ] = c[9];
         b[MPL_PME_ZZ] = c[12];
         sc[k] = pyramid::pyrsc[i];
      }
      darray::copyin(g::q0, n, pyrslot, slot.data());
      darray::copyin(g::q0, npyrsite, pyrc, corr.data());
      darray::copyin(g::q0, npyrsite, pyrsc, sc.data());
      darray::zero(g::q0, 1, pyrbad);
      darray::zero(g::q0, n, pyrdedu);
      if (pyrdldedu)
         darray::zero(g::q0, n, pyrdldedu);
      pyramidSitesToDevice();
   }
}

void pyramidUdelChanged()
{
   if (npyrsite == 0)
      return;
   for (int k = 0; k < npyrsite; ++k)
      site_host[k].udel = pyramid::pyrudel[site_host[k].atom];
   pyramidSitesToDevice();
   // the multipoles rotated from the old pyramidalities go stale with them
   mpoleStateReset();
}

// Fills the frames and pyramidalities once for each set of coordinates.
TINKER_FVOID2(acc1, cu1, pyramidGeometry);
static void pyramidGeometry()
{
   if (geo_epoch == xyz_epoch)
      return;
   TINKER_FCALL2(acc1, cu1, pyramidGeometry);
   geo_epoch = xyz_epoch;
}

void pyramidZero(bool dl)
{
   if (npyrsite == 0)
      return;
   real* dedu = dl ? pyrdldedu : pyrdedu;
   if (dedu)
      darray::zero(g::q0, n, dedu);
}

TINKER_FVOID2(acc1, cu1, pyramidForce, int, const real*, grad_prec*, grad_prec*, grad_prec*, const real*, const real*,
   const real*, VirialBuffer);
void pyramidForce(int vers, bool dl, grad_prec* gx, grad_prec* gy, grad_prec* gz, const real* tqx, const real* tqy,
   const real* tqz, VirialBuffer vir)
{
   if (npyrsite == 0 or not(vers & calc::grad))
      return;
   const real* dedu = dl ? pyrdldedu : pyrdedu;
   TINKER_FCALL2(acc1, cu1, pyramidForce, vers, dedu, gx, gy, gz, tqx, tqy, tqz, vir);

   // the testing sum of the derivatives with u (dpyradd); the lambda
   // derivative is never summed (dpyraddl)
   if (pyramid::pyrsave and not dl) {
      dedu_host.resize(n);
      darray::copyout(g::q0, n, dedu_host.data(), pyrdedu);
      waitFor(g::q0);
      for (const auto& s : site_host)
         pyramid::pyrdedu[s.atom] += dedu_host[s.atom];
   }
}

TINKER_FVOID2(acc1, cu1, pyramidRotate, PyrSrc, const int*, RdtMask);
void pyramidRotate(PyrSrc src, const int* group, RdtMask mask)
{
   if (npyrsite == 0)
      return;
   pyramidGeometry();
   TINKER_FCALL2(acc1, cu1, pyramidRotate, src, group, mask);
}

TINKER_FVOID2(acc1, cu1, pyramidScale, const int*, real, real);
void pyramidScale(const int* grp, real s1, real s2)
{
   if (npyrsite == 0)
      return;
   TINKER_FCALL2(acc1, cu1, pyramidScale, grp, s1, s2);
}

TINKER_FVOID2(acc1, cu1, pyramidField, PyrField, const real*, const real*, real, real, real*);
void pyramidFieldDedu(PyrField kind, const real* phi, const real* dphi, real wa, real wb, bool dl)
{
   if (npyrsite == 0)
      return;
   TINKER_FCALL2(acc1, cu1, pyramidField, kind, phi, dphi, wa, wb, dl ? pyrdldedu : nullptr);
}

TINKER_FVOID2(acc1, cu1, pyramidMpoleSelf, real, real, real, real, real*);
void pyramidMpoleSelfDedu(real f, real aewald, real wa, real wb, bool dl)
{
   if (npyrsite == 0)
      return;
   real fterm = ewaldSelfFactor(f, aewald), term = 2 * aewald * aewald;
   TINKER_FCALL2(acc1, cu1, pyramidMpoleSelf, fterm, term, wa, wb, dl ? pyrdldedu : nullptr);
}

TINKER_FVOID2(acc1, cu1, pyramidPolarSelf, real, const real (*)[3], const real (*)[3], real, real, real*);
void pyramidPolarSelfDedu(real term, const real (*ui)[3], const real (*up)[3], real wa, real wb, bool dl)
{
   if (npyrsite == 0)
      return;
   TINKER_FCALL2(acc1, cu1, pyramidPolarSelf, term, ui, up, wa, wb, dl ? pyrdldedu : nullptr);
}

TINKER_FVOID2(acc1, cu1, pyramidExfield, real, real, real, real, real, real, real*);
void pyramidExfieldDedu(real f, const double* field, real wa, real wb, bool dl)
{
   if (npyrsite == 0)
      return;
   TINKER_FCALL2(acc1, cu1, pyramidExfield, f, field[0], field[1], field[2], wa, wb, dl ? pyrdldedu : nullptr);
}

PyrGroupWeights pyramidSelfWeights(const GrpSelfScale& ss)
{
   PyrGroupWeights w;
   for (int g = 0; g < 3; ++g) {
      w.a[g] = ss.sc[g];
      w.b[g] = ss.dl[g];
      w.c[g] = 0;
   }
   return w;
}

TINKER_FVOID2(acc0, cu1, pyramidFieldGroup, const real*, const real*, const int*, PyrGroupWeights, real*);
void pyramidFieldGroupDedu(const real* phi, const real* dlphi, const int* grp, const PyrGroupWeights& w, bool dl)
{
   if (npyrsite == 0)
      return;
   TINKER_FCALL2(acc0, cu1, pyramidFieldGroup, phi, dl ? dlphi : nullptr, grp, w, dl ? pyrdldedu : nullptr);
}

TINKER_FVOID2(acc0, cu1, pyramidMpoleSelfGroup, real, real, const int*, PyrGroupWeights, real*);
void pyramidMpoleSelfGroupDedu(real f, real aewald, const int* grp, const PyrGroupWeights& w, bool dl)
{
   if (npyrsite == 0)
      return;
   real fterm = ewaldSelfFactor(f, aewald), term = 2 * aewald * aewald;
   TINKER_FCALL2(acc0, cu1, pyramidMpoleSelfGroup, fterm, term, grp, w, dl ? pyrdldedu : nullptr);
}

TINKER_FVOID2(acc0, cu1, pyramidExfieldGroup, real, real, real, real, const int*, PyrGroupWeights, real*);
void pyramidExfieldGroupDedu(real f, const double* field, const int* grp, const PyrGroupWeights& w, bool dl)
{
   if (npyrsite == 0)
      return;
   TINKER_FCALL2(acc0, cu1, pyramidExfieldGroup, f, field[0], field[1], field[2], grp, w, dl ? pyrdldedu : nullptr);
}

const int* pyramidBadFlag()
{
   return npyrsite > 0 ? pyrbad : nullptr;
}

void pyramidCheckBad(int bad)
{
   if (bad == 0)
      return;
   darray::zero(g::q0, 1, pyrbad);
   // the first center in the order of the sites, as pyrchk finds it, from the
   // coordinates the kernel saw; the most degenerate one if rounding on the
   // host leaves every center above the threshold
   std::vector<real> hx(n), hy(n), hz(n);
   darray::copyout(g::q0, n, hx.data(), x);
   darray::copyout(g::q0, n, hy.data(), y);
   darray::copyout(g::q0, n, hz.data(), z);
   waitFor(g::q0);
   const PyrSite* found = nullptr;
   const PyrSite* closest = nullptr;
   real dmin = 0;
   for (const auto& s : site_host) {
      if (s.meas == PYR_V or s.cen != s.atom)
         continue;
      real u, dudr[4][3], dst;
      pyrMeasure(s, hx.data(), hy.data(), hz.data(), u, dudr, dst);
      if (pyrDegenerate(s, dst)) {
         found = &s;
         break;
      }
      if (not closest or dst < dmin) {
         closest = &s;
         dmin = dst;
      }
   }
   if (not found)
      found = closest;
   int atom = found ? found->atom + 1 : 0;
   char m = (found and found->meas == PYR_H) ? 'H' : 'A';
   TINKER_THROW(format("PYRCHK  --  Pyramid Site %d Has a Degenerate Triple for Measure %c", atom, m));
}
}
