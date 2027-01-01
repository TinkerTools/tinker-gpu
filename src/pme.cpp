#include "ff/pme.h"
#include "ff/atom.h"
#include "ff/box.h"
#include "ff/dlmda.h"
#include "ff/elec.h"
#include "ff/hippo/edisp.h"
#include "ff/nblist.h"
#include "ff/potent.h"
#include "ff/prolate.h"
#include "ff/switch.h"
#include "math/maxmin.h"
#include "tool/error.h"
#include "tool/externfunc.h"
#include "tool/iofortstr.h"
#include <tinker/detail/bound.hh>
#include <tinker/detail/ewald.hh>
#include <tinker/detail/limits.hh>
#include <tinker/detail/pme.hh>
#include <tinker/routines.h>

namespace tinker {
bool PME::Params::operator==(const Params& st) const
{
   const double eps = 1.0e-6;
   bool ans = std::fabs(aewald - st.aewald) < eps && nfft1 == st.nfft1 && nfft2 == st.nfft2 && nfft3 == st.nfft3
      && bsorder == st.bsorder && prolate == st.prolate;
   return ans;
}

PME::Params::Params(real a, int n1, int n2, int n3, int o, bool pro)
   : aewald(a)
   , nfft1(n1)
   , nfft2(n2)
   , nfft3(n3)
   , bsorder(o)
   , prolate(pro)
{}

void PME::setParams(const PME::Params& p)
{
   aewald = p.aewald;
   nfft1 = p.nfft1;
   nfft2 = p.nfft2;
   nfft3 = p.nfft3;
   bsorder = p.bsorder;
   prolate = p.prolate;
}

PME::Params PME::getParams() const
{
   Params p0(aewald, nfft1, nfft2, nfft3, bsorder, prolate);
   return p0;
}

bool PME::operator==(const Params& p) const
{
   return getParams() == p;
}

PME::~PME()
{
   darray::deallocate(bsmod1, bsmod2, bsmod3, qgrid);
}

// A unit opened unique keeps its grid to itself; any other request shares the
// first unit with the same parameters that is not unique.
static void pmeOpAlloc(PMEUnit& unit, const PME::Params& p, bool unique)
{
   unit.close();
   if (not unique) {
      for (PMEUnit idx = 0; idx < PMEUnit::size(); idx = idx + 1) {
         if (not idx->unique and *idx == p) {
            unit = idx;
            break;
         }
      }
   }

   if (!unit.valid()) {
      unit = PMEUnit::open();
      auto& st = *unit;
      st.unique = unique;

      // see also subroutine moduli in pmestuf.f
      darray::allocate(p.nfft1, &st.bsmod1);
      darray::allocate(p.nfft2, &st.bsmod2);
      darray::allocate(p.nfft3, &st.bsmod3);
      darray::allocate(2 * p.nfft1 * p.nfft2 * p.nfft3, &st.qgrid);

      st.setParams(p);
   }
}

static void pmeOpCopyin(PMEUnit unit)
{
   if (!unit.valid())
      return;

   auto& st = *unit;

   // This code assumes that the FFT grids of an energy term will not change in a calculation.
   int nfft[3] = {st.nfft1, st.nfft2, st.nfft3};
   real* bsmod[3] = {st.bsmod1, st.bsmod2, st.bsmod3};
   const int maxfft = maxOf(st.nfft1, st.nfft2, st.nfft3);
   std::vector<double> bsarray(maxfft), bsmodbuf(maxfft);
   if (not st.prolate) {
      assert(st.bsorder + 1 <= maxfft);
      double x = 0;
      tinker_f_bspline(&x, &st.bsorder, &bsarray[1]);
   }
   for (int i = 0; i < 3; ++i) {
      if (st.prolate)
         prolateModuli(nfft[i], bsmodbuf.data());
      else
         tinker_f_dftmod(bsmodbuf.data(), bsarray.data(), &nfft[i], &st.bsorder);
      darray::copyin(g::q0, nfft[i], bsmod[i], bsmodbuf.data());
      waitFor(g::q0);
   }

   unit.deviceptrUpdate(st, g::q0);
   waitFor(g::q0);
}

// Throws for EWALD-BOUNDARY rather than run with the tinfoil boundary instead.
// Tinker adds a cell dipole term, with its gradient and virial, for the vacuum
// boundary (echarge1.f, empole1.f), which tinker9 does not implement.
static void pmeCheckBoundary()
{
   FstrView boundary = ewald::boundary;
   if (limits::use_ewald and boundary == "VACUUM")
      TINKER_THROW("EWALD-BOUNDARY (the vacuum cell dipole term) is not supported.");
}

// Throws for a window that the CUDA kernels do not have, and for a grid that their bricks cannot divide, which only 20
// points and order 8 are.
static void pmeCheckGrid()
{
   auto check = [](const char* key, int minorder, int nfft1, int nfft2, int nfft3, int bsorder) {
      constexpr int maxorder = MeshWindow::MAXORDER;
      if (bsorder < minorder or bsorder > maxorder)
         TINKER_THROW(format("%s %d is not supported; use %d to %d.", key, bsorder, minorder, maxorder));
      for (int nfft : {nfft1, nfft2, nfft3})
         if (not meshFits(nfft, bsorder))
            TINKER_THROW(format("A PME grid of %d points is not supported for a window of order %d.", nfft, bsorder));
   };
   if (not nblistKeepsCuda())
      return;
   const int mpolemin = useProlate() ? MeshWindow::MINORDER : 5; // the B-splines need three derivatives
   if (useEwald() and use(Potent::CHARGE))
      check("PME-ORDER", 4, pme::nefft1, pme::nefft2, pme::nefft3, pme::bseorder);
   if (useEwald() and use(Potent::MPOLE))
      check("PME-ORDER", mpolemin, pme::nefft1, pme::nefft2, pme::nefft3, pme::bseorder);
   if (useEwald() and use(Potent::POLAR))
      check("PPME-ORDER", mpolemin, pme::nefft1, pme::nefft2, pme::nefft3, pme::bsporder);
   if (useDEwald() and use(Potent::DISP))
      check("DPME-ORDER", 4, pme::ndfft1, pme::ndfft2, pme::ndfft3, pme::bsdorder);
}

TINKER_FVOID2(acc0, cu1, brickData, RcOp);
void pmeData(RcOp op)
{
   if (not useEwald() && not useDEwald())
      return;

   if (op & RcOp::ALLOC) {
      pmeCheckBoundary();
      pmeCheckGrid();
   }

   if (op & RcOp::DEALLOC) {
      PMEUnit::clear();
      epme_unit.close();
      ppme_unit.close();
      pvpme_unit.close();
      dpme_unit.close();
      dlpme_unit.close();
   }

   if (op & RcOp::INIT) {
      if (!bound::use_bounds) {
         double ecut = switchOff(Switch::EWALD);
         double dcut = switchOff(Switch::DEWALD);
         double ext;
         tinker_f_extent(&ext);
         double wbox = 2 * (ext + std::fmax(ecut, dcut));
         boxExtent(wbox);
      }
   }

   if (use(Potent::CHARGE) && useEwald()) {
      if (op & RcOp::ALLOC) {
         epme_unit.close();
         PME::Params p(ewald::aeewald, pme::nefft1, pme::nefft2, pme::nefft3, pme::bseorder, useProlate());
         pmeOpAlloc(epme_unit, p, false);
      }

      if (op & RcOp::INIT) {
         pmeOpCopyin(epme_unit);
      }
   }

   if ((use(Potent::MPOLE) || use(Potent::POLAR)) && useEwald()) {
      if (op & RcOp::DEALLOC) {
         darray::deallocate(cmp, fmp, cphi, fphi);
         darray::deallocate(dlcmp, dlfmp, dlcphi, dlfphi);
         if (use(Potent::POLAR)) {
            darray::deallocate(fuind, fuinp, fdip_phi1, fdip_phi2, cphidp, fphidp);
            darray::deallocate(vir_m);
         }
      }

      if (op & RcOp::ALLOC) {
         darray::allocate(n, &cmp, &fmp, &cphi, &fphi);
         if (use_emast) {
            darray::allocate(n, &dlcmp, &dlfmp, &dlcphi, &dlfphi);
         } else {
            dlcmp = nullptr;
            dlfmp = nullptr;
            dlcphi = nullptr;
            dlfphi = nullptr;
         }
         if (use(Potent::POLAR)) {
            darray::allocate(n, &fuind, &fuinp, &fdip_phi1, &fdip_phi2, &cphidp, &fphidp);
            if (rc_flag & calc::virial)
               darray::allocate(bufferSize(), &vir_m);
            else
               vir_m = nullptr;
         } else {
            vir_m = nullptr;
         }

         bool unique_grids = false;

         // electrostatics
         epme_unit.close();
         dlpme_unit.close();
         if (use(Potent::MPOLE)) {
            unique_grids = false;
            PME::Params p(ewald::aeewald, pme::nefft1, pme::nefft2, pme::nefft3, pme::bseorder, useProlate());
            pmeOpAlloc(epme_unit, p, unique_grids);
            if (use_emast) {
               unique_grids = true;
               pmeOpAlloc(dlpme_unit, p, unique_grids);
               unique_grids = false;
            }
         }

         // polarization
         ppme_unit.close();
         pvpme_unit.close();
         if (use(Potent::POLAR)) {
            PME::Params p(ewald::apewald, pme::nefft1, pme::nefft2, pme::nefft3, pme::bsporder, useProlate());
            pmeOpAlloc(ppme_unit, p, unique_grids);
            if (rc_flag & calc::virial) {
               unique_grids = true;
               pmeOpAlloc(pvpme_unit, p, unique_grids);
            }
         }
      }

      if (op & RcOp::INIT) {
         pmeOpCopyin(epme_unit);
         pmeOpCopyin(dlpme_unit);
         pmeOpCopyin(ppme_unit);
         pmeOpCopyin(pvpme_unit);
      }
   }

   if (use(Potent::DISP) && useDEwald()) {
      if (op & RcOp::ALLOC) {
         dpme_unit.close();
         PME::Params p(ewald::adewald, pme::ndfft1, pme::ndfft2, pme::ndfft3, pme::bsdorder);
         pmeOpAlloc(dpme_unit, p, false);
      }

      if (op & RcOp::INIT) {
         pmeOpCopyin(dpme_unit);
      }
   }

#if TINKER_CUDART
   // The neighbor lists of an OpenACC build may switch the platform after this, so the bricks are for the platform
   // there will be, and are always deallocated.
   if ((op & RcOp::DEALLOC) or nblistKeepsCuda())
      TINKER_FCALL2(acc0, cu1, brickData, op);
#endif
}
}

namespace tinker {
// The OpenACC kernels take B-splines from minorder; the CUDA ones check the order of the window themselves
// (brickWindow).
static void pmeCheckOrder(PMEUnit pme_u, int minorder, const char* who)
{
   constexpr int maxorder = MeshWindow::MAXORDER;
   const int bso = pme_u->bsorder;
   if (not(pltfm_config & Platform::CUDA) and (bso < minorder or bso > maxorder))
      TINKER_THROW(format("%s(): bsorder is %d; must be from %d to %d.\n", who, bso, minorder, maxorder));
}

TINKER_FVOID2(acc1, cu0, gridPchg, PMEUnit, real*);
void gridPchg(PMEUnit pme_u, real* pchg)
{
   pmeCheckOrder(pme_u, 4, __func__);
   TINKER_FCALL2(acc1, cu0, gridPchg, pme_u, pchg);
}

TINKER_FVOID2(acc0, cu1, gridPchgOneSet, PMEUnit, real*, real*);
void gridPchgOneSet(PMEUnit pme_u, real* pchg, real* grid)
{
   TINKER_FCALL2(acc0, cu1, gridPchgOneSet, pme_u, pchg, grid);
}

TINKER_FVOID2(acc1, cu1, gridMpole, PMEUnit, real (*)[10]);
void gridMpole(PMEUnit pme_u, real (*fmp)[10])
{
   pmeCheckOrder(pme_u, 5, __func__);
   TINKER_FCALL2(acc1, cu1, gridMpole, pme_u, fmp);
}

TINKER_FVOID2(acc1, cu0, gridUind, PMEUnit, real (*)[3], real (*)[3]);
static void gridUind(PMEUnit pme_u, real (*fuind)[3], real (*fuinp)[3])
{
   TINKER_FCALL2(acc1, cu0, gridUind, pme_u, fuind, fuinp);
}

TINKER_FVOID2(acc1, cu0, gridUindOneSet, PMEUnit, real (*)[3]);
static void gridUindOneSet(PMEUnit pme_u, real (*fuind)[3])
{
   TINKER_FCALL2(acc1, cu0, gridUindOneSet, pme_u, fuind);
}

TINKER_FVOID2(acc0, cu1, gridCuind, PMEUnit, const real (*)[3], const real (*)[3]);
void gridCuind(PMEUnit pme_u, const real (*cind)[3], const real (*cinp)[3])
{
   if (pltfm_config & Platform::CUDA) {
      TINKER_FCALL2(acc0, cu1, gridCuind, pme_u, cind, cinp);
      return;
   }
   pmeCheckOrder(pme_u, 5, __func__);
   cuindToFuind(pme_u, cind, cinp, fuind, cinp ? fuinp : nullptr);
   if (cinp)
      gridUind(pme_u, fuind, fuinp);
   else
      gridUindOneSet(pme_u, fuind);
}

TINKER_FVOID2(acc1, cu0, gridDisp, PMEUnit, real*);
void gridDisp(PMEUnit pme_u, real* csix)
{
   pmeCheckOrder(pme_u, 4, __func__);
   TINKER_FCALL2(acc1, cu0, gridDisp, pme_u, csix);
}

TINKER_FVOID2(acc1, cu0, gridDispSlots, PMEUnit, real*, const int*, int, real*);
TINKER_FVOID2(acc0, cu1, gridDispSlots, PMEUnit, real*, const int*, int, int, real*);
void gridDispSlots(PMEUnit pme_u, real* csix, const int* offset, int nslot, int stride, real* grids)
{
   pmeCheckOrder(pme_u, 4, __func__);
   if (pltfm_config & Platform::CUDA)
      TINKER_FCALL2(acc0, cu1, gridDispSlots, pme_u, csix, offset, nslot, stride, grids);
   else
      TINKER_FCALL2(acc1, cu0, gridDispSlots, pme_u, csix, offset, nslot * stride, grids);
}
}

namespace tinker {
TINKER_FVOID2(acc1, cu1, pmeConv, PMEUnit, EnergyBuffer, VirialBuffer);

void pmeConv(PMEUnit pme_u)
{
   TINKER_FCALL2(acc1, cu1, pmeConv, pme_u, nullptr, nullptr);
}

void pmeConv(PMEUnit pme_u, VirialBuffer gpu_vir)
{
   TINKER_FCALL2(acc1, cu1, pmeConv, pme_u, nullptr, gpu_vir);
}

void pmeConv(PMEUnit pme_u, EnergyBuffer gpu_e)
{
   TINKER_FCALL2(acc1, cu1, pmeConv, pme_u, gpu_e, nullptr);
}

void pmeConv(PMEUnit pme_u, EnergyBuffer gpu_e, VirialBuffer gpu_vir)
{
   TINKER_FCALL2(acc1, cu1, pmeConv, pme_u, gpu_e, gpu_vir);
}

TINKER_FVOID2(acc1, cu1, pmeConvOneSet, PMEUnit);
void pmeConvOneSet(PMEUnit pme_u)
{
   TINKER_FCALL2(acc1, cu1, pmeConvOneSet, pme_u);
}

TINKER_FVOID2(acc0, cu1, pmeConvOneSet, PMEUnit, EnergyBuffer, VirialBuffer);
void pmeConvOneSet(PMEUnit pme_u, EnergyBuffer gpu_e, VirialBuffer gpu_vir)
{
   TINKER_FCALL2(acc0, cu1, pmeConvOneSet, pme_u, gpu_e, gpu_vir);
}

TINKER_FVOID2(acc0, cu1, pmeConvOneSetDlmda, PMEUnit, real*, EnergyBuffer, VirialBuffer, VirialBuffer, real);
void pmeConvOneSetDlmda(PMEUnit pme_u, real* dlgrid, EnergyBuffer gpu_e, VirialBuffer gpu_vir, VirialBuffer dl_vir,
   real wdv)
{
   TINKER_FCALL2(acc0, cu1, pmeConvOneSetDlmda, pme_u, dlgrid, gpu_e, gpu_vir, dl_vir, wdv);
}

TINKER_FVOID2(acc0, cu1, pmeConvDlmda, PMEUnit, PMEUnit, VirialBuffer, VirialBuffer, real);
void pmeConvDlmda(PMEUnit pme_u, PMEUnit dlpme_u, VirialBuffer gpu_vir, VirialBuffer dl_vir, real wdv)
{
   TINKER_FCALL2(acc0, cu1, pmeConvDlmda, pme_u, dlpme_u, gpu_vir, dl_vir, wdv);
}
}

namespace tinker {
TINKER_FVOID2(acc1, cu1, fphiMpole, PMEUnit, real (*)[20]);
void fphiMpole(PMEUnit pme_u, real (*out_fphi)[20])
{
   pmeCheckOrder(pme_u, 5, __func__);
   TINKER_FCALL2(acc1, cu1, fphiMpole, pme_u, out_fphi);
}

TINKER_FVOID2(acc1, cu0, fphiUindOneSet, PMEUnit, real (*)[10], real (*)[20]);
TINKER_FVOID2(acc1, cu1, fphiUind, PMEUnit, real (*)[10], real (*)[10], real (*)[20]);
void fphiUind(PMEUnit pme_u, real (*fdip_phi1)[10], real (*fdip_phi2)[10], real (*fdip_sum_phi)[20])
{
   pmeCheckOrder(pme_u, 5, __func__);
   if (fdip_phi2 == nullptr and not(pltfm_config & Platform::CUDA))
      TINKER_FCALL2(acc1, cu0, fphiUindOneSet, pme_u, fdip_phi1, fdip_sum_phi);
   else
      TINKER_FCALL2(acc1, cu1, fphiUind, pme_u, fdip_phi1, fdip_phi2, fdip_sum_phi);
}

void pmeConvolveFft(PMEUnit pme_u, int nset)
{
   // TODO: store vs. recompute qfac
   if (nset == 2) {
      fftfront(pme_u);
      pmeConv(pme_u);
      fftback(pme_u);
   } else {
      fftfrontOneSet(pme_u);
      pmeConvOneSet(pme_u);
      fftbackOneSet(pme_u);
   }
}

TINKER_FVOID2(acc0, cu1, uindPotential, PMEUnit, const real (*)[3], const real (*)[3]);
void uindPotential(PMEUnit pme_u, const real (*cind)[3], const real (*cinp)[3])
{
   if (pltfm_config & Platform::CUDA) {
      TINKER_FCALL2(acc0, cu1, uindPotential, pme_u, cind, cinp);
      return;
   }
   gridCuind(pme_u, cind, cinp);
   pmeConvolveFft(pme_u, cinp ? 2 : 1);
}

TINKER_FVOID2(acc0, cu1, mpolePotential, PMEUnit, real (*)[10], real (*)[20]);
void mpolePotential(PMEUnit pme_u, real (*fmp)[10], real (*out_fphi)[20])
{
   if (pltfm_config & Platform::CUDA) {
      TINKER_FCALL2(acc0, cu1, mpolePotential, pme_u, fmp, out_fphi);
      return;
   }
   gridMpole(pme_u, fmp);
   pmeConvolveFft(pme_u, 2);
   fphiMpole(pme_u, out_fphi);
}

TINKER_FVOID2(acc1, cu0, fphiUind2, PMEUnit, real (*)[10], real (*)[10]);
TINKER_FVOID2(acc1, cu0, ufieldEwaldRecipSelfP1, const real (*)[3], const real (*)[3], real (*)[3], real (*)[3]);
TINKER_FVOID2(acc0, cu1, ufieldEwaldFphi, PMEUnit, const real (*)[3], const real (*)[3], real (*)[3], real (*)[3]);
void ufieldEwaldFphi(PMEUnit pme_u, const real (*uind)[3], const real (*uinp)[3], real (*field)[3], real (*fieldp)[3])
{
   if (pltfm_config & Platform::CUDA) {
      TINKER_FCALL2(acc0, cu1, ufieldEwaldFphi, pme_u, uind, uinp, field, fieldp);
      return;
   }
   pmeCheckOrder(pme_u, 5, __func__);
   if (uinp) {
      darray::zero(g::q0, n, field, fieldp);
      TINKER_FCALL2(acc1, cu0, fphiUind2, pme_u, fdip_phi1, fdip_phi2);
   } else {
      darray::zero(g::q0, n, field);
      TINKER_FCALL2(acc1, cu0, fphiUindOneSet, pme_u, fdip_phi1, nullptr);
   }
   TINKER_FCALL2(acc1, cu0, ufieldEwaldRecipSelfP1, uind, uinp, field, fieldp);
}
}

namespace tinker {
TINKER_FVOID2(acc1, cu1, rpoleToCmp);
void rpoleToCmp()
{
   TINKER_FCALL2(acc1, cu1, rpoleToCmp);
}

TINKER_FVOID2(acc0, cu1, rpoleToCmpDlmda, bool);
void rpoleToCmpDlmda(bool build_dl)
{
   TINKER_FCALL2(acc0, cu1, rpoleToCmpDlmda, build_dl);
}

TINKER_FVOID2(acc1, cu1, cmpToFmp, PMEUnit, const real (*)[10], real (*)[10]);
void cmpToFmp(PMEUnit pme_u, const real (*cmp)[10], real (*fmp)[10])
{
   TINKER_FCALL2(acc1, cu1, cmpToFmp, pme_u, cmp, fmp);
}

TINKER_FVOID2(acc1, cu1, cuindToFuind, PMEUnit, const real (*)[3], const real (*)[3], real (*)[3], real (*)[3]);
void cuindToFuind(PMEUnit pme_u, const real (*cind)[3], const real (*cinp)[3], real (*fuind)[3], real (*fuinp)[3])
{
   TINKER_FCALL2(acc1, cu1, cuindToFuind, pme_u, cind, cinp, fuind, fuinp);
}

TINKER_FVOID2(acc1, cu1, fphiToCphi, PMEUnit, const real (*)[20], real (*)[10]);
void fphiToCphi(PMEUnit pme_u, const real (*fphi)[20], real (*cphi)[10])
{
   TINKER_FCALL2(acc1, cu1, fphiToCphi, pme_u, fphi, cphi);
}
}
