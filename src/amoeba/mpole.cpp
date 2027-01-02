#include "ff/amoeba/emdt.h"
#include "ff/amoeba/empole.h"
#include "ff/amoeba/mpolestate.h"
#include "ff/atom.h"
#include "ff/dlmda.h"
#include "ff/elec.h"
#include "ff/hippo/cflux.h"
#include "ff/hippo/erepel.h"
#include "ff/modamoeba.h"
#include "ff/modhippo.h"
#include "ff/pme.h"
#include "ff/potent.h"
#include "ff/pyramid.h"
#include "tool/darray.h"
#include "tool/externfunc.h"
#include <tinker/detail/mplpot.hh>

#include <cassert>
#include <utility>

namespace tinker {
TINKER_FVOID2(acc1, cu1, torque, int, grad_prec*, grad_prec*, grad_prec*);
void torque(int vers, grad_prec* dx, grad_prec* dy, grad_prec* dz)
{
   TINKER_FCALL2(acc1, cu1, torque, vers, dx, dy, dz);
   // the pyramid sites: their torques, and the derivatives with u that
   // follow the torques
   pyramidForce(vers, false, dx, dy, dz, trqx, trqy, trqz, vir_trq);
}

TINKER_FVOID2(acc1, cu1, torque, int, grad_prec*, grad_prec*, grad_prec*, const real*, const real*,
   const real*, VirialBuffer);
void torque(int vers, grad_prec* dx, grad_prec* dy, grad_prec* dz, const real* tqx, const real* tqy,
   const real* tqz, VirialBuffer vbuf, bool dl)
{
   TINKER_FCALL2(acc1, cu1, torque, vers, dx, dy, dz, tqx, tqy, tqz, vbuf);
   pyramidForce(vers, dl, dx, dy, dz, tqx, tqy, tqz, vbuf);
}

void torqueVirial(std::initializer_list<virial_prec*> out)
{
   virial_prec v[9];
   virialReduce(v, vir_trq);
   for (virial_prec* vir : out)
      for (int iv = 0; iv < 9; ++iv)
         vir[iv] += v[iv];
}

// What the shared multipole buffers were last built from. A helper below skips
// its kernel when the inputs it would read are the ones it read last time.
namespace {
constexpr unsigned long long NEVER = ~0ull;

// Serial of the contents of pole, advanced by every write to it.
unsigned long long pole_serial = 1;
// The lambda mpoleScale() last scaled pole to, the ligand it charged there,
// and the contents it produced. chkpole inverts pole and poleorig together, so
// it keeps the relation.
double pole_lmda = 0;
RdtMask pole_lmda_mask = RdtMask::LIGA;
unsigned long long pole_lmda_serial = 0;

// The epoch and contents of the last charge flux applied to pole; chkpole
// inverts the y components only, so it keeps the monopoles the flux wrote.
unsigned long long flux_epoch = NEVER, flux_serial = 0;
// The contents of pole the flux was first applied to. The flux rewrites the
// monopoles alone, from their scaled values, so applying it again keeps this.
unsigned long long flux_base_serial = 0;

// Epoch at which chkpole last ran; its result is recorded in zaxis.
unsigned long long chk_epoch = NEVER;

enum class RpoleSrc
{
   NONE,   // nothing recorded; no request carries it, so it never matches
   POLE,   // rotpole(false), from pole
   ORIG,   // rotpole(true), from poleorig
   MASKED, // rotpoleState(), from poleorig
};

struct RpoleKey
{
   RpoleSrc src = RpoleSrc::NONE;
   RdtMask mask = RdtMask::ALL;
   const int* group = nullptr;
   unsigned long long epoch = NEVER, pole = 0;

   bool operator==(const RpoleKey& k) const
   {
      return src == k.src and mask == k.mask and group == k.group and epoch == k.epoch and pole == k.pole;
   }
};
RpoleKey rpole_key;
unsigned long long rpole_serial = 1;

// cmp is a function of rpole alone, or with dlmda also of the lambda scale,
// which follows the leg's charging ligand; dl adds dlcmp without changing cmp.
struct CmpKey
{
   bool valid = false, dlmda = false, dl = false;
   double lmda = 0;
   RdtMask charge = RdtMask::LIGA;
   const int* group = nullptr;
   unsigned long long rpole = 0;
};
CmpKey cmp_key;
// Serial of the contents of cmp. Every write takes the next one of cmp_last,
// which goes on for both copies.
unsigned long long cmp_serial = 1, cmp_last = 1;

// fmp, fphi and cphi hold the reciprocal space potential of the cmp with this
// serial, gathered at this epoch on a PME grid with these parameters. With vir,
// vir_m holds the virial of the same convolution: every convolution into vir_m
// zeroes it first and produces fphi, so the two are always of one convolution.
struct FphiKey
{
   bool valid = false, vir = false;
   unsigned long long cmp = 0, epoch = NEVER;
   PME::Params params{0, 0, 0, 0, 0};
};
FphiKey fphi_key;

// The second copy, and its keys.
struct MpoleCopy
{
   bool on;
   real (*cmp)[10], (*fmp)[10], (*cphi)[10], (*fphi)[20];
   VirialBuffer vir_m;
   CmpKey cmp_key;
   unsigned long long cmp_serial;
   FphiKey fphi_key;
};
MpoleCopy other;

// Whether the term that last called mpoleBegin() computes the virial, so that
// the polarization direct field also needs the convolution virial in vir_m.
bool recip_vir = false;
}

void mpoleStateReset()
{
   ++pole_serial;
   chk_epoch = NEVER;
   rpole_key = RpoleKey();
   cmp_key = CmpKey();
   cmp_serial = ++cmp_last;
   fphi_key = FphiKey();
   other.cmp_key = CmpKey();
   other.fphi_key = FphiKey();
}

void mpoleCopyData(RcOp op, bool on)
{
   if (op & RcOp::DEALLOC) {
      if (other.on) {
         darray::deallocate(other.cmp, other.fmp, other.cphi, other.fphi);
         if (other.vir_m)
            darray::deallocate(other.vir_m);
      }
      other = MpoleCopy();
   }

   if ((op & RcOp::ALLOC) and on) {
      darray::allocate(n, &other.cmp, &other.fmp, &other.cphi, &other.fphi);
      if (rc_flag & calc::virial)
         darray::allocate(bufferSize(), &other.vir_m);
      other.on = true;
   }
}

void mpoleSwapCopy()
{
   assert(other.on);
   std::swap(cmp, other.cmp);
   std::swap(fmp, other.fmp);
   std::swap(cphi, other.cphi);
   std::swap(fphi, other.fphi);
   std::swap(vir_m, other.vir_m);
   std::swap(cmp_key, other.cmp_key);
   std::swap(cmp_serial, other.cmp_serial);
   std::swap(fphi_key, other.fphi_key);
}

void mpoleCmpClobbered()
{
   cmp_key.valid = false;
   cmp_serial = ++cmp_last;
   fphi_key.valid = false;
}

void mpoleFluxApplied()
{
   if (pole_serial != flux_serial)
      flux_base_serial = pole_serial;
   flux_epoch = xyz_epoch;
   flux_serial = ++pole_serial;
}

bool mpoleFluxCurrent()
{
   return flux_epoch == xyz_epoch and flux_serial == pole_serial;
}

void mpoleFphiProduced(PMEUnit u, bool vir)
{
   fphi_key.valid = true;
   fphi_key.vir = vir;
   fphi_key.cmp = cmp_serial;
   fphi_key.epoch = xyz_epoch;
   fphi_key.params = u->getParams();
}

bool mpoleFphiCurrent(PMEUnit u, bool need_vir)
{
   return fphi_key.valid and cmp_key.valid and fphi_key.cmp == cmp_serial and fphi_key.epoch == xyz_epoch
      and *u == fphi_key.params and (fphi_key.vir or not need_vir);
}

bool mpoleRecipVirial()
{
   return recip_vir;
}

TINKER_FVOID2(acc1, cu1, chkpole, real (*)[MPL_TOTAL], real (*)[MPL_TOTAL], real (*)[MPL_TOTAL]);
void chkpole()
{
   if (chk_epoch == xyz_epoch)
      return;
   // zaxis records one inversion per site for every copy of the multipoles, so
   // all the copies in use are inverted together, as chkpole.f does.
   auto* pole_used = (use(Potent::MPOLE) or use(Potent::POLAR)) ? pole : nullptr;
   auto* repole_used = use(Potent::REPULS) ? repole : nullptr;
   auto* poleorig_used = usePoleorig() ? poleorig : nullptr;
   TINKER_FCALL2(acc1, cu1, chkpole, pole_used, poleorig_used, repole_used);
   chk_epoch = xyz_epoch;
   // pole may have been inverted, and whatever was rotated from it with it;
   // poleorig was inverted along with it, so a scaled pole stays scaled.
   const bool scaled = pole_serial == pole_lmda_serial;
   const bool flux = flux_serial == pole_serial;
   ++pole_serial;
   if (scaled)
      pole_lmda_serial = pole_serial;
   if (flux)
      flux_serial = pole_serial;
   rpole_key = RpoleKey();
}

TINKER_FVOID2(acc1, cu1, mpoleScale, const int*, GrpScale);
TINKER_FVOID2(acc1, cu1, mpoleScaleChgpen, const int*, GrpScale, bool, bool);
void mpoleScale(double lmda, bool flux_follows)
{
   // For a caller that applies the charge flux next, a pole that was scaled
   // and then given the flux is as good as the scaled one: the flux rewrites
   // the monopoles it changed. Scaling it again would only make the caller
   // redo the flux and everything built from pole since.
   bool scaled = pole_serial == pole_lmda_serial;
   if (flux_follows and pole_serial == flux_serial and flux_base_serial == pole_lmda_serial)
      scaled = true;
   // The active leg of a staged relative schedule picks the ligand that
   // charges, so the same lambda on another leg is another state.
   if (lmda == pole_lmda and chargeMask() == pole_lmda_mask and scaled)
      return;
   const GrpScale sc = grpScale(lmda);
   TINKER_FCALL2(acc1, cu1, mpoleScale, emGroup(), sc);
   pyramidScale(emGroup(), sc.s[1], sc.s[2]);
   // the charge penetration and flux parameters altelec and altpolr scale
   // along with the multipoles; the flux parameters themselves stay unscaled
   const bool chgpen = mplpot::use_chgpen, cflux = use(Potent::CHGFLX);
   if (chgpen or cflux) {
      TINKER_FCALL2(acc1, cu1, mpoleScaleChgpen, emGroup(), sc, chgpen, cflux);
      if (cflux)
         cfluxGroupScale(sc);
   }
   pole_lmda = lmda;
   pole_lmda_mask = chargeMask();
   pole_lmda_serial = ++pole_serial;
}

static RpoleKey poleKey()
{
   RpoleKey k;
   k.src = RpoleSrc::POLE;
   k.epoch = xyz_epoch;
   k.pole = pole_serial;
   return k;
}

static RpoleKey origKey()
{
   RpoleKey k;
   k.src = RpoleSrc::ORIG;
   k.epoch = xyz_epoch;
   // rotpole(true) adds the flux change, so it is redone once the flux of
   // these coordinates is.
   if (use(Potent::CHGFLX))
      k.pole = flux_epoch;
   return k;
}

static RpoleKey stateKey(RdtMask mask, const int* group)
{
   RpoleKey k;
   k.src = RpoleSrc::MASKED;
   k.mask = mask;
   k.group = group;
   k.epoch = xyz_epoch;
   // as origKey(): the active sites carry the flux change
   if (use(Potent::CHGFLX))
      k.pole = flux_epoch;
   return k;
}

TINKER_FVOID2(acc1, cu1, rotpole, bool);
TINKER_FVOID2(acc1, cu1, rotpoleState, RdtMask, const int*);
static void ensureRpole(const RpoleKey& k)
{
   assert(k.src != RpoleSrc::NONE);
   if (k == rpole_key)
      return;
   if (k.src == RpoleSrc::MASKED) {
      TINKER_FCALL2(acc1, cu1, rotpoleState, k.mask, k.group);
      pyramidRotate(PyrSrc::MASKED, k.group, k.mask);
   } else {
      TINKER_FCALL2(acc1, cu1, rotpole, k.src == RpoleSrc::ORIG);
      pyramidRotate(k.src == RpoleSrc::ORIG ? PyrSrc::ORIG : PyrSrc::POLE);
   }
   rpole_key = k;
   ++rpole_serial;
}

// With do_dlmda, cmp is lambda scaled, and build_dl also fills dlcmp (d cmp / d
// lambda), which only a version carrying a lambda derivative reads.
static void ensureCmp(bool do_dlmda, bool build_dl)
{
   const CmpKey& c = cmp_key;
   const bool current = c.valid and c.rpole == rpole_serial and c.dlmda == do_dlmda
      and (not do_dlmda
         or (c.lmda == elam and c.charge == chargeMask() and c.group == emGroup() and (c.dl or not build_dl)));
   if (current)
      return;
   if (do_dlmda)
      rpoleToCmpDlmda(build_dl);
   else
      rpoleToCmp();
   cmp_serial = ++cmp_last;
   cmp_key.valid = true;
   cmp_key.dlmda = do_dlmda;
   cmp_key.dl = build_dl;
   cmp_key.lmda = do_dlmda ? elam : 0;
   cmp_key.charge = chargeMask();
   cmp_key.group = do_dlmda ? emGroup() : nullptr;
   cmp_key.rpole = rpole_serial;
}

static void ensurePme(bool do_dlmda, bool build_dl)
{
   if (not useEwald())
      return;
   ensureCmp(do_dlmda, build_dl);
}

void mpoleBegin(int vers, bool zero_vir_trq)
{
   recip_vir = vir_m and (vers & calc::virial);
   if (vers & calc::grad) {
      darray::zero(g::q0, n, trqx, trqy, trqz);
      pyramidZero(false);
      if (lmdaDerivVers(vers, edlmdaActive() or pdlmdaActive()) & (calc::grad_dlmda | calc::virial_dlmda)) {
         darray::zero(g::q0, n, dltrqx, dltrqy, dltrqz);
         pyramidZero(true);
      }
   }
   if (zero_vir_trq and (vers & calc::virial))
      darray::zero(g::q0, bufferSize(), vir_trq);
   chkpole();
}

void mpoleUsePole(bool cmp_current)
{
   ensureRpole(poleKey());
   if (not cmp_current)
      ensurePme(false, false);
}

void mpoleUseOrig(bool build_dl)
{
   ensureRpole(origKey());
   ensurePme(true, build_dl);
}

void mpoleUseState(RdtMask mask, const int* group)
{
   ensureRpole(stateKey(mask, group));
   ensurePme(false, false);
}

TINKER_FVOID2(acc0, cu1, mpoleMasked, RdtMask, const int*, const real (*)[10], const real (*)[10], real (*)[10],
   real (*)[10]);
TINKER_FVOID2(acc0, cu1, mpolePotential2, PMEUnit, const real (*)[10], const real (*)[10], real (*)[20], real (*)[20],
   bool&);
void mpoleUseStates(const RdtMask (&mask)[2], const int* group)
{
   assert(other.on and useEwald());
   const PMEUnit pu = ppme_unit;
   mpoleUseState(mask[1], group);
   cmpToFmp(pu, cmp, fmp);
   TINKER_FCALL2(acc0, cu1, mpoleMasked, mask[0], group, cmp, fmp, other.cmp, other.fmp);
   other.cmp_serial = ++cmp_last;
   other.cmp_key = CmpKey();
   other.cmp_key.valid = true; // not made from rpole

   // the virial of the convolution is that of one state
   bool done = false;
   if (not recip_vir)
      TINKER_FCALL2(acc0, cu1, mpolePotential2, pu, other.fmp, fmp, other.fphi, fphi, done);
   if (not done)
      return;
   for (int k = 0; k < 2; ++k) {
      fphiToCphi(pu, fphi, cphi);
      mpoleFphiProduced(pu, false);
      mpoleSwapCopy();
   }
}

real* mpoleCore()
{
   return rpole_key.src == RpoleSrc::MASKED ? pcorest : pcore;
}

real* mpoleVal()
{
   return rpole_key.src == RpoleSrc::MASKED ? pvalst : pval;
}

void mpoleInit(int vers, bool do_dlmda)
{
   mpoleBegin(vers);
   if (do_dlmda) {
      mpoleUseOrig(lmdaDerivVers(vers, edlmdaActive()) & calc::dlmda);
   } else {
      mpoleUsePole();
   }
}

void mpoleEnsureElec(bool flux_follows)
{
   // A polarization state at plam leaves pole scaled there.
   if (usePoleorig())
      mpoleScale(elam, flux_follows);
}

void mpoleEnsurePhysical()
{
   // the energy of dual topology has the multipoles of the coupled state at its weight
   if (use_emdt) {
      DtPass pass[2];
      dtPasses(pass);
      mpoleScale(pass[1].wa);
   } else {
      mpoleEnsureElec();
   }
   if (use(Potent::CHGFLX))
      alterchg();
   chkpole();
   ensureRpole(poleKey());
}
}
