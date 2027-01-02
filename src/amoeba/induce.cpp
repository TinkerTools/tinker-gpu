#include "ff/amoeba/induce.h"
#include "ff/atom.h"
#include "ff/dlmda.h"
#include "ff/elec.h"
#include "ff/modamoeba.h"
#include "ff/modhippo.h"
#include "ff/nblist.h"
#include "ff/potent.h"
#include "ff/switch.h"
#include "tool/error.h"
#include "tool/externfunc.h"
#include "tool/iofortstr.h"
#include "tool/ioprint.h"
#include "tool/iotext.h"
#include "tool/platform.h"
#include <tinker/detail/inform.hh>
#include <tinker/detail/keys.hh>
#include <tinker/detail/polar.hh>
#include <tinker/detail/polpcg.hh>
#include <tinker/detail/polpot.hh>
#include <tinker/detail/units.hh>
#include <tinker/detail/uprior.hh>

#include <cmath>
#include <string>
#include <utility>
#include <vector>

namespace tinker {
TINKER_FVOID2(acc1, cu0, diagPrecond, const real (*)[3], const real (*)[3], //
   real (*)[3], real (*)[3]);
void diagPrecond(const real (*rsd)[3], const real (*rsdp)[3], real (*zrsd)[3], real (*zrsdp)[3])
{
   TINKER_FCALL2(acc1, cu0, diagPrecond, rsd, rsdp, zrsd, zrsdp);
}

std::array<real, 3> precondPolynomial()
{
   // With x an eigenvalue of T alpha, p(x) = c0 - c1 x + c2 x^2 approximates 1/(1+x). The largest error of (1+x) p(x)
   // over an interval is smallest for the p that makes it a Chebyshev polynomial,
   //    1 - (1+x) p(x) = T3((x-mid)/half) / T3((-1-mid)/half).
   // This interval holds most of the spectrum of water and of proteins. Others from [-0.3,0.8] to [-0.5,1] take the
   // same number of iterations, and p has no root, so the preconditioner is positive definite whatever the spectrum.
   constexpr double lo = -0.4, hi = 0.9;
   constexpr double mid = (hi + lo) / 2, half = (hi - lo) / 2;
   constexpr double at = (-1 - mid) / half;
   constexpr double norm = 1 / ((4 * at * at - 3) * at);
   // the coefficients of x^3, x^2, and x of the right side
   constexpr double t3 = norm * 4 / (half * half * half);
   constexpr double t2 = -3 * mid * t3;
   constexpr double t1 = 3 * mid * mid * t3 - 3 * norm / half;
   // divided by 1+x
   constexpr double p2 = -t3, p1 = -t2 - p2, p0 = -t1 - p1;
   return {(real)p0, (real)-p1, (real)p2};
}

TINKER_FVOID2(acc1, cu0, sparsePrecondApply, const real (*)[3], const real (*)[3], real (*)[3], real (*)[3]);
void sparsePrecondApply(const real (*rsd)[3], const real (*rsdp)[3], real (*zrsd)[3], real (*zrsdp)[3])
{
   TINKER_FCALL2(acc1, cu0, sparsePrecondApply, rsd, rsdp, zrsd, zrsdp);
}

static real (**udalt[])[3] = {&udalt_00, &udalt_01, &udalt_02, &udalt_03, &udalt_04, &udalt_05, &udalt_06, &udalt_07,
   &udalt_08, &udalt_09, &udalt_10, &udalt_11, &udalt_12, &udalt_13, &udalt_14, &udalt_15};
static real (**upalt[])[3] = {&upalt_00, &upalt_01, &upalt_02, &upalt_03, &upalt_04, &upalt_05, &upalt_06, &upalt_07,
   &upalt_08, &upalt_09, &upalt_10, &upalt_11, &upalt_12, &upalt_13, &upalt_14, &upalt_15};

static void markHistorySaved();

TINKER_FVOID2(acc1, cu1, ulspredSaveP1, real (*)[3], real (*)[3], //
   const real (*)[3], const real (*)[3]);
void ulspredSave(const real (*uind)[3], const real (*uinp)[3])
{
   if (not induceHistoryUsable())
      return;
   // a trial is not a step of the dynamics
   if (induceInTrial())
      return;
   markHistorySaved();

   const int pos = nualt % maxualt;
   real(*ud)[3] = *udalt[pos];
   real(*up)[3] = uinp ? *upalt[pos] : nullptr;
   nualt = nualt + 1;
   if (nualt > 2 * maxualt)
      nualt = nualt - maxualt;

   TINKER_FCALL2(acc1, cu1, ulspredSaveP1, ud, up, uind, uinp);
}

TINKER_FVOID2(acc1, cu1, ulspredSum, real (*)[3], real (*)[3]);
TINKER_FVOID2(acc0, cu1, ulspredKeep, real (*)[3], real (*)[3]);
void ulspredSum(real (*uind)[3], real (*uinp)[3])
{
   if (induceGuessGiven()) {
      TINKER_FCALL2(acc0, cu1, ulspredKeep, uind, uinp);
      return;
   }
   if (induceInTrial()) {
      // no time has passed since the last save
      const int pos = (nualt - 1) % maxualt;
      darray::copy(g::q0, n, uind, *udalt[pos]);
      if (uinp)
         darray::copy(g::q0, n, uinp, *upalt[pos]);
      return;
   }
   TINKER_FCALL2(acc1, cu1, ulspredSum, uind, uinp);
}
}

namespace tinker {
namespace {
// The polarization state a solve sees, as polarState() last set it: which
// subsystem is polarizable, and the factor its ligand atoms are scaled by.
struct UHistoryKey
{
   RdtMask mask;
   const int* group;
   real factor;
};
// What decides whether a predictor history may be extrapolated: the state it
// was last saved at, and the energy call that did. And the last call that
// selected it, which decides which of two histories a new state takes.
struct UHistoryMark
{
   UHistoryKey key;
   unsigned long long saved, selected;
};
constexpr UHistoryKey kNoState = {RdtMask::ALL, nullptr, 1};
// The largest change of the factor in one energy call a history survives. A
// lambda particle moves far less in a step, while a lambda window or a Monte
// Carlo lambda move may jump by more, and the extrapolation multiplies a jump
// several times over.
constexpr real kFactorStep = 0.01;

// The second dual topology history, which the globals do not hold.
struct UHistory
{
   real (*ud[16])[3];
   real (*up[16])[3];
   int nualt;
   UHistoryMark mark;
};
UHistory s_other;
UHistoryMark s_mark;          // of the history the globals hold
UHistoryKey s_key = kNoState; // the state of the solves to come
unsigned long long s_serial;  // energy calls that saved to a history
unsigned long long s_epoch;   // the xyz_epoch of the last save
bool s_two = false;           // whether there is a second history
bool s_twoset = false;        // and whether it keeps uinp as well

// Whether two states are the same subsystem, at factors one step apart at most.
bool sameState(const UHistoryKey& a, const UHistoryKey& b)
{
   return a.mask == b.mask and a.group == b.group and std::fabs(a.factor - b.factor) <= kFactorStep;
}

// Whether a history may be extrapolated by a solve at state k in energy call
// `call`: it was last saved at that state, in that call or the one before.
bool extendable(const UHistoryMark& m, const UHistoryKey& k, unsigned long long call)
{
   return sameState(m.key, k) and m.saved + 1 >= call;
}

// the energy call a save would belong to now
unsigned long long currentCall()
{
   return xyz_epoch == s_epoch ? s_serial : s_serial + 1;
}

void swapHistory()
{
   for (int i = 0; i < maxualt; ++i) {
      std::swap(*udalt[i], s_other.ud[i]);
      if (s_twoset)
         std::swap(*upalt[i], s_other.up[i]);
   }
   std::swap(nualt, s_other.nualt);
   std::swap(s_mark, s_other.mark);
}
}

static void markHistorySaved()
{
   if (xyz_epoch != s_epoch) {
      ++s_serial;
      s_epoch = xyz_epoch;
   }
   s_mark.saved = s_serial;
   // the history follows a factor that moves with lambda
   s_mark.key.factor = s_key.factor;
}

void induceHistoryData(RcOp op, bool two_sets)
{
   if (op & RcOp::DEALLOC) {
      if (s_two) {
         // the epolar data routines free whichever history the globals hold
         for (int i = 0; i < maxualt; ++i) {
            darray::deallocate(s_other.ud[i]);
            if (s_twoset)
               darray::deallocate(s_other.up[i]);
         }
      }
      s_other = UHistory{};
      s_mark = UHistoryMark{kNoState, 0, 0};
      s_key = kNoState;
      s_two = false;
      s_twoset = false;
   }

   if (op & RcOp::ALLOC) {
      s_mark = UHistoryMark{kNoState, 0, 0};
      // LSQR keeps fits of its own beside the dipoles, so it gets no second
      // history and dual topology does not predict with it
      if (use_epdt and (polpred == UPred::ASPC or polpred == UPred::GEAR)) {
         s_two = true;
         s_twoset = two_sets;
         s_other = UHistory{};
         for (int i = 0; i < maxualt; ++i) {
            darray::allocate(n, &s_other.ud[i]);
            darray::zero(g::q0, n, s_other.ud[i]);
            if (two_sets) {
               darray::allocate(n, &s_other.up[i]);
               darray::zero(g::q0, n, s_other.up[i]);
            }
         }
         s_other.mark = UHistoryMark{kNoState, 0, 0};
      }
   }
}

void inducePolarState(RdtMask mask, const int* group, real factor)
{
   s_key = {mask, group, factor};
}

void induceSelectHistory()
{
   if (not induceHistoryUsable() or induceHistoryBypassed())
      return;
   // the other history if it was built for this state, or else the staler one,
   // which is not the one that this call has selected for the other state
   const bool other = sameState(s_other.mark.key, s_key) or s_other.mark.selected < s_mark.selected;
   if (s_two and not sameState(s_mark.key, s_key) and other)
      swapHistory();
   if (induceInTrial())
      return;
   s_mark.selected = currentCall();
   if (not extendable(s_mark, s_key, currentCall())) {
      nualt = 0;
      s_mark.key = s_key;
   }
}

bool induceHistoryReady()
{
   if (induceInTrial())
      return nualt > 0 and extendable(s_mark, s_key, currentCall());
   return nualt >= maxualt;
}

void induceForgetHistory()
{
   nualt = 0;
   s_other.nualt = 0;
}

bool induceHistoryUsable()
{
   return polpred != UPred::NONE and (not use_epdt or s_two);
}

int induceLoadHistory(RdtMask mask, real factor)
{
   const UHistoryKey key = {mask, emGroup(), factor};
   if (s_two and not sameState(s_mark.key, key) and sameState(s_other.mark.key, key))
      swapHistory();
   // the next energy call is another one
   return extendable(s_mark, key, s_serial + 1) ? nualt : 0;
}

InducedSnapshot::InducedSnapshot()
{
   // Every buffer is picked by the flags that allocate it, never by its pointer:
   // deallocation leaves the pointers of an earlier system dangling.
   if (not use(Potent::POLAR))
      return;

   // the dipoles, as mpoleData allocates them
   for (auto* s : {&uind, &uinp, &udir, &udirp}) {
      Copy<real[3]> c{s, nullptr};
      darray::allocate(n, &c.copy);
      m_vec.push_back(c);
   }

   // exchange polarization, as expolData allocates them
   if (polpot::use_expol) {
      for (auto* s : {&polinv, &polscale}) {
         Copy<real[3][3]> c{s, nullptr};
         darray::allocate(n, &c.copy);
         m_mat.push_back(c);
      }
   }
}

InducedSnapshot::~InducedSnapshot()
{
   for (auto& c : m_vec)
      darray::deallocate(c.copy);
   for (auto& c : m_mat)
      darray::deallocate(c.copy);
}

void InducedSnapshot::save()
{
   for (auto& c : m_vec)
      darray::copy(g::q0, n, c.copy, *c.src);
   // flat, as mdsave copies them; the 3x3 element type does not flatten const
   for (auto& c : m_mat)
      darray::copy(g::q0, 9 * n, &c.copy[0][0][0], &(*c.src)[0][0][0]);
}

void InducedSnapshot::restore()
{
   for (auto& c : m_vec)
      darray::copy(g::q0, n, *c.src, c.copy);
   for (auto& c : m_mat)
      darray::copy(g::q0, 9 * n, &(*c.src)[0][0][0], &c.copy[0][0][0]);
}
}

namespace tinker {
TINKER_FVOID2(acc1, cu1, induceMutualPcg1, real (*)[3], real (*)[3]);
static void induceMutualPcg1(real (*uind)[3], real (*uinp)[3])
{
   TINKER_FCALL2(acc1, cu1, induceMutualPcg1, uind, uinp);
}

UPred polarPredictor()
{
   bool pred = uprior::use_pred;
   std::string name = FstrView(uprior::polpred).trim();

   // The Fortran reader turns prediction off for free energy perturbation and
   // for the adaptive lambda bias methods, so that their trial energies cannot
   // enter the history, and for dual topology polarization (predict.f). Here
   // no trial solve saves to the history (InducedTrial), and each history is
   // extrapolated only for the subsystem it was built for and where lambda did
   // not jump (induceSelectHistory), so the dynamics keeps it.
   const bool trials = use_fep or use_ost or use_abf or use_meta;
   if ((trials or use_epdt) and (rc_flag & calc::md)) {
      for (int i = 0; i < keys::nkey; ++i) {
         FstrView record = keys::keyline[i];
         auto vs = Text::split(record.trim());
         if (vs.empty())
            continue;
         std::string keyword = vs[0];
         Text::upcase(keyword);
         if (keyword != "POLAR-PREDICT")
            continue;
         name = vs.size() > 1 ? vs[1] : "ASPC";
         Text::upcase(name);
         pred = (name != "IEL");
      }
   }

   if (not pred)
      return UPred::NONE;
   if (name == "ASPC")
      return UPred::ASPC;
   if (name == "GEAR")
      return UPred::GEAR;
   if (name != "LSQR")
      TINKER_THROW(format("POLAR-PREDICT %s is not supported; only ASPC, GEAR and LSQR are.", name));
   return UPred::LSQR;
}

void inducePrint(const real (*ud)[3])
{
   if (inform::debug and use(Potent::POLAR)) {
      std::vector<double> uindbuf;
      uindbuf.resize(3 * n);
      darray::copyout(g::q0, n, uindbuf.data(), ud);
      waitFor(g::q0);
      bool header = true;
      for (int i = 0; i < n; ++i) {
         if (polar::polarity[i] != 0) {
            if (header) {
               header = false;
               print(stdout, "\n Induced Dipole Moments (Debye) :\n");
               print(stdout, "\n    Atom %1$13s X %1$10s Y %1$10s Z %1$9s Total\n\n", "");
            }
            double u1 = uindbuf[3 * i];
            double u2 = uindbuf[3 * i + 1];
            double u3 = uindbuf[3 * i + 2];
            double unorm = std::sqrt(u1 * u1 + u2 * u2 + u3 * u3);
            u1 *= units::debye;
            u2 *= units::debye;
            u3 *= units::debye;
            unorm *= units::debye;
            print(stdout, "%8d     %13.4f%13.4f%13.4f %13.4f\n", i + 1, u1, u2, u3, unorm);
         }
      }
   }
}

void induceFinish(const real (*ud)[3], const real (*up)[3])
{
   if (not induceFailed()) {
      ulspredSave(ud, up);
      inducePrint(ud);
   }
}

void induce(real (*ud)[3], real (*up)[3])
{
   induceSelectHistory();
   induceMutualPcg1(ud, up);
   induceFinish(ud, up);
}
}
