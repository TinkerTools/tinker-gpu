#include "ff/amoeba/induce.h"
#include "ff/atom.h"
#include "ff/box.h"
#include "ff/dlmda.h"
#include "ff/elec.h"
#include "ff/energy.h"
#include "ff/hippo/induce.h"
#include "ff/image.h"
#include "ff/modamoeba.h"
#include "ff/modhippo.h"
#include "ff/nblist.h"
#include "ff/pme.h"
#include "ff/potent.h"
#include "ff/spatial.h"
#include "ff/switch.h"
#include "md/integrator.h"
#include "md/misc.h"
#include "md/pq.h"
#include "seq/pair_field_chgpen.h"
#include "seq/pairfieldaplus.h"
#include "tool/darray.h"
#include "tool/error.h"
#include "tool/iofortstr.h"
#include "tool/platform.h"

#include "test.h"
#include "testrt.h"

#include <tinker/detail/bath.hh>
#include <tinker/detail/bound.hh>
#include <tinker/detail/mplpot.hh>
#include <tinker/detail/polpcg.hh>
#include <tinker/detail/polpot.hh>
#include <tinker/detail/potent.hh>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

// Tests of what an induced dipole solve may touch (src/inducewiggle.cpp): its
// starting guess, what becomes of a solve that runs out of iterations, and a
// trial that puts the induced dipoles back and leaves the predictor history alone.

using namespace tinker;

namespace {
// induceGuess() reads these, and Catch2 randomizes the case order.
struct GuessScope
{
   UPred pred;
   int nu, maxu, guess, polar;
   bool epdt;

   GuessScope()
      : pred(polpred)
      , nu(nualt)
      , maxu(maxualt)
      , guess(polpcg::pcgguess)
      , polar(potent::use_polar)
      , epdt(use_epdt)
   {}

   ~GuessScope()
   {
      polpred = pred;
      nualt = nu;
      maxualt = maxu;
      polpcg::pcgguess = guess;
      potent::use_polar = polar;
      use_epdt = epdt;
   }
};

void setGuess(UPred pred, bool full, bool epdt, bool pcgguess)
{
   polpred = pred;
   maxualt = 16;
   nualt = full ? 16 : 15;
   use_epdt = epdt;
   polpcg::pcgguess = pcgguess;
}
}

TEST_CASE("INDUCE-guess-table", "[ff][induce][L2]")
{
   GuessScope scope;
   // No system is loaded, so a trial here must find no dipoles to save.
   potent::use_polar = 0;
   REQUIRE_FALSE(induceHistoryBypassed());

   // the predictor, once its history is full
   for (bool pcgguess : {false, true}) {
      setGuess(UPred::ASPC, true, false, pcgguess);
      REQUIRE(induceGuess() == UGuess::PREDICT);
      setGuess(UPred::GEAR, true, false, pcgguess);
      REQUIRE(induceGuess() == UGuess::PREDICT);
   }

   // a predictor that has to be passed over falls back on the direct guess,
   // whatever PCG-GUESS says
   setGuess(UPred::ASPC, false, false, false);
   REQUIRE(induceGuess() == UGuess::DIRECT);
   nualt = 0;
   REQUIRE(induceGuess() == UGuess::DIRECT);

   // dual topology never predicts, and no predictor leaves PCG-GUESS to choose
   setGuess(UPred::ASPC, true, true, true);
   REQUIRE(induceGuess() == UGuess::DIRECT);
   setGuess(UPred::ASPC, true, true, false);
   REQUIRE(induceGuess() == UGuess::ZERO);
   setGuess(UPred::NONE, true, false, true);
   REQUIRE(induceGuess() == UGuess::DIRECT);
   setGuess(UPred::NONE, true, false, false);
   REQUIRE(induceGuess() == UGuess::ZERO);

   // a trial bypasses the history only when asked to, and only while it lasts
   setGuess(UPred::ASPC, true, false, false);
   {
      InducedTrial trial(InducedTrial::History::USE);
      REQUIRE(induceInTrial());
      REQUIRE_FALSE(induceHistoryBypassed());
      // trials do not nest, and the attempt leaves this one as it was
      REQUIRE_THROWS_WITH(InducedTrial(InducedTrial::History::BYPASS), Catch::Matchers::ContainsSubstring("Nest"));
      REQUIRE(induceInTrial());
      REQUIRE_FALSE(induceHistoryBypassed());
   }
   REQUIRE_FALSE(induceInTrial());
   {
      // or while it is told to
      InducedTrial trial(InducedTrial::History::START);
      REQUIRE_FALSE(induceHistoryBypassed());
      trial.bypass();
      REQUIRE(induceHistoryBypassed());
   }
   REQUIRE_FALSE(induceHistoryBypassed());
   {
      InducedTrial trial(InducedTrial::History::BYPASS);
      REQUIRE(induceHistoryBypassed());
      REQUIRE(induceGuess() == UGuess::DIRECT);
      // accepting a trial keeps its dipoles, not its bypass
      trial.accept();
      REQUIRE(induceGuess() == UGuess::DIRECT);
   }
   REQUIRE_FALSE(induceHistoryBypassed());
   REQUIRE(induceGuess() == UGuess::PREDICT);

   // without a predictor a bypassing trial changes nothing
   setGuess(UPred::NONE, true, false, false);
   {
      InducedTrial trial(InducedTrial::History::BYPASS);
      REQUIRE(induceGuess() == UGuess::ZERO);
   }
}

namespace {
const int kMd = calc::xyz | calc::vel | calc::mass | calc::energy | calc::grad | calc::md | calc::virial;
const int kNoMd = calc::xyz | calc::mass | calc::energy | calc::grad | calc::virial;

// A system under test/file, set up from a key file of the free energy
// perturbation tests with the lambda mode left or switched off.
struct System
{
   const char* key;
   const char* xyz;
   const char* prm;
};
// Two AMOEBA water molecules in a small water box, with mutual polarization
// and the ASPC predictor.
const System kWater = {"fep/window.key", "mutate/water2.xyz", "commit_6fe8e913/water03.prm"};
// HIPPO dimethylsulfoxide, which keeps the one set of induced dipoles.
const System kHippo = {"fep/hippo.key", "dmso/dmso.xyz", "hippo/hippo19.prm"};
// A sodium ion and a water molecule with exchange polarization.
const System kExpol = {"expol/expol.key", "expol/Nawater.xyz", "expol/expol.prm"};

struct Setup
{
   TestLmdaFlagReset lmdaReset;
   std::string xyz;
   const char* argv[4];
   // prterr writes the coordinates here before a solver throws
   TestRemoveFileOnExit ferr;
   TestFile fxyz, fkey, fprm;
   TestSession session;

   Setup(int rc, const std::string& keyextra = "", const System& sys = kWater)
      : xyz(testBaseName(sys.xyz))
      , argv{"dummy", xyz.c_str(), "-k", "induce.key"}
      , ferr(xyz.substr(0, xyz.rfind('.')) + ".err")
      , fxyz(std::string(TINKER9_DIRSTR "/test/file/") + sys.xyz)
      , fkey(std::string(TINKER9_DIRSTR "/test/file/") + sys.key, "induce.key",
           "\nlambda-mode none\nintegrator verlet\n" + keyextra)
      , fprm(std::string(TINKER9_DIRSTR "/test/file/") + sys.prm)
      , session(4, argv)
   {
      testMdInit(298., 0.);
      rc_flag = rc;
      session.init();
   }
};

std::vector<pos_prec> grab1(const pos_prec* dev)
{
   std::vector<pos_prec> v(n);
   darray::copyout(g::q0, n, v.data(), dev);
   waitFor(g::q0);
   return v;
}

std::vector<real> grab3(const real (*dev)[3])
{
   std::vector<real> v(3 * n);
   darray::copyout(g::q0, n, reinterpret_cast<real (*)[3]>(v.data()), dev);
   waitFor(g::q0);
   return v;
}

// Moves every atom by a hundredth of an Angstrom, differently at each step.
void nudge(int step)
{
   std::vector<pos_prec> xb = grab1(xpos);
   for (int i = 0; i < n; ++i)
      xb[i] += 0.01 * ((i + step) % 3 - 1);
   darray::copyin(g::q0, n, xpos, xb.data());
   waitFor(g::q0);
   copyPosToXyz(true);
}

// Fills the predictor history, as a run of dynamics steps would.
void fillHistory()
{
   REQUIRE(use(Potent::POLAR));
   REQUIRE(polpred == UPred::ASPC);
   REQUIRE(maxualt == 16);
   for (int step = 0; step < 19; ++step) {
      nudge(step);
      energy(calc::v1);
   }
   REQUIRE(nualt >= maxualt);
   REQUIRE(induceGuess() == UGuess::PREDICT);
}

real (**const kUd[])[3] = {&udalt_00, &udalt_01, &udalt_02, &udalt_03, &udalt_04, &udalt_05, &udalt_06, &udalt_07,
   &udalt_08, &udalt_09, &udalt_10, &udalt_11, &udalt_12, &udalt_13, &udalt_14, &udalt_15};
real (**const kUp[])[3] = {&upalt_00, &upalt_01, &upalt_02, &upalt_03, &upalt_04, &upalt_05, &upalt_06, &upalt_07,
   &upalt_08, &upalt_09, &upalt_10, &upalt_11, &upalt_12, &upalt_13, &upalt_14, &upalt_15};

// The induced dipoles and the whole predictor history.
struct Induced
{
   std::vector<real> uind, uinp, udir, udirp;
   int nualt;
   std::vector<std::vector<real>> slots, pslots;

   Induced()
      : uind(grab3(tinker::uind))
      , uinp(grab3(tinker::uinp))
      , udir(grab3(tinker::udir))
      , udirp(grab3(tinker::udirp))
      , nualt(tinker::nualt)
   {
      for (int i = 0; i < maxualt; ++i) {
         slots.push_back(grab3(*kUd[i]));
         pslots.push_back(grab3(*kUp[i]));
      }
   }
};

bool sameBits(const std::vector<real>& a, const std::vector<real>& b)
{
   return a.size() == b.size() and std::memcmp(a.data(), b.data(), a.size() * sizeof(real)) == 0;
}

bool sameDipoles(const Induced& a, const Induced& b)
{
   return sameBits(a.uind, b.uind) and sameBits(a.uinp, b.uinp) and sameBits(a.udir, b.udir)
      and sameBits(a.udirp, b.udirp);
}

bool sameHistory(const Induced& a, const Induced& b)
{
   if (a.nualt != b.nualt or a.slots.size() != b.slots.size())
      return false;
   for (size_t i = 0; i < a.slots.size(); ++i)
      if (not sameBits(a.slots[i], b.slots[i]) or not sameBits(a.pslots[i], b.pslots[i]))
         return false;
   return true;
}
}

namespace {
// The RMS difference of b from a, relative to the RMS of a. The atoms in \c skip do not count.
double relativeRms(const std::vector<real>& a, const std::vector<real>& b, const std::vector<int>& skip = {})
{
   double d2 = 0, a2 = 0;
   for (size_t k = 0; k < a.size(); ++k) {
      if (std::count(skip.begin(), skip.end(), (int)(k / 3) % n))
         continue;
      d2 += std::pow((double)b[k] - a[k], 2);
      a2 += std::pow((double)a[k], 2);
   }
   REQUIRE(a2 > 0);
   return std::sqrt(d2 / a2);
}
}

#if TINKER_GPULANG_CUDA
namespace {
UfieldModel pairListModel()
{
   if (polpot::use_tholed)
      return UfieldModel::APLUS;
   return mplpot::use_chgpen ? UfieldModel::HIPPO : UfieldModel::AMOEBA;
}

// One set of dipoles after the other, of the model at hand.
std::vector<real> grabSets(real (*a)[3], real (*ap)[3])
{
   std::vector<real> v = grab3(a);
   if (pairListModel() == UfieldModel::AMOEBA) {
      const std::vector<real> vp = grab3(ap);
      v.insert(v.end(), vp.begin(), vp.end());
   }
   return v;
}

template <class T>
std::vector<T> grab(int count, const T* dev)
{
   std::vector<T> v(count);
   darray::copyout(g::q0, count, v.data(), dev);
   waitFor(g::q0);
   return v;
}

// The pairs of atoms and the parameters of the mutual field at hand, on the host.
class AllPairs
{
private:
   UfieldModel model;
   std::vector<real> x, y, z, damp, thole;
   std::vector<int> jp, grp;
   std::vector<std::vector<std::pair<int, real>>> scaled; // of an atom, those with a larger number

   template <class ETYP>
   void pair(int i, int k, real r2, real xr, real yr, real zr, real scale, const std::vector<real>& u, real aewald,
      std::vector<double>& f) const
   {
      const real pga = thole.empty() ? 0 : thole[njpolar * jp[i] + jp[k]];
      const real *ui = &u[3 * i], *uk = &u[3 * k];
      real3 fi[2] = {}, fk[2] = {};
      if (model == UfieldModel::AMOEBA) {
         const real *pi = &u[3 * (n + i)], *pk = &u[3 * (n + k)];
         pair_ufield<ETYP>(r2, xr, yr, zr, scale, ui[0], ui[1], ui[2], pi[0], pi[1], pi[2], damp[i], pga, uk[0], uk[1],
            uk[2], pk[0], pk[1], pk[2], damp[k], aewald, fi[0], fi[1], fk[0], fk[1]);
      } else if (model == UfieldModel::APLUS) {
         pair_ufield_aplus<ETYP>(r2, xr, yr, zr, scale, ui[0], ui[1], ui[2], damp[i], pga, uk[0], uk[1], uk[2], damp[k],
            aewald, fi[0].x, fi[0].y, fi[0].z, fk[0].x, fk[0].y, fk[0].z);
      } else {
         pair_ufield_chgpen<ETYP>(r2, xr, yr, zr, scale, ui[0], ui[1], ui[2], 0, 0, damp[i], uk[0], uk[1], uk[2], 0, 0,
            damp[k], aewald, fi[0].x, fi[0].y, fi[0].z, fk[0].x, fk[0].y, fk[0].z);
      }
      for (size_t j = 0; j < f.size() / (3 * n); ++j) {
         double *gi = &f[3 * (j * n + i)], *gk = &f[3 * (j * n + k)];
         gi[0] += fi[j].x, gi[1] += fi[j].y, gi[2] += fi[j].z;
         gk[0] += fk[j].x, gk[1] += fk[j].y, gk[2] += fk[j].z;
      }
   }

public:
   AllPairs()
      : model(pairListModel())
      , x(grab(n, tinker::x))
      , y(grab(n, tinker::y))
      , z(grab(n, tinker::z))
      , damp(grab(n, model == UfieldModel::HIPPO ? palpha : pdamp))
      , scaled(n)
   {
      const bool hippo = model == UfieldModel::HIPPO;
      if (not hippo) {
         jp = grab(n, jpolar);
         thole = grab(njpolar * njpolar, thlval);
      }
      if (elecDeadGroups())
         grp = grab(n, elecDeadGroups());
      const int nex = hippo ? nmdwexclude : nuexclude;
      std::vector<int> ex(2 * nex);
      darray::copyout(g::q0, nex, reinterpret_cast<int(*)[2]>(ex.data()), hippo ? mdwexclude : uexclude);
      std::vector<real> sc(3 * nex);
      if (hippo)
         darray::copyout(g::q0, nex, reinterpret_cast<real(*)[3]>(sc.data()), mdwexclude_scale);
      else
         darray::copyout(g::q0, nex, sc.data(), uexclude_scale);
      waitFor(g::q0);
      for (int e = 0; e < nex; ++e)
         scaled[std::min(ex[2 * e], ex[2 * e + 1])].push_back(
            {std::max(ex[2 * e], ex[2 * e + 1]), hippo ? sc[3 * e + 2] : sc[e]});
   }

   // The atoms of the pairs that overlap. A box that shrinks around its atoms makes such pairs, and single precision
   // has few digits of their separation.
   std::vector<int> overlapping() const
   {
      std::vector<int> v;
      for (int i = 0; i < n; ++i)
         for (int k = i + 1; k < n; ++k) {
            real xr = x[k] - x[i], yr = y[k] - y[i], zr = z[k] - z[i];
            if (image2(xr, yr, zr) < 0.25)
               v.insert(v.end(), {i, k});
         }
      return v;
   }

   // The field of the dipoles u from the pairs within off, in real space with Ewald.
   std::vector<real> field(const std::vector<real>& u, real off, bool ewald) const
   {
      const real aewald = ewald ? ppme_unit->aewald : 0;
      std::vector<double> f(u.size(), 0);
      for (int i = 0; i < n; ++i)
         for (int k = i + 1; k < n; ++k) {
            real xr = x[k] - x[i], yr = y[k] - y[i], zr = z[k] - z[i];
            const real r2 = image2(xr, yr, zr);
            if (r2 > off * off or (grp.size() and not grpPairLive(elecLiveMask(), grp[i], grp[k])))
               continue;
            real scale = 1;
            for (const auto& s : scaled[i])
               if (s.first == k)
                  scale = s.second;
            if (ewald)
               pair<EWALD>(i, k, r2, xr, yr, zr, scale, u, aewald, f);
            else
               pair<NON_EWALD>(i, k, r2, xr, yr, zr, scale, u, aewald, f);
         }
      return std::vector<real>(f.begin(), f.end());
   }
};

// The field of the induced dipoles at hand from the pair list of the solver, and that of all pairs.
std::vector<real> listField()
{
   const UfieldModel model = pairListModel();
   const bool two = model == UfieldModel::AMOEBA;
   real(*f)[3] = work01_;
   real(*fp)[3] = two ? work02_ : nullptr;
   darray::zero(g::q0, n, f);
   if (two)
      darray::zero(g::q0, n, fp);
   pcgField_cu(model, uind, two ? uinp : nullptr, f, fp);
   return grabSets(f, fp);
}

std::vector<real> allPairsField()
{
   return AllPairs().field(grabSets(uind, uinp), mlistCutoff(), useEwald());
}

// What the pair list changes in the preconditioner on fixed vectors r, z = alpha (c0 - c1 T alpha + c2 (T alpha)^2) r,
// where T is minus the field without Ewald. A wrong preconditioner only slows the solver down, so no energy would show
// it.
double precondError(const std::vector<int>& skip = {})
{
   const UfieldModel model = pairListModel();
   const bool two = model == UfieldModel::AMOEBA;
   real(*r)[3] = work01_, (*rp)[3] = two ? work02_ : nullptr, (*z)[3] = work03_, (*zp)[3] = two ? work04_ : nullptr;
   std::vector<real> v(two ? 6 * n : 3 * n);
   for (int k = 0; k < (int)v.size(); ++k)
      v[k] = k < 3 * n ? std::sin(0.37 * k + 0.1) : std::cos(0.53 * k);
   darray::copyin(g::q0, n, r, reinterpret_cast<const real(*)[3]>(v.data()));
   if (two)
      darray::copyin(g::q0, n, rp, reinterpret_cast<const real(*)[3]>(&v[3 * n]));
   waitFor(g::q0);
   pcgPrecond_cu(model, r, rp, z, zp);
   const std::vector<real> b = grabSets(z, zp);

   const AllPairs pairs;
   const std::vector<real> pol = grab(n, polarity);
   const real off = std::min((real)switchOff(Switch::USOLVE), mlistCutoff());
   const auto c = precondPolynomial();
   std::vector<real> a = v; // by the rule of Horner
   for (auto& e : a)
      e *= c[2];
   for (int m : {1, 0}) {
      for (size_t k = 0; k < a.size(); ++k)
         a[k] *= pol[k / 3 % n];
      a = pairs.field(a, off, false);
      for (size_t k = 0; k < a.size(); ++k)
         a[k] += c[m] * v[k];
   }
   for (size_t k = 0; k < a.size(); ++k)
      a[k] *= pol[k / 3 % n];
   return relativeRms(a, b, skip);
}

const System kWaterBox = {"water30/water30.key", "water30/water30_iso.xyz", "commit_6fe8e913/water03.prm"};
const System kWaterAplus = {"trunc8/octaplus.key", "trunc8/octwater.xyz", "aplus2022/AMOEBAplus_Org.prm"};
const System kWaterHippo = {"tinkernist/water30_2.key", "tinkernist/water30_2.xyz", "commit_aad9340c/water21.prm"};
const std::string kGaussian = "ewald-split gaussian\n"; // that of the pair functions on the host
const double kPairListEps = sizeof(real) == 4 ? 5.0e-6 : 1.0e-12;
const double kPrecondEps = 1.0e-3; // the vectors of the preconditioner are in half precision

// What the pair list changes in the field.
double pairListError(const std::vector<int>& skip = {})
{
   const std::vector<real> a = allPairsField(), b = listField();
   return relativeRms(a, b, skip);
}
}

// The list of pairs a solve goes through gives the field of all pairs within the cutoff, in every image routine and as
// the number of pairs changes with the volume of the box.
static void pairListLattices(const System& sys, UfieldModel model)
{
   Setup s(kNoMd, kGaussian, sys);
   REQUIRE(useEwald());
   REQUIRE(pairListModel() == model);
   REQUIRE(elecDeadGroups() == nullptr);
   energy(calc::v0);
   REQUIRE(pairListError() < kPairListEps);
   REQUIRE(precondError() < kPrecondEps);

   // the search directions of the solver shrink from one iteration to the next
   const bool two = model == UfieldModel::AMOEBA;
   darray::scale(g::q0, n, (real)1.0e-6, uind);
   if (two)
      darray::scale(g::q0, n, (real)1.0e-6, uinp);
   REQUIRE(pairListError() < kPairListEps);
   darray::scale(g::q0, n, (real)1.0e6, uind);
   if (two)
      darray::scale(g::q0, n, (real)1.0e6, uinp);

   struct Lattice
   {
      BoxShape shape;
      double a, alpha, beta, gamma;
   };
   for (auto l : {Lattice{BoxShape::MONO, 30, 90, 100, 90}, Lattice{BoxShape::TRI, 27, 70, 80, 65},
           Lattice{BoxShape::TRI, 36, 85, 95, 100}, Lattice{BoxShape::OCT, 34, 90, 90, 90}}) {
      Box b;
      boxLattice(b, l.shape, l.a, l.a, l.a, l.alpha, l.beta, l.gamma);
      boxSetCurrent(b);
      // a move beyond the buffer has the neighbor lists made anew in this box
      std::vector<pos_prec> xb = grab1(xpos);
      xb[0] += 3;
      darray::copyin(g::q0, n, xpos, xb.data());
      waitFor(g::q0);
      copyPosToXyz(true);
      INFO("shape " << (int)l.shape << ", edge " << l.a);
      const std::vector<int> skip = AllPairs().overlapping();
      REQUIRE((int)skip.size() < n / 10);
      REQUIRE(pairListError(skip) < kPairListEps);
      REQUIRE(precondError(skip) < kPrecondEps);
   }

   s.session.end();
}

TEST_CASE("INDUCE-pair-list", "[ff][induce][L2]")
{
   pairListLattices(kWaterBox, UfieldModel::AMOEBA);
}

TEST_CASE("INDUCE-pair-list-aplus", "[ff][induce][L2]")
{
   pairListLattices(kWaterAplus, UfieldModel::APLUS);
}

TEST_CASE("INDUCE-pair-list-hippo", "[ff][induce][L2]")
{
   // the parameters scale the 1-2 pairs, which are not in the list
   pairListLattices(kWaterHippo, UfieldModel::HIPPO);
}

// A solve that finds more pairs than its lists have room for starts over with longer ones.
TEST_CASE("INDUCE-pair-list-grows", "[ff][induce][L2]")
{
   for (const System& sys : {kWaterBox, kWaterHippo}) {
      INFO(sys.key);
      Setup s(kNoMd, "", sys);
      const std::vector<pos_prec> xb = grab1(xpos);
      auto cube = [&](double a, double dx) {
         Box b;
         boxLattice(b, BoxShape::ORTHO, a, a, a, 90, 90, 90);
         boxSetCurrent(b);
         std::vector<pos_prec> xt = xb;
         for (auto& c : xt)
            c += dx; // beyond the buffer, for new neighbor lists
         darray::copyin(g::q0, n, xpos, xt.data());
         waitFor(g::q0);
         copyPosToXyz(true);
         energy(calc::v0);
         return esum;
      };
      const double a = lvec1.x;
      cube(1.25 * a, 5); // fewer pairs within the cutoff
      const double e = cube(a, 0);
      REQUIRE_THAT(cube(a, 0), Catch::Matchers::WithinRel(e, 1.0e-6));
      s.session.end();
   }
}

// The pairs with a scale factor are not in the list. AMOEBA and AMOEBA+ scale no mutual pair by default.
TEST_CASE("INDUCE-pair-list-scale", "[ff][induce][L2]")
{
   for (const System& sys : {kWaterBox, kWaterAplus}) {
      Setup s(kNoMd, kGaussian + "mutual-11-scale 0.4\n", sys);
      energy(calc::v0);
      REQUIRE(nuexclude > 0);
      REQUIRE(pairListError() < kPairListEps);
      REQUIRE(precondError() < kPrecondEps);
      s.session.end();
   }
}

// Atoms of zero polarizability are not damped, so their pairs at short range have factors without a limit. They must
// not cost the other pairs of the tile their accuracy.
static void pairListClose(const System& sys)
{
   Setup s(kNoMd, kGaussian, sys);
   energy(calc::v0);

   // puts the first atom next to one of another molecule
   const int far = 600;
   for (pos_prec* p : {xpos, ypos, zpos}) {
      std::vector<pos_prec> v = grab1(p);
      v[0] = v[far] + 0.02;
      darray::copyin(g::q0, n, p, v.data());
      waitFor(g::q0);
   }
   std::vector<real> pd(n);
   darray::copyout(g::q0, n, pd.data(), pdamp);
   waitFor(g::q0);
   pd[0] = 0;
   darray::copyin(g::q0, n, pdamp, pd.data());
   waitFor(g::q0);
   copyPosToXyz(true);

   REQUIRE(pairListError({0, far}) < kPairListEps);
   REQUIRE(precondError({0, far}) < kPrecondEps);
   // the field on these two is that of the one pair, 3 (r.u) r / r^5 - u / r^3 at 0.035 Angstrom
   REQUIRE(pairListError() < 1.0e-3);

   s.session.end();
}

TEST_CASE("INDUCE-pair-list-close", "[ff][induce][L2]")
{
   pairListClose(kWaterBox);
   pairListClose(kWaterAplus);
}

// A dipole that is not a number reaches the fields of its neighbors.
TEST_CASE("INDUCE-pair-list-nan", "[ff][induce][L2]")
{
   Setup s(kNoMd, kGaussian, kWaterBox);
   energy(calc::v0);
   std::vector<real> u = grab3(uind);
   u[0] = std::nanf("");
   darray::copyin(g::q0, n, uind, reinterpret_cast<const real(*)[3]>(u.data()));
   waitFor(g::q0);
   const std::vector<real> a = allPairsField(), b = listField();
   int na = 0, missed = 0;
   for (size_t k = 0; k < a.size(); ++k) {
      na += std::isnan(a[k]);
      missed += std::isnan(a[k]) and not std::isnan(b[k]);
   }
   REQUIRE(na > 3);
   REQUIRE(missed == 0);
   s.session.end();
}

// The atoms of a group that is switched off are not in the list.
TEST_CASE("INDUCE-pair-list-dead-group", "[ff][induce][L2]")
{
   for (const System& sys : {kWaterBox, kWaterAplus, kWaterHippo}) {
      Setup s(kNoMd, kGaussian + "ligand -1 30\nele-lambda 0.0\npol-lambda 0.0\n", sys);
      energy(calc::v0);
      REQUIRE(elecDeadGroups() != nullptr);
      REQUIRE(pairListError() < kPairListEps);
      REQUIRE(precondError() < kPrecondEps);
      s.session.end();
   }
}

// Without Ewald the list has the pairs within the cutoff of the multipoles.
TEST_CASE("INDUCE-pair-list-nonewald", "[ff][induce][L2]")
{
   const char* key = "fep/window.key";
   const System models[] = {{key, kWaterBox.xyz, kWaterBox.prm}, {key, kWaterBox.xyz, kWaterAplus.prm},
      {key, kWaterHippo.xyz, kWaterHippo.prm}};
   for (const System& sys : models) {
      INFO(sys.prm);
      Setup s(kNoMd, std::string("a-axis 30.0\nparameters ") + testBaseName(sys.prm) + "\n", sys);
      REQUIRE_FALSE(useEwald());
      energy(calc::v0);
      REQUIRE(pairListError() < kPairListEps);
      REQUIRE(precondError() < kPrecondEps);
      s.session.end();
   }
}

// The rows of the preconditioner get longer when an atom has more neighbors than they have room for: at the usual
// cutoff and at the 4.5 Angstrom of a run without neighbor lists, then with the atoms drawn together.
TEST_CASE("INDUCE-precond-rows", "[ff][induce][L2]")
{
   for (const System& sys : {kWaterBox, kWaterAplus, kWaterHippo}) {
      for (std::string cut : {"4.5", "6.5"}) {
         INFO(sys.key << ", cutoff and buffer " << cut);
         Setup s(kNoMd, "usolve-cutoff " + cut + "\n", sys);
         energy(calc::v0);
         REQUIRE(precondError() < kPrecondEps);
         for (pos_prec* p : {xpos, ypos, zpos}) {
            std::vector<pos_prec> v = grab1(p);
            for (auto& c : v)
               c *= 0.7;
            darray::copyin(g::q0, n, p, v.data());
            waitFor(g::q0);
         }
         copyPosToXyz(true);
         REQUIRE(precondError() < kPrecondEps);
         s.session.end();
      }
   }
}

// The pair list ends at the Ewald cutoff, and with it a preconditioner that would reach farther. The solution does not
// depend on the preconditioner.
TEST_CASE("INDUCE-precond-cutoff", "[ff][induce][L2]")
{
   for (const System& sys : {kWaterBox, kWaterAplus, kWaterHippo}) {
      INFO(sys.key);
      double e[2];
      for (int far : {0, 1}) {
         // cutoffs that share the multipole list may not exceed that of Ewald
         const std::string cut = "ewald-cutoff 4.0\nrepuls-cutoff 4.0\nchgtrn-cutoff 4.0\n";
         Setup s(kNoMd, cut + (far ? "usolve-cutoff 6.5\n" : "usolve-cutoff 4.5\n"), sys);
         REQUIRE((switchOff(Switch::USOLVE) > switchOff(Switch::EWALD)) == (far == 1));
         energy(calc::v0);
         e[far] = esum;
         s.session.end();
      }
      REQUIRE_THAT(e[1], Catch::Matchers::WithinAbs(e[0], 2.0e-3));
   }
}

// The convolution in shared memory gives the potentials of the FFT library, for one and two sets of dipoles and for the
// multipoles, in every image routine and with every radix.
TEST_CASE("INDUCE-mesh-kernels", "[ff][induce][L2]")
{
   const double eps = sizeof(real) == 4 ? 5.0e-6 : 1.0e-12;
   const System hippo = {"tinkernist/water30_2.key", "tinkernist/water30_2.xyz", "commit_aad9340c/water21.prm"};
   const System amoeba = {"water30/water30.key", "water30/water30_iso.xyz", "commit_6fe8e913/water03.prm"};
   for (const System& sys : {amoeba, hippo})
      for (const char* key : {"pme-grid 40 36 48\n", "pme-grid 50 60 54\nalpha 70\nbeta 80\ngamma 65\n",
              "pme-grid 64 64 64\n", "pme-grid 54 60 60\nbeta 100\n", "pme-grid 60 60 60\noctahedron\na-axis 36\n",
              "pme-grid 80 80 72\n"}) {
         INFO(sys.key << ", " << key);
         Setup s(calc::xyz | calc::mass | calc::energy, key, sys);
         const PMEUnit pu = ppme_unit;
         const int nset = mplpot::use_chgpen ? 1 : 2;
         const bool large = pu->nfft1 * pu->nfft2 > (sizeof(real) == 4 ? 5000 : 2000);
         REQUIRE(meshSupported_cu(pu, nset) != large);
         REQUIRE(meshSupported_cu(pu, 1) != large);

         std::vector<real> v(16 * n);
         for (int k = 0; k < 16 * n; ++k)
            v[k] = std::sin(0.37 * k + 0.1);
         darray::copyin(g::q0, n, uind, reinterpret_cast<const real(*)[3]>(&v[0]));
         if (nset == 2)
            darray::copyin(g::q0, n, uinp, reinterpret_cast<const real(*)[3]>(&v[3 * n]));
         darray::copyin(g::q0, n, fmp, reinterpret_cast<const real(*)[10]>(&v[6 * n]));
         waitFor(g::q0);

         const real(*up)[3] = nset == 2 ? uinp : nullptr;
         real(*fp)[3] = nset == 2 ? work02_ : nullptr;
         std::vector<real> field[2], phi[2];
         for (int fft = 0; fft < 2; ++fft) {
            if (fft) {
               gridCuind(pu, uind, up);
               pmeConvolveFft(pu, nset);
            } else {
               uindPotential(pu, uind, up);
            }
            ufieldEwaldFphi(pu, uind, up, work01_, fp);
            field[fft] = grab3(work01_);
            if (nset == 2) {
               const std::vector<real> p = grab3(fp);
               field[fft].insert(field[fft].end(), p.begin(), p.end());
            }

            if (fft) {
               gridMpole(pu, fmp);
               pmeConvolveFft(pu, 2);
               fphiMpole(pu, fphi);
            } else {
               mpolePotential(pu, fmp, fphi);
            }
            phi[fft].resize(20 * n);
            darray::copyout(g::q0, n, reinterpret_cast<real(*)[20]>(phi[fft].data()), fphi);
            waitFor(g::q0);
         }
         REQUIRE(relativeRms(field[1], field[0]) < eps);
         REQUIRE(relativeRms(phi[1], phi[0]) < eps);
         s.session.end();
      }
}
#endif

// The preconditioner is close to an inverse over the interval, by the same amount at four places, and positive.
TEST_CASE("INDUCE-precond-polynomial", "[ff][induce][L1]")
{
   const auto c = precondPolynomial();
   auto error = [&](double x) { return 1 - (1 + x) * (c[0] - c[1] * x + c[2] * x * x); };
   double big = 0;
   for (int i = 0; i <= 1000; ++i)
      big = std::max(big, std::fabs(error(-0.4 + 1.3 * i / 1000)));
   REQUIRE(big < 0.0441);
   for (int i = 0; i < 4; ++i) // where the Chebyshev polynomial is 1 or -1
      REQUIRE_THAT(error(0.25 - 0.65 * std::cos(i * M_PI / 3)) * (i % 2 ? -1 : 1),
         Catch::Matchers::WithinAbs(error(-0.4), 1.0e-6));
   REQUIRE(c[1] * c[1] < 4 * c[0] * c[2]);
}

// The scale factors of the mutual field, one for each relation of the polarization groups of two atoms. The energies
// are those of Fortran analyze, with and without PME.
TEST_CASE("INDUCE-mutual-scale", "[ff][induce][L2]")
{
   const std::string scales = "polar-eps 0.0000001\nmutual-11-scale 0.4\nmutual-12-scale 0.5\nmutual-13-scale 0.6\n"
                              "mutual-14-scale 0.7\npolarizeterm only\n";
   // a cutoff beyond the longest scaled pair, which the Gaussian split cannot take out of the mesh past it
   const std::string pme = "neighbor-list\na-axis 40\newald\newald-eps 1.0D-8\npme-density 3.0\npme-order 8\n"
                           "ppme-order 8\newald-cutoff 12.0\n";
   const System trpcage = {"trpcage/trpcage.key", "trpcage/trpcage.xyz", "commit_6fe8e913/amoebapro13.prm"};
   for (bool ewald : {false, true}) {
      INFO("PME " << ewald);
      Setup s(calc::xyz | calc::mass | calc::energy | calc::analyz, scales + (ewald ? pme : ""), trpcage);
      REQUIRE(useEwald() == ewald);
      energy(calc::v3);
      REQUIRE_THAT(energyReduce(ep), Catch::Matchers::WithinAbs(ewald ? -181.9699 : -99.7077, 2.0e-3));
      s.session.end();
   }
}

// A wiggle moves the atoms away from the coordinates the history was built at,
// so the retry starts from the direct guess; its solve is saved all the same.
TEST_CASE("INDUCE-retry-guess", "[ff][induce][L2]")
{
   Setup s(kMd, "induce-wiggle\n");
   fillHistory();
   REQUIRE_FALSE(induceFailed());

   // a solver that ran out of iterations reports, and leaves the retry to energy()
   REQUIRE_NOTHROW(induceNotConverged(udir, udirp));
   REQUIRE(induceFailed());

   const auto x0 = grab1(xpos), y0 = grab1(ypos), z0 = grab1(zpos);
   REQUIRE(induceWiggleRetry());
   REQUIRE_FALSE(induceFailed());
   const auto x1 = grab1(xpos), y1 = grab1(ypos), z1 = grab1(zpos);
   // every atom by the first wiggle, 1e-5 Angstrom, in a direction of its own
   double least = 1, most = 0;
   for (int i = 0; i < n; ++i) {
      double dx = x1[i] - x0[i], dy = y1[i] - y0[i], dz = z1[i] - z0[i];
      double d = std::sqrt(dx * dx + dy * dy + dz * dz);
      least = std::min(least, d);
      most = std::max(most, d);
   }
   REQUIRE(least > 0);
   REQUIRE(most < 2.0e-5);

   REQUIRE(induceGuess() == UGuess::DIRECT);
   const int nualt0 = nualt;
   energy(calc::v1);
   REQUIRE(nualt == nualt0 + 1);
   REQUIRE_FALSE(induceFailed());
   REQUIRE(induceGuess() == UGuess::PREDICT);

   s.session.end();
}

TEST_CASE("INDUCE-not-converged-throws", "[ff][induce][L2]")
{
   SECTION("without the keyword")
   {
      Setup s(kMd);
      energy(calc::v1);
      REQUIRE_THROWS_AS(induceNotConverged(udir, udirp), FatalError);
      REQUIRE_FALSE(induceFailed());
      s.session.end();
   }

   SECTION("outside dynamics")
   {
      Setup s(kNoMd, "induce-wiggle\n");
      energy(calc::v1);
      REQUIRE_THROWS_AS(induceNotConverged(udir, udirp), FatalError);
      REQUIRE_FALSE(induceFailed());
      s.session.end();
   }

   SECTION("within a trial that bypasses the history")
   {
      Setup s(kMd, "induce-wiggle\n");
      energy(calc::v1);
      {
         InducedTrial trial(InducedTrial::History::BYPASS);
         REQUIRE_THROWS_AS(induceNotConverged(udir, udirp), InduceNotConverged);
         REQUIRE_FALSE(induceFailed());
      }
      // a trial that uses the history is retried as the dynamics is
      {
         InducedTrial trial(InducedTrial::History::USE);
         REQUIRE_NOTHROW(induceNotConverged(udir, udirp));
         REQUIRE(induceFailed());
      }
      s.session.end();
   }
}

TEST_CASE("INDUCE-trial-history", "[ff][induce][L2]")
{
   Setup s(kMd);
   fillHistory();
   const Induced before;

   SECTION("used and rejected")
   {
      {
         InducedTrial trial(InducedTrial::History::USE);
         // the guess is the dipoles of the step, not those of the next one
         ulspredSum(work01_, work02_);
         REQUIRE(sameBits(grab3(work01_), before.uind));
         REQUIRE(sameBits(grab3(work02_), before.uinp));
         nudge(19);
         energy(calc::v1);
         REQUIRE(induceGuess() == UGuess::PREDICT);
         const Induced within;
         REQUIRE_FALSE(sameDipoles(within, before));
         REQUIRE(sameHistory(within, before));
      }
      const Induced after;
      REQUIRE(sameDipoles(after, before));
      REQUIRE(sameHistory(after, before));
   }

   SECTION("used and accepted")
   {
      Induced within;
      {
         InducedTrial trial(InducedTrial::History::USE);
         nudge(19);
         energy(calc::v1);
         within = Induced();
         trial.accept();
      }
      const Induced after;
      REQUIRE(sameDipoles(after, within));
      REQUIRE(sameHistory(after, before));
      REQUIRE_FALSE(sameDipoles(after, before));

      // and the next step predicts and adds to the history
      REQUIRE(induceGuess() == UGuess::PREDICT);
      nudge(20);
      energy(calc::v1);
      REQUIRE(nualt == before.nualt + 1);
   }

   SECTION("bypassed")
   {
      {
         InducedTrial trial(InducedTrial::History::BYPASS);
         nudge(19);
         energy(calc::v1);
         const Induced within;
         REQUIRE_FALSE(sameDipoles(within, before));
         REQUIRE(sameHistory(within, before));
      }
      const Induced after;
      REQUIRE(sameDipoles(after, before));
      REQUIRE(sameHistory(after, before));

      // and the solves after it add to the history again
      energy(calc::v1);
      REQUIRE(nualt == before.nualt + 1);
   }

   s.session.end();
}

// A predictor that cannot run is refused at setup, not once its history is full.
// LSQR runs on the OpenACC kernels alone, which an OpenACC build also takes for a
// system without neighbor lists.
TEST_CASE("INDUCE-predictor-refused", "[ff][induce][L2]")
{
   auto run = [](const std::string& keys, const System& sys, UPred pred) {
      Setup s(kMd, keys, sys);
      REQUIRE(polpred == pred);
      const bool cuda = pltfm_config & Platform::CUDA;
      // the fits of LSQR are unstable in single precision, as its setup warns,
      // so there it stops before its first one
      const bool predicts = pred != UPred::LSQR or sizeof(real) == sizeof(double);
      const int nstep = predicts ? maxualt + 2 : 2;
      for (int step = 0; step < nstep; ++step) {
         nudge(step);
         energy(calc::v1);
      }
      REQUIRE((induceGuess() == UGuess::PREDICT) == predicts);
      REQUIRE(std::isfinite(double(esum)));
      s.session.end();
      return cuda;
   };
   using Catch::Matchers::ContainsSubstring;

   for (const System& sys : {kWater, kHippo}) {
      for (std::string keys : {"", "neighbor-list\na-axis 40\n"}) {
         INFO(sys.xyz << " " << keys);
         REQUIRE_THROWS_WITH(Setup(kMd, keys + "polar-predict ascp\n", sys), ContainsSubstring("ASCP"));
         // the refusal leaves nothing behind for the next system
         const bool cuda = run(keys + "polar-predict gear\n", sys, UPred::GEAR);
         const std::string lsqr = keys + "polar-predict lsqr\n";
         if (cuda)
            REQUIRE_THROWS_WITH(Setup(kMd, lsqr, sys), ContainsSubstring("LSQR"));
         else
            REQUIRE_FALSE(run(lsqr, sys, UPred::LSQR));
      }
   }

#if TINKER_GPULANG_CUDA
   // where the keyword is read again after the Fortran reader turned it off
   REQUIRE_THROWS_WITH(Setup(kMd, "lambda-deriv2\npolar-predict ascp\n"), ContainsSubstring("ASCP"));
   REQUIRE_THROWS_WITH(Setup(kMd, "lambda-deriv2\npolar-predict lsqr\n"), ContainsSubstring("LSQR"));
#endif
}

// A trial needs only the newest dipoles, where a step needs a full history.
TEST_CASE("INDUCE-trial-short-history", "[ff][induce][L2]")
{
   Setup s(kMd);
   REQUIRE(polpred == UPred::ASPC);
   // the setup may have saved one
   induceForgetHistory();
   {
      InducedTrial trial(InducedTrial::History::USE);
      REQUIRE(induceGuess() == UGuess::DIRECT);
   }
   for (int step = 0; step < 3; ++step) {
      nudge(step);
      energy(calc::v1);
   }
   REQUIRE(nualt == 3);
   REQUIRE(induceGuess() == UGuess::DIRECT);
   {
      InducedTrial trial(InducedTrial::History::USE);
      REQUIRE(induceGuess() == UGuess::PREDICT);
      nudge(3);
      energy(calc::v1);
   }
   REQUIRE(nualt == 3);
   REQUIRE(induceGuess() == UGuess::DIRECT);
   {
      // as does one that may turn to the direct guess and back
      InducedTrial trial(InducedTrial::History::START);
      for (bool direct : {false, true, false}) {
         trial.bypass(direct);
         REQUIRE(induceGuess() == (direct ? UGuess::DIRECT : UGuess::PREDICT));
      }
      // and tells from which a solve failed
      TestRemoveFileOnExit ferr("test_trial.err");
      const double eps = polpot::poleps;
      polpot::poleps = 0; // no solve converges
      for (bool direct : {false, true}) {
         trial.bypass(direct);
         REQUIRE_THROWS_AS(energy(calc::v1), InduceNotConverged);
         REQUIRE(trial.failedFromHistory() == not direct);
      }
      polpot::poleps = eps;
   }

   s.session.end();
}

namespace {
// Whether the system solves the second set of induced dipoles: AMOEBA does,
// and neither AMOEBA+ nor HIPPO does.
bool twoDipoleSets()
{
   return not polpot::use_tholed and not mplpot::use_chgpen;
}

// The largest induced dipole component on the first nlig atoms.
real largestDipole(int nlig)
{
   real big = 0;
   for (const real(*u)[3] : {tinker::uind, tinker::uinp}) {
      if (u == tinker::uinp and not twoDipoleSets())
         continue;
      const std::vector<real> v = grab3(u);
      for (int k = 0; k < 3 * nlig; ++k)
         big = std::max(big, std::abs(v[k]));
   }
   return big;
}

// Overwrites the first nlig atoms of every predictor slot with a dipole, as a
// history solved where those atoms were still polarizable would hold. The
// second set is picked by the model: an earlier system leaves its pointers
// dangling.
void plantLigandSlots(int nlig)
{
   for (int i = 0; i < maxualt; ++i) {
      for (real(**slot)[3] : {kUd[i], kUp[i]}) {
         if (slot == kUp[i] and not twoDipoleSets())
            continue;
         std::vector<real> v = grab3(*slot);
         for (int k = 0; k < 3 * nlig; ++k)
            v[k] = 0.1;
         darray::copyin(g::q0, n, *slot, reinterpret_cast<real(*)[3]>(v.data()));
      }
   }
   waitFor(g::q0);
}

// Zeroes the polarizability of the first nzero atoms, in the state each energy
// call rebuilds it from as well as in the state it leaves.
void zeroPolarity(int nzero)
{
   std::vector<real> pol(n), inv(n);
   darray::copyout(g::q0, n, pol.data(), polarity);
   darray::copyout(g::q0, n, inv.data(), polarity_inv);
   waitFor(g::q0);
   for (int i = 0; i < nzero; ++i) {
      pol[i] = 0;
      inv[i] = real(1) / real(1.0e-16);
   }
   darray::copyin(g::q0, n, polarity, pol.data());
   darray::copyin(g::q0, n, polarity_inv, inv.data());
   if (polarityorig)
      darray::copyin(g::q0, n, polarityorig, pol.data());
   waitFor(g::q0);
}

// An atom of zero polarizability keeps no induced dipole, whatever the
// predictor extrapolates for it: the solve never moves such a dipole, so the
// predicted guess must not leave one there. This holds in each solver, CUDA or
// OpenACC, whichever the build runs.
void zeroPolarityGuess(const std::string& keyextra, const System& sys)
{
   Setup s(kMd, keyextra, sys);
   const int nzero = 3;
   zeroPolarity(nzero);
   fillHistory();
   REQUIRE(largestDipole(nzero) == 0);
   REQUIRE(largestDipole(n) > 0);
   plantLigandSlots(nzero);
   REQUIRE(induceGuess() == UGuess::PREDICT);
   nudge(19);
   energy(calc::v1);
   REQUIRE(largestDipole(nzero) == 0);
   s.session.end();
}
}

TEST_CASE("INDUCE-zero-polarity-guess", "[ff][induce][L2]")
{
   zeroPolarityGuess("", kWater);
}

TEST_CASE("INDUCE-zero-polarity-guess-hippo", "[ff][induce][L2]")
{
   zeroPolarityGuess("polar-predict aspc\n", kHippo);
}

// Lambda dynamics needs the CUDA platform.
#if TINKER_GPULANG_CUDA
namespace {
// nextLmdaWin() reads and advances these.
struct WindowScope
{
   int win, nwin;
   std::vector<int> ends;
   std::vector<double> list;

   WindowScope()
      : win(lmdawin)
      , nwin(nlmdawin)
      , ends(lmdawinend)
      , list(lmdawinlist)
   {}

   ~WindowScope()
   {
      lmdawin = win;
      nlmdawin = nwin;
      lmdawinend = ends;
      lmdawinlist = list;
   }
};

// Single topology scales the ligand polarizabilities by the polarization lambda;
// with a lambda derivative to take, the ligand stays in the solve at zero, with
// no polarizability and so no induced dipoles. The history follows a lambda that
// drifts by no more than 0.01 a step. The first solve after a jump, whether by a
// window or any other way, starts over from the direct guess, and the predictor
// resumes once the history at the new lambda is full. The solve never moves an
// atom of zero polarizability, so a predicted guess must not leave a dipole
// there even if the history holds one.
void lambdaJump(const std::string& keyextra, const System& sys, int nlig)
{
   Setup s(kMd, "lambda 1.0\nlambda-deriv\n" + keyextra, sys);
   REQUIRE_FALSE(use_epdt);
   REQUIRE(use_dlmda);
   fillHistory();
   REQUIRE(plam == 1);
   REQUIRE(largestDipole(nlig) > 0);

   // Solves at the current lambda from an empty history: each one adds to it,
   // and the predictor takes over once it is full.
   auto refill = [nlig](int& step) {
      for (int k = 1; k < maxualt; ++k) {
         CAPTURE(k);
         REQUIRE(induceGuess() == UGuess::DIRECT);
         nudge(step++);
         energy(calc::v1);
         REQUIRE(nualt == k + 1);
         if (plam == 0)
            REQUIRE(largestDipole(nlig) == 0);
      }
      REQUIRE(induceGuess() == UGuess::PREDICT);
   };

   int step = 19;
   SECTION("lambda jumps")
   {
      lambda = 0;
      nudge(step++);
      energy(calc::v1);
      REQUIRE(plam == 0);
      REQUIRE(nualt == 1);
      REQUIRE(largestDipole(nlig) == 0);
      refill(step);
      nudge(step++);
      energy(calc::v1);
      REQUIRE(largestDipole(nlig) == 0);

      // off zero the ligand is polarizable again, from the direct guess
      lambda = 0.05;
      nudge(step++);
      energy(calc::v1);
      REQUIRE(nualt == 1);
      REQUIRE(largestDipole(nlig) > 0);
      refill(step);
   }

   SECTION("lambda drifts")
   {
      // down to zero, onto it, and back up, as a lambda particle moves; no
      // solve starts over, and each ends where one from the direct guess does
      const std::vector<double> path = {0.995, 0.987, 0.98, 0.972};
      for (double x : path) {
         const int nu = nualt;
         lambda = x;
         nudge(step++);
         energy(calc::v1);
         REQUIRE(nualt == (nu + 1 > 2 * maxualt ? nu + 1 - maxualt : nu + 1));
         REQUIRE(induceGuess() == UGuess::PREDICT);
      }
      lambda = 0.02;
      nudge(step++);
      energy(calc::v1);
      REQUIRE(nualt == 1);
      refill(step);
      for (double x : {0.013, 0.006, 0.0, 0.0, 0.007, 0.014, 0.02}) {
         CAPTURE(x);
         lambda = x;
         nudge(step++);
         energy(calc::v1);
         REQUIRE(nualt > maxualt);
         REQUIRE((largestDipole(nlig) == 0) == (x == 0));
         const std::vector<real> predicted = grab3(uind);
         std::vector<real> direct;
         {
            InducedTrial trial(InducedTrial::History::BYPASS);
            energy(calc::v1);
            direct = grab3(uind);
         }
         real big = 0, diff = 0;
         for (size_t k = 0; k < direct.size(); ++k) {
            big = std::max(big, std::abs(direct[k]));
            diff = std::max(diff, std::abs(predicted[k] - direct[k]));
         }
         REQUIRE(big > 0.01);
         REQUIRE(diff < 2.0e-5);
      }
   }

   SECTION("next window")
   {
      WindowScope scope;
      nlmdawin = 2;
      lmdawinlist = {1.0, 0.0};
      lmdawinend = {20, 40};
      lmdawin = 1;
      nextLmdaWin();
      REQUIRE(lambda == 0);
      nudge(step++);
      energy(calc::v1);
      REQUIRE(nualt == 1);
      REQUIRE(largestDipole(nlig) == 0);
      refill(step);
   }

   SECTION("rejected trial at another lambda")
   {
      // the history in the first set of slots, which every model keeps
      auto history = []() {
         std::vector<std::vector<real>> h;
         for (int i = 0; i < maxualt; ++i)
            h.push_back(grab3(*kUd[i]));
         return h;
      };
      const int nu = nualt;
      const auto before = history();
      {
         InducedTrial trial(InducedTrial::History::USE);
         lambda = 0;
         nudge(step);
         energy(calc::v1);
         // the history is of another lambda: no guess from it
         REQUIRE(induceGuess() == UGuess::DIRECT);
         REQUIRE(largestDipole(nlig) == 0);
      }
      lambda = 1;
      REQUIRE(nualt == nu);
      REQUIRE(history() == before);
      // and the solves at the lambda of the history carry on predicting
      REQUIRE(induceGuess() == UGuess::PREDICT);
      nudge(step++);
      energy(calc::v1);
      REQUIRE(nualt == (nu + 1 > 2 * maxualt ? nu + 1 - maxualt : nu + 1));
   }

   SECTION("stale ligand slots")
   {
      lambda = 0;
      nudge(step++);
      energy(calc::v1);
      refill(step);
      plantLigandSlots(nlig);
      nudge(step++);
      energy(calc::v1);
      REQUIRE(largestDipole(nlig) == 0);
   }

   s.session.end();
}
}

TEST_CASE("INDUCE-lambda-jump", "[ff][induce][L2]")
{
   // the two water molecules of the ligand
   lambdaJump("", kWater, 6);
}

TEST_CASE("INDUCE-lambda-jump-hippo", "[ff][induce][L2]")
{
   // the first dimethylsulfoxide molecule
   lambdaJump("polar-predict aspc\n", kHippo, 10);
}

// Dual topology keeps a predictor history for each endpoint. A trial starts from
// the newest dipoles of each; accepted or not, it leaves both as they were.
TEST_CASE("INDUCE-trial-dualtopo", "[ff][induce][L2]")
{
   Setup s(kMd, "lambda-deriv2\n");
   REQUIRE(use_epdt);
   REQUIRE(polpred == UPred::ASPC);
   REQUIRE(induceHistoryUsable());
   for (int step = 0; step < 19; ++step) {
      nudge(step);
      energy(calc::v1);
   }
   DtPass pass[2];
   dtPasses(pass);
   std::vector<Induced> before;
   for (int k : {0, 1}) {
      REQUIRE(induceLoadHistory(pass[k].mask) >= maxualt);
      before.emplace_back();
      REQUIRE(before.back().nualt >= maxualt);
      REQUIRE(induceGuess() == UGuess::PREDICT);
   }
   REQUIRE_FALSE(sameHistory(before[0], before[1]));

   for (bool accept : {false, true}) {
      CAPTURE(accept);
      {
         InducedTrial trial(InducedTrial::History::USE);
         nudge(19);
         energy(calc::v1);
         // the solve at each endpoint starts from the newest dipoles there
         for (int k : {0, 1}) {
            CAPTURE(k);
            inducePolarState(pass[k].mask, emGroup(), 1);
            induceSelectHistory();
            REQUIRE(induceGuess() == UGuess::PREDICT);
            ulspredSum(work01_, work02_);
            const int pos = (before[k].nualt - 1) % maxualt;
            REQUIRE(sameBits(grab3(work01_), before[k].slots[pos]));
            REQUIRE(sameBits(grab3(work02_), before[k].pslots[pos]));
         }
         if (accept)
            trial.accept();
      }
      for (int k : {0, 1}) {
         CAPTURE(k);
         induceLoadHistory(pass[k].mask);
         REQUIRE(sameHistory(Induced(), before[k]));
      }
   }

   s.session.end();
}

// One step at main lambda lmda with energy version vers, and the history
// lengths the next solves at the two dual topology endpoints would extrapolate
// from, with the guesses they would take.
struct EndpointStep
{
   int step = 0;
   int env = 0, coupled = 0;
   UGuess envGuess = UGuess::ZERO, guess = UGuess::ZERO;

   static UGuess guessFor(int len)
   {
      return len >= maxualt ? UGuess::PREDICT : UGuess::DIRECT;
   }

   void at(double lmda, int vers = calc::v1)
   {
      lambda = lmda;
      nudge(step++);
      energy(vers);
      DtPass pass[2];
      dtPasses(pass);
      env = induceLoadHistory(pass[0].mask);
      envGuess = guessFor(env);
      coupled = induceLoadHistory(pass[1].mask);
      guess = guessFor(coupled);
   }
};

// An endpoint history has to come from consecutive solves of one subsystem.
// The coupled endpoint carries nothing in the middle leg of a staged relative
// schedule, so a step there skips it and empties its history; the solves after
// the gap start from the direct guess and predict again only once the history
// is full. The legs on either side of the middle one charge different ligands,
// so a move that jumps over it, as a Monte Carlo lambda move may, empties the
// coupled history as well. The environment endpoint keeps predicting.
TEST_CASE("INDUCE-dualtopo-history-gaps", "[ff][induce][L2]")
{
   const System rels = {"mutate/083_water_rels_ye_l085.key", "mutate/water2.xyz", "commit_6fe8e913/water03.prm"};
   Setup s(kMd, "polar-predict aspc\nrel-stage lig2 0.0 0.3\nrel-stage vdwm 0.3 0.7\n", rels);
   REQUIRE(use_epdt);
   REQUIRE(use_rel);
   REQUIRE(induceHistoryUsable());

   EndpointStep e;
   for (int i = 0; i < maxualt + 3; ++i)
      e.at(0.85);
   REQUIRE(relstage == RelStage::LIG1);
   REQUIRE(e.env >= maxualt);
   REQUIRE(e.coupled >= maxualt);
   REQUIRE(e.guess == UGuess::PREDICT);

   // the middle leg: no coupled solve, and its history is dropped
   int env0 = e.env;
   e.at(0.5);
   REQUIRE(relstage == RelStage::VDWM);
   REQUIRE(e.env == env0 + 1);
   REQUIRE(e.coupled == 0);

   // back in the ligand 1 leg it starts over from the direct guess, and
   // predicts once it is full
   for (int i = 0; i < maxualt - 1; ++i)
      e.at(0.85);
   REQUIRE(e.coupled == maxualt - 1);
   REQUIRE(e.guess == UGuess::DIRECT);
   e.at(0.85);
   REQUIRE(e.coupled == maxualt);
   REQUIRE(e.guess == UGuess::PREDICT);

   // straight into the ligand 2 leg: another ligand, another history
   env0 = e.env;
   e.at(0.15);
   REQUIRE(relstage == RelStage::LIG2);
   REQUIRE(e.env == env0 + 1);
   REQUIRE(e.coupled == 1);
   REQUIRE(e.guess == UGuess::DIRECT);

   s.session.end();
}

// Whether an endpoint is solved also depends on the version: at a weight of
// zero with a slope, the coupled endpoint is solved for the lambda derivative
// of a gradient and skipped for an energy alone, which empties its history.
TEST_CASE("INDUCE-dualtopo-version-skip", "[ff][induce][L2]")
{
   Setup s(kMd, "lambda-deriv2\n");
   REQUIRE(use_epdt);
   REQUIRE(induceHistoryUsable());

   EndpointStep e;
   for (int i = 0; i < maxualt + 3; ++i)
      e.at(0.5);
   REQUIRE(e.coupled >= maxualt);

   int env0 = e.env, coupled0 = e.coupled;
   e.at(0.0);
   DtPass pass[2];
   dtPasses(pass);
   REQUIRE(pass[1].wa == 0);
   REQUIRE(pass[1].wb != 0);
   REQUIRE(e.env == env0 + 1);
   REQUIRE(e.coupled == coupled0 + 1);

   env0 = e.env;
   e.at(0.0, calc::v0);
   REQUIRE(e.env == env0 + 1);
   REQUIRE(e.coupled == 0);
   e.at(0.0);
   REQUIRE(e.coupled == 1);
   REQUIRE(e.guess == UGuess::DIRECT);

   s.session.end();
}

// An energy alone solves only the environment endpoint at lambda 0 and only the
// coupled one at lambda 1. The environment endpoint is the lambda 0 state, so
// while it predicts on its own the ligand keeps no dipoles. Each skipped
// endpoint starts over from the direct guess when both are solved again and
// predicts once its history is full.
TEST_CASE("INDUCE-dualtopo-endpoint-return", "[ff][induce][L2]")
{
   Setup s(kMd, "lambda-deriv2\n");
   REQUIRE(use_epdt);
   REQUIRE(induceHistoryUsable());
   const int nlig = 6;

   EndpointStep e;
   for (int i = 0; i < maxualt + 3; ++i)
      e.at(0.5);
   REQUIRE(e.envGuess == UGuess::PREDICT);
   REQUIRE(e.guess == UGuess::PREDICT);

   // the environment endpoint alone; its pass leaves the dipoles
   const int env0 = e.env;
   for (int i = 1; i <= 3; ++i) {
      e.at(0.0, calc::v0);
      REQUIRE(e.coupled == 0);
      REQUIRE(e.env == env0 + i);
      REQUIRE(e.envGuess == UGuess::PREDICT);
      REQUIRE(largestDipole(nlig) == 0);
   }

   // the coupled endpoint alone
   e.at(1.0, calc::v0);
   REQUIRE(e.env == 0);
   REQUIRE(e.coupled == 1);
   REQUIRE(largestDipole(nlig) > 0);

   // both again: each predicts once its own history is full
   for (int i = 1; i < maxualt; ++i) {
      e.at(0.5);
      REQUIRE(e.env == i);
      REQUIRE(e.envGuess == UGuess::DIRECT);
   }
   REQUIRE(e.coupled == maxualt);
   REQUIRE(e.guess == UGuess::PREDICT);
   e.at(0.5);
   REQUIRE(e.env == maxualt);
   REQUIRE(e.envGuess == UGuess::PREDICT);

   s.session.end();
}

// A trial leaves no trace in either endpoint history, even when its energy
// alone skips one endpoint, as a Monte Carlo barostat trial at lambda 0 does,
// and even when the two histories are of different lengths.
TEST_CASE("INDUCE-dualtopo-trial-skip", "[ff][induce][L2]")
{
   Setup s(kMd, "lambda-deriv2\n");
   REQUIRE(use_epdt);
   REQUIRE(induceHistoryUsable());

   EndpointStep e;
   for (int i = 0; i < maxualt + 3; ++i)
      e.at(0.5);
   // the environment history starts over at lambda 1, the coupled one keeps on
   e.at(1.0, calc::v0);
   e.at(0.5);
   e.at(0.5);
   const int env0 = e.env, coupled0 = e.coupled;
   REQUIRE(env0 == 2);
   REQUIRE(coupled0 >= maxualt);

   for (bool accept : {false, true}) {
      CAPTURE(accept);
      {
         InducedTrial trial(InducedTrial::History::USE);
         lambda = 0;
         nudge(e.step++);
         energy(calc::energy);
         if (accept)
            trial.accept();
      }
      DtPass pass[2];
      dtPasses(pass);
      CHECK(induceLoadHistory(pass[0].mask) == env0);
      CHECK(induceLoadHistory(pass[1].mask) == coupled0);
   }

   s.session.end();
}

// The endpoints of dual topology do not move with lambda, so both histories
// carry on as lambda leaves zero, and the predicted dipoles at the new lambda
// are those of a solve from the direct guess.
TEST_CASE("INDUCE-dualtopo-lambda-move", "[ff][induce][L2]")
{
   Setup s(kMd, "lambda-deriv2\n");
   REQUIRE(use_epdt);
   REQUIRE(induceHistoryUsable());

   EndpointStep e;
   for (int i = 0; i < maxualt + 3; ++i)
      e.at(0.0);
   const int env0 = e.env, coupled0 = e.coupled;
   REQUIRE(e.envGuess == UGuess::PREDICT);
   REQUIRE(e.guess == UGuess::PREDICT);

   e.at(0.01);
   REQUIRE(e.env == env0 + 1);
   REQUIRE(e.coupled == coupled0 + 1);
   // the coupled endpoint is the last pass
   const std::vector<real> predicted = grab3(uind);
   std::vector<real> direct;
   {
      InducedTrial trial(InducedTrial::History::BYPASS);
      energy(calc::v1);
      direct = grab3(uind);
   }
   real big = 0, diff = 0;
   for (size_t k = 0; k < direct.size(); ++k) {
      big = std::max(big, std::abs(direct[k]));
      diff = std::max(diff, std::abs(predicted[k] - direct[k]));
   }
   REQUIRE(big > 0.01);
   REQUIRE(diff < 1.0e-5);

   s.session.end();
}
#endif

// HIPPO keeps one set of predictor slots, where AMOEBA keeps two; a trial must
// not reach for the second. Copying an unallocated slot is an error that only
// a build that checks the device calls reports, so this case counts in the
// debug build.
TEST_CASE("INDUCE-trial-hippo", "[ff][induce][L2]")
{
   Setup s(kMd, "polar-predict aspc\n", kHippo);
   REQUIRE(mplpot::use_chgpen);
   REQUIRE_FALSE(polpot::use_tholed);
   fillHistory();

   struct State
   {
      std::vector<real> uind, udir;
      int nualt;
      std::vector<std::vector<real>> slots;
      State()
         : uind(grab3(tinker::uind))
         , udir(grab3(tinker::udir))
         , nualt(tinker::nualt)
      {
         for (int i = 0; i < maxualt; ++i)
            slots.push_back(grab3(*kUd[i]));
      }
   };
   auto same = [](const State& a, const State& b) {
      bool ok = sameBits(a.uind, b.uind) and sameBits(a.udir, b.udir) and a.nualt == b.nualt;
      for (size_t i = 0; i < a.slots.size(); ++i)
         ok = ok and sameBits(a.slots[i], b.slots[i]);
      return ok;
   };

   const State before;
   for (auto history : {InducedTrial::History::USE, InducedTrial::History::BYPASS}) {
      {
         InducedTrial trial(history);
         nudge(19);
         energy(calc::v1);
         REQUIRE_FALSE(sameBits(grab3(uind), before.uind));
      }
      REQUIRE(same(State(), before));
   }

   s.session.end();
}

// Exchange polarization scales the polarizabilities by matrices found from
// the structure, which the solve of a trial overwrites. They go back with the
// induced dipoles they belong to.
TEST_CASE("INDUCE-trial-expol", "[ff][induce][L2]")
{
   Setup s(kMd, "polar-predict aspc\n", kExpol);
   REQUIRE(polpot::use_expol);
   fillHistory();

   // flat, as the snapshot copies them
   auto grab9 = [](real (*dev)[3][3]) {
      std::vector<real> v(9 * n);
      darray::copyout(g::q0, 9 * n, v.data(), &dev[0][0][0]);
      waitFor(g::q0);
      return v;
   };

   // nudge() moves the oxygen and the ion alike, which keeps their overlap
   auto moveIon = [] {
      std::vector<pos_prec> xb = grab1(xpos);
      xb[3] += 0.01;
      darray::copyin(g::q0, n, xpos, xb.data());
      waitFor(g::q0);
      copyPosToXyz(true);
   };

   const auto scale0 = grab9(polscale), inv0 = grab9(polinv);
   for (auto history : {InducedTrial::History::USE, InducedTrial::History::BYPASS}) {
      {
         InducedTrial trial(history);
         moveIon();
         energy(calc::v1);
         REQUIRE_FALSE(sameBits(grab9(polscale), scale0));
         REQUIRE_FALSE(sameBits(grab9(polinv), inv0));
      }
      REQUIRE(sameBits(grab9(polscale), scale0));
      REQUIRE(sameBits(grab9(polinv), inv0));
   }

   s.session.end();
}

// A solver that throws inside a trial must not leave the bypass switched on
// for whatever the process runs next.
TEST_CASE("INDUCE-trial-unwinds", "[ff][induce][L2]")
{
   Setup s(kMd);
   fillHistory();
   const Induced before;

   auto failingTrial = []() {
      InducedTrial trial(InducedTrial::History::BYPASS);
      nudge(19);
      energy(calc::v1);
      induceNotConverged(udir, udirp);
   };
   REQUIRE_THROWS_AS(failingTrial(), FatalError);

   REQUIRE_FALSE(induceHistoryBypassed());
   REQUIRE(induceGuess() == UGuess::PREDICT);
   const Induced after;
   REQUIRE(sameDipoles(after, before));
   REQUIRE(sameHistory(after, before));

   // the next trial starts as the first did
   {
      InducedTrial trial(InducedTrial::History::USE);
      REQUIRE(induceGuess() == UGuess::PREDICT);
   }

   s.session.end();
}

TEST_CASE("INDUCE-trial-no-polar", "[ff][induce][L2]")
{
   Setup s(kMd, "polarizeterm none\n");
   REQUIRE_FALSE(use(Potent::POLAR));
   const double eps = testGetEps(1.0e-4, 1.0e-8);

   energy(calc::v1);
   const double e0 = esum;
   {
      InducedTrial trial(InducedTrial::History::USE);
      energy(calc::v1);
      COMPARE_REALS(esum, e0, eps);
   }
   {
      InducedTrial trial(InducedTrial::History::BYPASS);
      REQUIRE(induceHistoryBypassed());
      energy(calc::v1);
      COMPARE_REALS(esum, e0, eps);
   }
   REQUIRE_FALSE(induceHistoryBypassed());

   s.session.end();
}

namespace {
// A step of constant velocity, small enough for the predictor to follow.
void glide()
{
   std::vector<pos_prec> xb = grab1(xpos), yb = grab1(ypos);
   for (int i = 0; i < n; ++i) {
      xb[i] += 0.002 * std::sin(1.7 * i);
      yb[i] += 0.002 * std::cos(2.3 * i);
   }
   darray::copyin(g::q0, n, xpos, xb.data());
   darray::copyin(g::q0, n, ypos, yb.data());
   waitFor(g::q0);
   copyPosToXyz(true);
}

// A volume move of a set size, put back however the case ends.
struct VolumeMoveScope
{
   double volmove;
   std::string volscale;

   VolumeMoveScope(double move)
      : volmove(bath::volmove)
      , volscale(FstrView(bath::volscale).trim())
   {
      bath::volmove = move;
      FstrView(bath::volscale) = "MOLECULAR";
   }

   ~VolumeMoveScope()
   {
      bath::volmove = volmove;
      FstrView(bath::volscale) = volscale;
   }
};

double rmsDiff(const std::vector<real>& a, const std::vector<real>& b)
{
   double sum = 0;
   for (size_t k = 0; k < a.size(); ++k)
      sum += (double(a[k]) - b[k]) * (double(a[k]) - b[k]);
   return std::sqrt(sum / a.size());
}

// Takes a step and returns how far the predicted dipoles were from the solved.
double predictorError()
{
   REQUIRE(induceGuess() == UGuess::PREDICT);
   real(*u)[3] = work01_, (*up)[3] = twoDipoleSets() ? work02_ : nullptr;
   ulspredSum(u, up);
   const std::vector<real> guess = grab3(u);
   glide();
   energy(calc::v1);
   return rmsDiff(guess, grab3(uind));
}

// A Monte Carlo volume move takes no time. Its trial starts from the dipoles of
// the step and saves none to the history, accepted or not, so that the predictor
// misses the next steps by little more than the move changed the dipoles.
void volumeMove(const System& sys, const std::string& keyextra)
{
   Setup s(kMd, "randomseed 1\npolar-predict aspc\npolar-eps 0.0000001\n" + keyextra, sys);
   REQUIRE(use(Potent::POLAR));
   REQUIRE(bound::use_bounds);
   REQUIRE(induceHistoryUsable());
   for (int step = 0; step < 24; ++step) {
      glide();
      energy(calc::v1);
   }
   VolumeMoveScope scope(0.002 * boxVolume());

   double usual = 0;
   for (int k = 0; k < 4; ++k)
      usual = std::max(usual, predictorError());

   // the barostat owns device arrays, so it has to go before the session ends
   {
      MonteCarloBarostat mc;
      const int nu = nualt;
      auto history = []() {
         std::vector<std::vector<real>> h;
         for (int i = 0; i < maxualt; ++i)
            h.push_back(grab3(*kUd[i]));
         return h;
      };
      const auto before = history();
      const auto u0 = grab3(uind);

      // an old energy far below any trial energy rejects the move
      const double vol0 = boxVolume();
      monteCarloBarostat(-1.0e30, 298., false, false);
      REQUIRE(boxVolume() == vol0);
      REQUIRE(nualt == nu);
      REQUIRE(sameBits(grab3(uind), u0));
      REQUIRE(history() == before);

      // and one far above accepts it
      monteCarloBarostat(1.0e30, 298., false, false);
      REQUIRE(boxVolume() != vol0);
      REQUIRE(nualt == nu);
      REQUIRE(history() == before);
      const auto u1 = grab3(uind);
      REQUIRE_FALSE(sameBits(u1, u0));

      // the trial converged to the dipoles of a solve from the direct guess
      {
         InducedTrial trial(InducedTrial::History::BYPASS);
         energy(calc::v1);
         REQUIRE(rmsDiff(grab3(uind), u1) < 1.0e-6);
      }

      const double moved = rmsDiff(u1, u0);
      for (int k = 0; k < 4; ++k) {
         const double err = predictorError();
         CAPTURE(k, usual, moved);
         // the weights of the predictor on the new dipoles add up to at most 3.5
         REQUIRE(err < usual + 4 * moved);
      }
   }

   s.session.end();
}
}

TEST_CASE("INDUCE-volume-move", "[ff][induce][L2]")
{
   SECTION("AMOEBA")
   {
      volumeMove(kWater, "");
   }
   SECTION("HIPPO")
   {
      volumeMove(kHippo, "");
   }
#if TINKER_GPULANG_CUDA
   SECTION("dual topology")
   {
      volumeMove(kWater, "lambda-deriv2\n");
   }
#endif
}
