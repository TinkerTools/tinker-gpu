#include "ff/amoeba/emdt.h"
#include "ff/amoeba/emplar.h"
#include "ff/amoeba/empole.h"
#include "ff/amoeba/induce.h"
#include "ff/amoeba/mpolestate.h"
#include "ff/atom.h"
#include "ff/dlmda.h"
#include "ff/efep.h"
#include "ff/elec.h"
#include "ff/energy.h"
#include "ff/modamoeba.h"
#include "ff/potent.h"
#include "ff/pyramid.h"
#include "tool/error.h"
#include "tool/xtesthelper.h"

#include "test.h"
#include "testrt.h"
#include "tinker9.h"
#include <tinker/detail/mutant.hh>

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

using namespace tinker;

// Dual topology electrostatics, which needs the CUDA platform. It is the default, and ELE-SINGLETOPO turns it off.
#if TINKER_GPULANG_CUDA

namespace {
struct Fixture
{
   const char* key; ///< Key, under test/file.
   double lo, hi;   ///< Main lambdas where the ligand is uncoupled and fully coupled.
   std::vector<double> at;
   const char* extra = "";
   const char* xyz = "mutate/water2.xyz";
   const char* prm = "commit_6fe8e913/water03.prm";
};

const char* const kIonXyz = "testlmda/ionwat.xyz";
const char* const kIonPrm = "commit_ebe3611e/amoeba09.prm";

// Each key drives the electrostatics and the polarization by one map. Van der
// Waals is left out, so that the total energy is theirs.
const Fixture kFixtures[] = {
   // a cubic weight, Ewald and not
   {"mutate/076_water_adt_ye_l05.key", 0, 1, {0.0, 0.3, 0.7, 1.0}},
   {"mutate/077_water_adt_ne_l05.key", 0, 1, {0.4}},
   {"mutate/124_water_exf_adt_l05.key", 0, 1, {0.4}},
   // an ion for a ligand, so that the cell has a net charge
   {"testlmda/26_ionwat_pol_ewald_l05.key", 0, 1, {0.4, 0.8}, "", kIonXyz, kIonPrm},
   // nothing but the ligand, so that one state has nothing in it
   {"mutate/076_water_adt_ye_l05.key", 0, 1, {0.6}, "ligand -7 30\n"},
   // the charging leg of either ligand of a relative run; the third has the
   // multipoles alone, which no kernel fuses
   {"testlmda/12_water_rels_lig1_l085.key", 0.7, 1, {0.85}},
   {"testlmda/13_water_rels_lig2_l015.key", 0.3, 0, {0.15}},
   {"testlmda/14_water_rels_lig1_ne_l085.key", 0.7, 1, {0.85}},
   {"testlmda/15_water_rels_lig1_nlist_exf_l085.key", 0.7, 1, {0.85}},
   // sites whose multipoles follow their pyramidality
   {"pyramid/lmda_list.key", 0, 1, {0.4}, "", "pyramid/clus.xyz", "pyramid/pyramid.prm"},
   {"pyramid/lmda_exf.key", 0, 1, {0.4}, "", "pyramid/clus.xyz", "pyramid/pyramid.prm"},
};

struct Setup
{
   TestLmdaFlagReset lmdaReset;
   std::string xyz;
   const char* argv[4];
   TestFile fxyz, fkey, fprm;
   TestSession session;

   Setup(const Fixture& fx, int rc, const std::string& extra, bool init = true)
      : xyz(testBaseName(fx.xyz))
      , argv{"dummy", xyz.c_str(), "-k", "emdt.key"}
      , fxyz(std::string(TINKER9_DIRSTR "/test/file/") + fx.xyz)
      , fkey(std::string(TINKER9_DIRSTR "/test/file/") + fx.key, "emdt.key",
           std::string("\nvdwterm none\npolar-eps 0.000001\n") + fx.extra + extra)
      , fprm(std::string(TINKER9_DIRSTR "/test/file/") + fx.prm)
      , session(4, argv)
   {
      rc_flag = rc;
      if (init)
         session.init();
   }
};

constexpr int kAnalyz = calc::xyz | calc::mass | calc::vmask;
constexpr int kDynam = kAnalyz & ~calc::analyz;

struct Result
{
   double e = 0, em = 0, v[9] = {};
   std::vector<double> g;
   // lambda derivatives
   double e1 = 0, em1 = 0, e2 = 0, em2 = 0, v1[9] = {};
   std::vector<double> g1;
   LmdaFn w;
};

std::vector<double> flat(const grad_prec* gx, const grad_prec* gy, const grad_prec* gz)
{
   std::vector<double> x(n), y(n), z(n), g(3 * n);
   copyGradient(calc::grad, x.data(), y.data(), z.data(), gx, gy, gz);
   for (int i = 0; i < n; ++i)
      g[3 * i] = x[i], g[3 * i + 1] = y[i], g[3 * i + 2] = z[i];
   return g;
}

Result evaluate(double lmda, int vers = calc::v1)
{
   lambda = lmda;
   energy(vers);
   Result r;
   const bool split = rc_flag & calc::analyz;
   r.e = esum, r.em = split ? energy_em : 0;
   r.e1 = dedl, r.e2 = d2edl2;
   r.em1 = split ? demdl : 0, r.em2 = split ? d2emdl2 : 0;
   if (vers & calc::virial)
      for (int i = 0; i < 9; ++i)
         r.v[i] = vir[i], r.v1[i] = dvirdl[i];
   if (vers & calc::grad) {
      r.g = flat(gx, gy, gz);
      if (dfdlx)
         r.g1 = flat(dfdlx, dfdly, dfdlz);
   }
   r.w = lmdaPwrChain(polarChain(), epdtexp, true);
   return r;
}

// What the mix of the end states s0 and s1 has to be at the weight w.
void compareMix(const Result& r, const Result& s0, const Result& s1, bool split, bool virial)
{
   const double eps = testGetEps(2.0e-3, 1.0e-5), epsv = testGetEps(6.0e-3, 1.0e-4);
   // the lambda derivatives scale with the slope of the weight
   const double d1 = r.w.d1, d2 = r.w.d2, f = r.w.f;
   const double big1 = std::max(1.0, std::fabs(d1)), big2 = std::max(1.0, std::fabs(d2));
   COMPARE_REALS(r.e, (1 - f) * s0.e + f * s1.e, eps);
   COMPARE_REALS(r.e1, d1 * (s1.e - s0.e), eps * big1);
   COMPARE_REALS(r.e2, d2 * (s1.e - s0.e), eps * big2);
   if (split) {
      COMPARE_REALS(r.em, (1 - f) * s0.em + f * s1.em, eps);
      COMPARE_REALS(r.em1, d1 * (s1.em - s0.em), eps * big1);
      COMPARE_REALS(r.em2, d2 * (s1.em - s0.em), eps * big2);
   }
   REQUIRE((int)r.g1.size() == 3 * n);
   for (int i = 0; i < 3 * n; ++i) {
      COMPARE_REALS(r.g[i], (1 - f) * s0.g[i] + f * s1.g[i], eps);
      COMPARE_REALS(r.g1[i], d1 * (s1.g[i] - s0.g[i]), eps * big1);
   }
   if (virial) {
      for (int i = 0; i < 9; ++i) {
         COMPARE_REALS(r.v[i], (1 - f) * s0.v[i] + f * s1.v[i], epsv);
         COMPARE_REALS(r.v1[i], d1 * (s1.v[i] - s0.v[i]), epsv * big1);
      }
   }
}

// What two ways to the same results have to agree on.
void compareSame(const Result& a, const Result& b)
{
   const double eps = testGetEps(1.0e-3, 1.0e-7), epsv = testGetEps(6.0e-3, 1.0e-6);
   const double big1 = std::max(1.0, std::fabs(b.w.d1)), big2 = std::max(1.0, std::fabs(b.w.d2));
   COMPARE_REALS(a.e, b.e, eps);
   COMPARE_REALS(a.e1, b.e1, eps * big1);
   COMPARE_REALS(a.e2, b.e2, eps * big2);
   for (size_t i = 0; i < b.g.size(); ++i)
      COMPARE_REALS(a.g[i], b.g[i], eps);
   for (size_t i = 0; i < b.g1.size(); ++i)
      COMPARE_REALS(a.g1[i], b.g1[i], eps * big1);
   for (int i = 0; i < 9; ++i) {
      COMPARE_REALS(a.v[i], b.v[i], epsv);
      COMPARE_REALS(a.v1[i], b.v1[i], epsv * big1);
   }
}
}

// The end states are those of single topology electrostatics, which the tests
// of mutate.cpp and testlmda.cpp hold against Tinker, so they are taken from
// it. In between, every result has to be their mix, both in the fused kernel of
// dynamics and in the separate kernels of analysis.
TEST_CASE("EMDT-mix", "[ff][mutate][emdt][L2]")
{
   for (const Fixture& fx : kFixtures) {
      INFO(fx.key << " " << fx.extra);
      Result s0, s1;
      {
         Setup s(fx, kAnalyz, "ele-singletopo\n");
         REQUIRE(use_epdt);
         REQUIRE(use_emast);
         REQUIRE_FALSE(use_emdt);
         REQUIRE(pyramidOn() == (std::string(fx.key).compare(0, 8, "pyramid/") == 0));
         s0 = evaluate(fx.lo);
         REQUIRE(elam == 0);
         s1 = evaluate(fx.hi);
         REQUIRE(elam == 1);
         s.session.end();
      }

      for (int rc : {kAnalyz, kDynam}) {
         const bool split = rc & calc::analyz;
         INFO((split ? "analysis" : "fused"));
         Setup s(fx, rc, "ele-dualtopo\n");
         REQUIRE(use_emdt);
         REQUIRE_FALSE(use_emast);
         REQUIRE(useEmplar() == (not split and use(Potent::POLAR)));
         for (double x : fx.at) {
            INFO("lambda " << x);
            const Result r = evaluate(x);
            REQUIRE(r.w.f == Approx(std::pow(plam, epdtexp)));
            compareMix(r, s0, s1, split, true);

            // the other versions against the first
            const double eps = testGetEps(1.0e-3, 1.0e-6);
            const Result r4 = evaluate(x, calc::v4), r5 = evaluate(x, calc::v5), r6 = evaluate(x, calc::v6);
            const Result r0 = evaluate(x, calc::v0);
            COMPARE_REALS(r0.e, r.e, eps);
            COMPARE_REALS(r4.e, r.e, eps);
            compareMix(r4, s0, s1, split, false);
            for (int i = 0; i < 3 * n; ++i) {
               COMPARE_REALS(r5.g[i], r.g[i], eps);
               COMPARE_REALS(r6.g[i], r.g[i], eps);
            }
            for (int i = 0; i < 9; ++i)
               COMPARE_REALS(r6.v[i], r.v[i], testGetEps(6.0e-3, 1.0e-5));
            if (split) {
               const Result r3 = evaluate(x, calc::v3);
               COMPARE_REALS(r3.e, r.e, eps);
               REQUIRE(countReduce(nem) > 0);
            }
         }
         s.session.end();
      }
   }
}

// Both end states at once against one after the other. The solver starts from the predictor, whose histories the two
// ways share, so that either way can follow the other.
TEST_CASE("EMDT-both", "[ff][mutate][emdt][L2]")
{
   struct OneByOne
   {
      ~OneByOne()
      {
         emdtOneByOne(false);
      }
   } reset;
   // the last one has no lambda derivatives
   const Fixture window = {"mutate/169_water_adt_d1_x2_l06.key", 0, 1, {0.6},
      "multipoleterm\nele-lmda-map exp\nlambda-mode fep\nlambda-window 0.6\nlambda-window 0.3\n"};
   // the two ligands of this one are in the same place, one of them always without its multipoles
   const Fixture same = {"mutate/185_water2ovl_rels_ye_lig1_ex3_l085.key", 0.7, 1, {0.85}, "", "mutate/water2ovl.xyz"};
   for (const Fixture& fx : {kFixtures[0], kFixtures[3], kFixtures[5], kFixtures[6], window, same}) {
      INFO(fx.key);
      Setup s(fx, kDynam, "polar-predict aspc\n");
      const double x = fx.at[fx.at.size() > 2];
      // free energy perturbation has its energies from one state after the other
      for (int vers : {calc::v1, calc::v4, calc::v5, calc::v6}) {
         INFO("version " << vers);
         emdtOneByOne(true);
         const Result b = evaluate(x, vers);
         REQUIRE_FALSE(emdtTookBoth());
         emdtOneByOne(false);
         const Result a = evaluate(x, vers);
         REQUIRE(emdtTookBoth() == not(use_fep and (vers & calc::energy)));
         compareSame(a, b);
      }
      // an energy without derivatives takes one state after the other
      const Result b = evaluate(x, calc::v4), a = evaluate(x, calc::v0);
      COMPARE_REALS(a.e, b.e, testGetEps(1.0e-3, 1.0e-7));

      // in steps, as in dynamics
      for (int step = 0; step < maxualt + 4; ++step) {
         const std::vector<pos_prec> x0 = [] {
            std::vector<pos_prec> v(n);
            darray::copyout(g::q0, n, v.data(), xpos);
            waitFor(g::q0);
            return v;
         }();
         std::vector<pos_prec> x1 = x0;
         for (int i = 0; i < n; ++i)
            x1[i] += 1.0e-3 * std::sin(1.0 + i);
         darray::copyin(g::q0, n, xpos, x1.data());
         waitFor(g::q0);
         copyPosToXyz(true);
         emdtOneByOne(step % 3 == 0);
         evaluate(x, use_fep ? calc::v5 : calc::v4);
         REQUIRE(emdtTookBoth() == (step % 3 != 0));
      }
      DtPass pass[2];
      dtPasses(pass);
      for (const DtPass& p : pass)
         REQUIRE(induceLoadHistory(p.mask) >= maxualt);
      emdtOneByOne(true);
      const Result d = evaluate(x);
      emdtOneByOne(false);
      const Result c = evaluate(x);
      compareSame(c, d);
      s.session.end();
   }

   // what the kernels for both cannot do: no Ewald, an external field, a state with nothing in it, pyramid sites
   for (int k : {1, 2, 4, 9}) {
      INFO(kFixtures[k].key << " " << kFixtures[k].extra);
      Setup s(kFixtures[k], kDynam, "");
      evaluate(kFixtures[k].at[0]);
      REQUIRE_FALSE(emdtTookBoth());
      s.session.end();
   }
}

// A solve for both that fails is repeated for both after the atoms have been wiggled, and leaves nothing behind.
TEST_CASE("EMDT-both-retry", "[ff][mutate][emdt][L2]")
{
   Setup s(kFixtures[0], kDynam | calc::vel | calc::md, "induce-wiggle\nintegrator verlet\n", false);
   testMdInit(0, 0);
   s.session.init();
   evaluate(0.3);
   induceNotConverged(udir, udirp);
   REQUIRE(induceFailed());
   const Result a = evaluate(0.3);
   REQUIRE(emdtTookBoth());
   REQUIRE_FALSE(induceFailed());
   const Result b = evaluate(0.3);
   compareSame(a, b);
   s.session.end();
}

// The multipoles that are reported are those that the energy has, with the ligand at the weight of its state.
TEST_CASE("EMDT-physical", "[ff][mutate][emdt][L2]")
{
   Setup s(kFixtures[0], kDynam, "");
   auto charges = [] {
      std::vector<real> q(MPL_TOTAL * n);
      darray::copyout(g::q0, n, reinterpret_cast<real(*)[MPL_TOTAL]>(q.data()), rpole);
      waitFor(g::q0);
      return q;
   };
   const double w = evaluate(0.3).w.f;
   mpoleEnsurePhysical();
   const std::vector<real> q = charges();
   mpoleUseOrig(false);
   const std::vector<real> q1 = charges();
   REQUIRE(std::fabs(w - 0.3) > 0.1);
   for (int i = 0; i < n; ++i)
      COMPARE_REALS(q[MPL_TOTAL * i], (mutant::mutg[i] ? w : 1) * q1[MPL_TOTAL * i], 1.0e-5);
   s.session.end();
}

// Every lambda derivative and the force against central differences of the run
// itself.
TEST_CASE("EMDT-numerical", "[ff][mutate][emdt][L3]")
{
   for (int k : {0, 3, 5}) {
      const Fixture& fx = kFixtures[k];
      INFO(fx.key);
      Setup s(fx, kDynam, "");
      REQUIRE(useEmplar());
      const double x = k == 5 ? 0.85 : 0.6, h = 2.0e-3;
      const Result r = evaluate(x), p = evaluate(x + h), m = evaluate(x - h);
      const double big = std::max({1.0, std::fabs(r.e1), std::fabs(r.e2)});
      COMPARE_REALS(r.e1, (p.e - m.e) / (2 * h), testGetEps(1.0e-2, 1.0e-3) * big);
      COMPARE_REALS(r.e2, (p.e1 - m.e1) / (2 * h), testGetEps(1.0e-2, 2.0e-3) * big);
      double biggest = 1;
      for (double g1 : r.g1)
         biggest = std::max(biggest, std::fabs(g1));
      for (int i = 0; i < 3 * n; ++i)
         COMPARE_REALS(r.g1[i], (p.g[i] - m.g[i]) / (2 * h), 1.0e-2 * biggest);
      biggest = 1;
      for (double v1 : r.v1)
         biggest = std::max(biggest, std::fabs(v1));
      for (int i = 0; i < 9; ++i)
         COMPARE_REALS(r.v1[i], (p.v[i] - m.v[i]) / (2 * h), 1.0e-2 * biggest);

      // the force on a few atoms, of the ligand and of the rest
      const std::vector<pos_prec> x0 = [] {
         std::vector<pos_prec> v(n);
         darray::copyout(g::q0, n, v.data(), xpos);
         waitFor(g::q0);
         return v;
      }();
      for (int i : {0, 1, 4, n - 1}) {
         INFO("atom " << i + 1);
         const double d = 5.0e-3;
         double e[2];
         for (int side : {0, 1}) {
            std::vector<pos_prec> v = x0;
            v[i] += side ? d : -d;
            darray::copyin(g::q0, n, xpos, v.data());
            waitFor(g::q0);
            copyPosToXyz(true);
            e[side] = evaluate(x, calc::v0).e;
         }
         COMPARE_REALS(r.g[3 * i], (e[1] - e[0]) / (2 * d), 5.0e-2);
      }
      s.session.end();
   }
}

// Where the ligand is all there is to polarize, the state without it has no
// induced dipoles, and those of an earlier lambda do not stay in their place.
TEST_CASE("EMDT-lone-ligand", "[ff][mutate][emdt][L2]")
{
   auto largest = [] {
      std::vector<real> u(6 * n);
      darray::copyout(g::q0, n, reinterpret_cast<real (*)[3]>(&u[0]), uind);
      darray::copyout(g::q0, n, reinterpret_cast<real (*)[3]>(&u[3 * n]), uinp);
      waitFor(g::q0);
      double top = 0;
      for (real x : u)
         top = std::max(top, (double)std::fabs(x));
      return top;
   };
   const Fixture fx = {"mutate/169_water_adt_d1_x2_l06.key", 0, 1, {},
      "multipoleterm\nele-lmda-map exp\nligand -7 30\n"};
   for (bool dual : {true, false}) {
      Setup s(fx, kDynam, dual ? "" : "ele-singletopo\n");
      REQUIRE(use_emdt == dual);
      for (int vers : {calc::v0, calc::v1}) {
         INFO("dual " << dual << " version " << vers);
         REQUIRE(std::fabs(evaluate(0.6, vers).e) > 1);
         REQUIRE(largest() > 0.01);
         REQUIRE(std::fabs(evaluate(0, vers).e) < 1.0e-6);
         REQUIRE(largest() == 0);
      }
      s.session.end();
   }
}

// Without finish() the accumulators are back as they were.
TEST_CASE("EMDT-unwinds", "[ff][mutate][emdt][L2]")
{
   Setup s(kFixtures[0], kDynam, "");
   const Result r = evaluate(0.5);
   const auto e0 = em;
   const auto v0 = vir_em;
   const auto x0 = demx;
   try {
      DtPass pass[2];
      dtPasses(pass);
      EmdtState state(calc::v1, pass[1]);
      REQUIRE(em != e0);
      REQUIRE(vir_em != v0);
      REQUIRE(demx != x0);
      throw FatalError("");
   } catch (const FatalError&) {}
   REQUIRE(em == e0);
   REQUIRE(vir_em == v0);
   REQUIRE(demx == x0);
   COMPARE_REALS(energyReduce(eng_buf_elec), r.e, testGetEps(1.0e-4, 1.0e-8));
   s.session.end();
}

// Where dual topology electrostatics is not available, or is turned off, a run
// without ELE-DUALTOPO has the single topology one and is not refused.
TEST_CASE("EMDT-default", "[ff][mutate][emdt][L2]")
{
   auto topology = [](const Fixture& fx, const std::string& extra, bool dual) {
      INFO(fx.key << " " << extra);
      for (int rc : {kAnalyz, kDynam}) {
         Setup s(fx, rc, extra);
         REQUIRE(use_emdt == dual);
         REQUIRE(use_emast == (use_edlmda and not dual));
         energy(calc::v1);
         REQUIRE(std::isfinite(esum));
         s.session.end();
      }
   };
   const char* water = "testlmda/water2.xyz";
   topology(kFixtures[0], "", true);
   topology(kFixtures[0], "ele-dualtopo\n", true);
   topology(kFixtures[0], "ele-singletopo\n", false);
   // two lambdas
   topology(kFixtures[0], "pol-lmda-exp 2\n", false);
   // single topology polarization
   topology({"mutate/095_water_lmda_mp05.key", 0, 1, {}, "lambda-deriv\n"}, "", false);
   // charge flux
   topology({"testlmda/179_water_pol_flux_ewald_dt_l04.key", 0, 1, {}, "", water, "commit_6bd0b6fd/water03.prm"}, "",
      false);
   // the multipoles alone
   topology(kFixtures[0], "polarizeterm none\n", false);
   // lambdas that are equal because they were set so, not by a map
   const Fixture held = {"mutate/137_water_apm_ast_epin_l05.key", 0, 1, {},
      "pol-dualtopo\nele-lambda 0.5\npol-lambda 0.5\n"};
   topology(held, "", false);
   topology(held, "ele-dualtopo\n", true);
   // Nor do maps that no main lambda goes through make them so. Whether the two are equal, as they may be in one window
   // and not in the next, leaves the topology as it is.
   const char* bare = "mutate/003_water_ye_m05.key";
   const std::string maps = "pol-dualtopo\nele-lmda-map exp\npol-lmda-map exp\nele-lambda 0.5\n";
   topology({bare, 0, 1, {}, ""}, maps + "pol-lambda 0.5\n", false);
   topology({bare, 0, 1, {}, ""}, maps + "pol-lambda 0.4\n", false);
   topology({bare, 0, 1, {}, ""}, maps + "pol-lambda 0.5\nele-dualtopo\n", true);
}

// Every method that samples lambda has the energy, the force and the slope of a
// run without one.
TEST_CASE("EMDT-modes", "[ff][mutate][emdt][fep][L2]")
{
   // dual topology polarization by its keyword, without LAMBDA-DERIV2
   const Fixture fx = {"mutate/169_water_adt_d1_x2_l06.key", 0, 1, {}, "multipoleterm\nele-lmda-map exp\n"};
   const double at[] = {0.3, 0.6};
   const double eps = testGetEps(2.0e-3, 1.0e-5);
   std::vector<Result> ref;
   {
      Setup s(fx, kDynam, "lambda-deriv\n");
      REQUIRE(use_emdt);
      for (double x : at)
         ref.push_back(evaluate(x));
      s.session.end();
   }
   for (std::string mode : {"ost", "meta", "abf", "ti", "fep"}) {
      INFO(mode);
      const bool windows = mode == "ti" or mode == "fep";
      Setup s(fx, kDynam, "lambda-mode " + mode + "\n" + (windows ? "lambda-window 0.6\nlambda-window 0.3\n" : ""));
      REQUIRE(use_emdt);
      REQUIRE(useEmplar());
      REQUIRE((use_ost or use_meta or use_abf or use_ti or use_fep));
      for (int k : {0, 1}) {
         INFO("lambda " << at[k]);
         const Result r = evaluate(at[k]);
         COMPARE_REALS(r.e, ref[k].e, eps);
         for (int i = 0; i < 3 * n; ++i)
            COMPARE_REALS(r.g[i], ref[k].g[i], eps);
         if (not use_fep)
            COMPARE_REALS(r.e1, ref[k].e1, eps);
      }
      if (use_fep) {
         // the trial energies are on the line between the end states
         const double trial[] = {0, 0.3, 0.8, 1};
         double e[4], native, w[4];
         for (int k = 0; k < 4; ++k) {
            lambda = trial[k];
            energy(calc::energy);
            w[k] = lmdaPwrChain(polarChain(), epdtexp, true).f;
         }
         lambda = at[1];
         efepTrial(4, trial, e, native);
         REQUIRE(std::fabs(e[3] - e[0]) > 1);
         COMPARE_REALS(native, ref[1].e, eps);
         for (int k : {1, 2})
            COMPARE_REALS(e[k], (1 - w[k]) * e[0] + w[k] * e[3], eps);
      }
      s.session.end();
   }
}

// What ELE-DUALTOPO cannot do is refused, and where lambda leaves the
// electrostatics alone it changes nothing.
TEST_CASE("EMDT-refused", "[ff][mutate][emdt][L2]")
{
   auto refused = [](const Fixture& fx, const std::string& extra, const std::string& what) {
      INFO(fx.key << " " << extra);
      Setup s(fx, kAnalyz, "ele-dualtopo\n" + extra, false);
      try {
         s.session.init();
         FAIL("not refused");
      } catch (const FatalError& err) {
         REQUIRE(std::string(err.what()).find(what) != std::string::npos);
      }
   };
   // single topology polarization
   refused({"mutate/095_water_lmda_mp05.key", 0, 1, {}, "lambda-deriv\n"}, "", "POL-DUALTOPO");
   // two lambdas
   refused(kFixtures[0], "pol-lmda-exp 2\n", "one lambda");
   // both keywords
   refused(kFixtures[0], "ele-singletopo\n", "exclude");
   // charge flux
   refused({"testlmda/179_water_pol_flux_ewald_dt_l04.key", 0, 1, {}, "", "testlmda/water2.xyz",
              "commit_6bd0b6fd/water03.prm"},
      "", "charge flux");

   SECTION("van der Waals leg")
   {
      const Fixture fx = {"testlmda/06_water_ast_vonly_l05.key", 0, 1, {}};
      Setup s(fx, kAnalyz, "ele-dualtopo\n");
      REQUIRE_FALSE(use_emdt);
      energy(calc::v1);
      s.session.end();
   }
}
#endif
