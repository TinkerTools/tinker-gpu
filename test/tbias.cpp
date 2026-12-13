#include "ff/egvop.h"
#include "ff/energy.h"
#include "ff/evalence.h"
#include "ff/potent.h"
#include "ff/tbias.h"
#include "md/misc.h"
#include "tool/xtesthelper.h"
#include <tinker/detail/tbias.hh>
#include <tinker/detail/units.hh>
#include <tinker/routines.h>

#include "test.h"
#include "testrt.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <sys/wait.h>
#include <vector>

using namespace tinker;

// Tests of the torsional bias (TORSION-BIAS), following test_tbias.f on its
// trpcage fixture: a 2-fold bias of 2.0 at 180 degrees on the 3 torsions of
// classes 3 1 2 3, whose torsion parameter it raises from 1.646 to 3.646.

namespace {
const std::string kBias = "torsion-bias 3 1 2 3 2.0 180.0 2\n";

// The trpcage fixture with the given key lines added to its key file.
struct Trpcage
{
   TestFile fx, fk, fp;
   Trpcage(const std::string& keys)
      : fx(TINKER9_DIRSTR "/test/file/trpcage/trpcage.xyz", "trpcage.xyz")
      , fk(TINKER9_DIRSTR "/test/file/trpcage/trpcage.key", "trpcage.key", keys)
      , fp(TINKER9_DIRSTR "/test/file/commit_6fe8e913/amoebapro13.prm")
   {}
};

const char* kArgv[] = {"dummy", "trpcage.xyz"};

// The energy, gradient and virial of every version without analysis.
struct Versions
{
   static constexpr int nv = 5;
   const int vers[nv] = {calc::v0, calc::v1, calc::v4, calc::v5, calc::v6};
   energy_prec e[nv] = {};
   std::vector<double> g[nv];
   double v[nv][9] = {};
};

Versions evalVersions(const std::string& keys, bool acc = false)
{
   Trpcage f(keys);
   TestSession session(2, kArgv);
   if (acc)
      session.useAccKernels();
   rc_flag = calc::xyz | calc::mass | calc::energy | calc::grad | calc::virial;
   session.init();
   Versions r;
   for (int k = 0; k < Versions::nv; ++k) {
      const int vers = r.vers[k];
      energy(vers);
      copyEnergy(vers, &r.e[k]);
      if (vers & calc::grad)
         copyGradientFlat(vers, r.g[k]);
      if (vers & calc::virial)
         for (int iv = 0; iv < 9; ++iv)
            r.v[k][iv] = vir[iv];
   }
   session.end();
   return r;
}

// The energy terms found with analysis.
struct Analysis
{
   double esum, et, etb;
   int ntb, count;
   int itb[4]; // atoms of the first biased torsion, 1-based
};

Analysis evalAnalysis(const std::string& keys, bool acc = false)
{
   Trpcage f(keys);
   TestSession session(2, kArgv);
   if (acc)
      session.useAccKernels();
   rc_flag = calc::xyz | calc::vmask;
   session.init();
   energy(calc::v3);
   Analysis a;
   a.esum = esum;
   a.et = use(Potent::TORSION) ? energy_et : 0;
   a.etb = use(Potent::TBIAS) ? energy_etb : 0;
   a.ntb = use(Potent::TBIAS) ? ntbias : 0;
   a.count = use(Potent::TBIAS) ? countBondedTerm(Potent::TBIAS) : 0;
   for (int j = 0; j < 4; ++j)
      a.itb[j] = a.ntb > 0 ? tbias::itbias[j] : 0;
   session.end();
   return a;
}

// Requires the two runs to agree in every version.
void requireSameVersions(const Versions& a, const Versions& b)
{
   const double eps_e = testGetEps(1.0e-4, 1.0e-8);
   const double eps_g = testGetEps(1.0e-4, 1.0e-8);
   const double eps_v = testGetEps(1.0e-3, 1.0e-7);
   for (int k = 0; k < Versions::nv; ++k) {
      const int vers = a.vers[k];
      CAPTURE(vers);
      if (vers & calc::energy)
         COMPARE_REALS(a.e[k], b.e[k], eps_e);
      if (vers & calc::grad)
         testRequireNear(a.g[k], b.g[k], eps_g);
      if (vers & calc::virial)
         for (int iv = 0; iv < 9; ++iv)
            COMPARE_REALS(a.v[k][iv], b.v[k][iv], eps_v);
   }
}
}

TEST_CASE("TBIAS-equiv", "[ff][tbias][L1]")
{
   // the bias equals the same change made to the torsion parameter, in every
   // version, with the torsion in the fused kernel and the bias on its own
   const std::string tors = "torsionterm only\n";
   const auto biased = evalVersions(tors + "tbiasterm\n" + kBias);
   const auto summed = evalVersions(tors + "torsion 3 1 2 3 -3.805 0.0 1 3.646 180.0 2 1.239 0.0 3\n");
   requireSameVersions(biased, summed);

   // analysis counts the biased torsions and keeps the bias apart from the
   // torsion energy, which it leaves as it was
   const double eps = testGetEps(1.0e-4, 1.0e-8);
   const auto plain = evalAnalysis(tors);
   const auto a = evalAnalysis(tors + "tbiasterm\n" + kBias);
   COMPARE_INTS(a.ntb, 3);
   COMPARE_INTS(a.count, 3);
   COMPARE_REALS(a.et, plain.et, eps);
   COMPARE_REALS(a.etb, summed.e[0] - plain.et, eps);
   COMPARE_REALS(a.esum, a.et + a.etb, eps);
   REQUIRE(std::fabs(a.etb) > 1.0e-3);

   // the bias line written in the reverse order of the classes
   const auto rev = evalAnalysis(tors + "tbiasterm\ntorsion-bias 3 2 1 3 2.0 180.0 2\n");
   COMPARE_INTS(rev.ntb, 3);
   COMPARE_REALS(rev.etb, a.etb, eps);

   // a bias with three Fourier terms
   const auto biased3 = evalVersions(tors + "tbiasterm\ntorsion-bias 3 1 2 3 0.5 0.0 1 2.0 180.0 2 -0.3 0.0 3\n");
   const auto summed3 = evalVersions(tors + "torsion 3 1 2 3 -3.305 0.0 1 3.646 180.0 2 0.939 0.0 3\n");
   requireSameVersions(biased3, summed3);

   // The bias alone is in the torsion unit, which the setup of the torsions
   // does not set when they are off; a unit of 1.0 in place of the 0.5 of the
   // parameter file doubles the bias, which a unit left by an earlier session
   // would not.
   const auto alone = evalAnalysis("tbiasterm only\ntorsionunit 1.0\n" + kBias);
   COMPARE_INTS(alone.ntb, 3);
   COMPARE_REALS(alone.etb, 2 * a.etb, eps);
   COMPARE_REALS(alone.esum, alone.etb, eps);
}

// the same on the OpenACC kernels, which an OpenACC build with CUDA does not
// run in TBIAS-equiv; a CUDA build repeats the CUDA kernels
TEST_CASE("TBIAS-equiv-acc", "[ff][tbias][L1]")
{
   const std::string tors = "torsionterm only\n";
   const auto biased = evalVersions(tors + "tbiasterm\n" + kBias, true);
   const auto summed = evalVersions(tors + "torsion 3 1 2 3 -3.805 0.0 1 3.646 180.0 2 1.239 0.0 3\n", true);
   requireSameVersions(biased, summed);
   const double eps = testGetEps(1.0e-4, 1.0e-8);
   const auto plain = evalAnalysis(tors, true);
   const auto a = evalAnalysis(tors + "tbiasterm\n" + kBias, true);
   COMPARE_INTS(a.count, 3);
   COMPARE_REALS(a.etb, summed.e[0] - plain.et, eps);
}

TEST_CASE("TBIAS-lambda", "[ff][tbias][L1]")
{
   // a torsional lambda scales the torsions about the central bond of a
   // biased torsion, but never the bias (test_tbias.f:test_tbias_lambda)
   TestLmdaFlagReset lmdaReset;
   const std::string keys = "torsionterm only\ntbiasterm\n" + kBias;
   const auto a = evalAnalysis(keys);
   const std::string mut = "ligand -1 304\ntors-lambda 0.3\nrotatable-bond " + std::to_string(a.itb[1]) + " " +
      std::to_string(a.itb[2]) + "\n";
   const auto b = evalAnalysis(keys + mut);
   REQUIRE(std::fabs(b.et - a.et) > 1.0e-4);
   COMPARE_REALS(b.etb, a.etb, testGetEps(1.0e-6, 1.0e-12));
}

TEST_CASE("TBIAS-respa", "[ff][tbias][L1]")
{
   // the multiple time step split puts the bias with the fast valence terms
   // only (respa.f), so it is not counted twice
   Trpcage f("tbiasterm only\n" + kBias);
   TestSession session(2, kArgv);
   rc_flag = calc::xyz | calc::mass | calc::energy | calc::grad | calc::virial;
   session.init();
   energy(calc::v4);
   const energy_prec ebias = esum;
   REQUIRE(std::fabs(ebias) > 1.0e-3);
   energy(calc::v4, RESPA_SLOW, respaTSConfig());
   COMPARE_REALS(esum, 0.0, 0.0);
   energy(calc::v4, RESPA_FAST, respaTSConfig());
   COMPARE_REALS(esum, ebias, testGetEps(1.0e-6, 1.0e-12));
   session.end();
}

TEST_CASE("TBIAS-sample", "[ff][tbias][L2]")
{
   // samples every 5 steps, counted from the start of a continued history,
   // with the bias energy at the coordinates of the step (tbiasdyn.f)
   Trpcage f("tbiasterm only\nintegrator verlet\ntorsion-bias-interval 5\n" + kBias);
   TestRemoveFileOnExit fbias("trpcage.bias");
   {
      TestSession session(2, kArgv);
      rc_flag = calc::xyz | calc::vel | calc::mass | calc::energy | calc::grad | calc::md;
      testMdInit(300.0);
      session.init();
      energy(calc::v0);
      const double ebias = esum;
      double dt = 0.001;
      tinker_f_prttbiashead(&dt);
      REQUIRE(tbias::tbiasrun);
      COMPARE_INTS(tbias::tbiasint, 5);

      for (int istep = 1; istep <= 20; ++istep)
         tbiasDyn(istep);
      tbiasAdd(tbiasTakeSamples());
      REQUIRE(tbiasTakeSamples().empty());
      COMPARE_INTS(tbias::ntbsamp, 4);
      COMPARE_INTS(tbias::ntbbuf, 4);
      for (int i = 0; i < 4; ++i) {
         COMPARE_INTS(tbias::tbstep[i], 5 * (i + 1));
         COMPARE_REALS(tbias::tblmda[i], 1.0, 0.0);
         COMPARE_REALS(tbias::tbener[i], ebias, testGetEps(1.0e-6, 1.0e-12));
         COMPARE_REALS(tbias::tbvost[i], 0.0, 0.0);
      }
      // the running average of identical samples is the sample itself
      COMPARE_REALS(tinker_f_tbiascval(), -ebias, testGetEps(1.0e-6, 1.0e-10));

      // a run continuing a history at step 23 samples at the same steps as the
      // run it continues
      tinker_f_savetbias();
      tbias::tbstep0 = 23;
      for (int istep = 1; istep <= 20; ++istep)
         tbiasDyn(istep);
      tbiasAdd(tbiasTakeSamples());
      COMPARE_INTS(tbias::ntbbuf, 4);
      for (int i = 0; i < 4; ++i)
         COMPARE_INTS(tbias::tbstep[i], 25 + 5 * i);
      tinker_f_savetbias();
      session.end();
   }

   // a later session neither samples nor writes the file of this one
   REQUIRE_FALSE(tbias::tbiasrun);
}

TEST_CASE("TBIAS-pyramid-refused", "[ff][tbias][L1]")
{
   // multipoles of pyramid sites follow the pyramidality of their centers,
   // which tinker9 does not
   testRefusedFixture("pyramid", "vac", "pyramid/clus.xyz", "pyramid/pyramid.prm",
      calc::xyz | calc::mass | calc::energy | calc::grad, "Pyramid multipole sites");
}

namespace {
// The samples of a bias file: step, time, lambda, bias energy and OST bias.
std::vector<std::vector<double>> readBiasRows(const char* fname)
{
   std::ifstream f(fname);
   std::string line;
   while (std::getline(f, line))
      if (line.find("Time (ps)") != std::string::npos)
         break;
   std::vector<std::vector<double>> rows;
   while (std::getline(f, line)) {
      std::istringstream ss(line);
      std::vector<double> v;
      for (double x; ss >> x;)
         v.push_back(x);
      if (not v.empty())
         rows.push_back(v);
   }
   return rows;
}

// The value after a label on each line of a text that holds the label.
std::vector<double> valuesAfter(const std::string& text, const std::string& label)
{
   std::vector<double> vals;
   std::istringstream ss(text);
   for (std::string line; std::getline(ss, line);) {
      auto k = line.find(label);
      if (k == std::string::npos)
         continue;
      std::istringstream rest(line.substr(k + label.size()));
      double x;
      if (rest >> x)
         vals.push_back(x);
   }
   return vals;
}

// Runs tinker9 with the given arguments apart from this program, which a
// dynamics run stopped by an end file would end, and returns its output.
std::string runTinker9(const std::string& args)
{
   const std::string cmd = std::string(TINKER9_BINDIRSTR) + "/tinker9 " + args + " > tbiasdyn.log 2>&1";
   const int rc = std::system(cmd.c_str());
   REQUIRE(WIFEXITED(rc));
   REQUIRE(WEXITSTATUS(rc) == 0);
   std::ifstream log("tbiasdyn.log");
   return std::string((std::istreambuf_iterator<char>(log)), std::istreambuf_iterator<char>());
}

// The correction -kT ln <exp(B/kT)> over the samples of a bias file at a
// temperature in kelvin.
double biasCorrection(const std::vector<std::vector<double>>& rows, double kelvin)
{
   const double kt = units::gasconst * kelvin;
   double bmax = rows[0][3];
   for (const auto& r : rows)
      bmax = std::max(bmax, r[3]);
   double sum = 0;
   for (const auto& r : rows)
      sum += std::exp((r[3] - bmax) / kt);
   return -bmax - kt * std::log(sum / rows.size());
}

const std::string kDynKeys = "torsionterm only\ntbiasterm\nintegrator verlet\ntorsion-bias-interval 5\n";
}

TEST_CASE("TBIAS-dynamic", "[ff][tbias][L5]")
{
   // a dynamics run writes the samples of the steps between saves, and those
   // left after the last save, and prints their correction
   // (test_tbias.f:test_tbias_dynamic)
   Trpcage f(kDynKeys + kBias);
   TestRemoveFileOnExit farc("trpcage.arc"), fdyn("trpcage.dyn"), fb1("trpcage.bias"), fb2("trpcage.bias_2"),
      fb3("trpcage.bias_3"), flog("tbiasdyn.log");

   // 25 steps saved every 10, so the samples of steps 5 and 15 wait for a
   // save and that of step 25 for the end of the run
   const auto log = runTinker9("dynamic trpcage.xyz 25 1.0 0.01 2 300");
   auto rows = readBiasRows("trpcage.bias");
   REQUIRE(rows.size() == 5);
   for (int i = 0; i < 5; ++i) {
      REQUIRE(rows[i].size() == 5);
      COMPARE_REALS(rows[i][0], 5.0 * (i + 1), 0.0);
      COMPARE_REALS(rows[i][1], 0.005 * (i + 1), 1.0e-12);
      COMPARE_REALS(rows[i][2], 1.0, 0.0);
      COMPARE_REALS(rows[i][4], 0.0, 0.0);
   }
   const auto corr = valuesAfter(log, "Bias Correction :");
   REQUIRE(corr.size() == 1);

   // the correction is -kT ln <exp(B/kT)> over the samples of the file
   COMPARE_REALS(corr[0], biasCorrection(rows, 300.0), 1.0e-4);

   // the samples of the saved steps are the bias of the saved frames
   const auto ana = runTinker9("analyze trpcage.arc E");
   const auto etb = valuesAfter(ana, "Torsion Bias  ");
   REQUIRE(etb.size() == 2);
   COMPARE_REALS(rows[1][3], etb[0], 5.0e-4);
   COMPARE_REALS(rows[3][3], etb[1], 5.0e-4);

   // a second run keeps the first file and starts a new version
   runTinker9("dynamic trpcage.xyz 10 1.0 0.01 2 300");
   REQUIRE(readBiasRows("trpcage.bias").size() == 5);
   REQUIRE(readBiasRows("trpcage.bias_2").size() == 2);

   // constant energy dynamics has no temperature for a correction
   const auto nve = runTinker9("dynamic trpcage.xyz 10 1.0 0.01 1");
   REQUIRE(readBiasRows("trpcage.bias_3").size() == 2);
   REQUIRE(nve.find("Bias Correction") == std::string::npos);
}

TEST_CASE("TBIAS-end-file", "[ff][tbias][L5]")
{
   // A run stopped by an end file at its first save has written the samples
   // taken up to that save and printed their correction, since Fortran mdsave
   // writes the samples and prints the correction before it ends the program,
   // so the save must hand the samples to Fortran before it calls mdsave.
   Trpcage f(kDynKeys + kBias);
   TestFile fe("", "trpcage.end", "\n");
   TestRemoveFileOnExit farc("trpcage.arc"), fdyn("trpcage.dyn"), fb("trpcage.bias"), flog("tbiasdyn.log");

   // 20 steps saved every 10, stopped at the save of step 10
   const auto log = runTinker9("dynamic trpcage.xyz 20 1.0 0.01 2 300");
   REQUIRE(log.find("due to User Request") != std::string::npos);
   const auto rows = readBiasRows("trpcage.bias");
   REQUIRE(rows.size() == 2);
   COMPARE_REALS(rows[0][0], 5.0, 0.0);
   COMPARE_REALS(rows[1][0], 10.0, 0.0);
   const auto corr = valuesAfter(log, "Bias Correction :");
   REQUIRE(corr.size() == 1);
   COMPARE_REALS(corr[0], biasCorrection(rows, 300.0), 1.0e-4);
}
