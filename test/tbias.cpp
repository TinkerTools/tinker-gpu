#include "ff/egvop.h"
#include "ff/energy.h"
#include "ff/evalence.h"
#include "ff/potent.h"
#include "ff/tbias.h"
#include "md/misc.h"
#include "tool/tinkersuppl.h"
#include "tool/xtesthelper.h"
#include <tinker/detail/dlmda.hh>
#include <tinker/detail/inform.hh>
#include <tinker/detail/iounit.hh>
#include <tinker/detail/tbias.hh>
#include <tinker/detail/units.hh>
#include <tinker/routines.h>

#include "test.h"
#include "testrt.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

TestVersions evalVersions(const std::string& keys, bool acc = false)
{
   TestTrpcage f(keys);
   TestSession session(2, testTrpcageArgv());
   if (acc)
      session.useAccKernels();
   rc_flag = calc::xyz | calc::mass | calc::energy | calc::grad | calc::virial;
   session.init();
   const auto r = testEvalVersions();
   session.end();
   return r;
}

// The energy terms found with analysis.
struct Analysis
{
   double esum, et, ett, etb;
   int ntb, ntg, count;
   int itb[4]; // atoms of the first biased torsion, 1-based
};

Analysis evalAnalysis(const std::string& keys, bool acc = false)
{
   TestTrpcage f(keys);
   TestSession session(2, testTrpcageArgv());
   if (acc)
      session.useAccKernels();
   rc_flag = calc::xyz | calc::vmask;
   session.init();
   energy(calc::v3);
   Analysis a;
   a.esum = esum;
   a.et = use(Potent::TORSION) ? energy_et : 0;
   a.ett = use(Potent::TORTOR) ? energy_ett : 0;
   a.etb = use(Potent::TBIAS) ? energy_etb : 0;
   a.ntb = use(Potent::TBIAS) ? ntbias : 0;
   a.ntg = use(Potent::TBIAS) ? ntgbias : 0;
   a.count = use(Potent::TBIAS) ? countBondedTerm(Potent::TBIAS) : 0;
   for (int j = 0; j < 4; ++j)
      a.itb[j] = a.ntb > 0 ? tbias::itbias[j] : 0;
   session.end();
   return a;
}

// Requires the two runs to agree in every version.
void requireSameVersions(const TestVersions& a, const TestVersions& b)
{
   const double eps_e = testGetEps(1.0e-4, 1.0e-8);
   const double eps_g = testGetEps(1.0e-4, 1.0e-8);
   const double eps_v = testGetEps(1.0e-3, 1.0e-7);
   for (int k = 0; k < TestVersions::nv; ++k) {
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
   const auto& p = testTtProbe();
   const std::string keys = "torsionterm only\ntbiasterm\n" + kBias + p.clsGrid("tortors-bias", 1);
   const auto a = evalAnalysis(keys);
   const std::string mut = "ligand -1 304\ntors-lambda 0.3\nrotatable-bond " + std::to_string(a.itb[1]) + " "
      + std::to_string(a.itb[2]) + "\n";
   const auto b = evalAnalysis(keys + mut);
   REQUIRE(std::fabs(b.et - a.et) > 1.0e-4);
   COMPARE_REALS(b.etb, a.etb, testGetEps(1.0e-6, 1.0e-12));
}

TEST_CASE("TBIAS-respa", "[ff][tbias][L1]")
{
   // the multiple time step split puts the bias with the fast valence terms
   // only (respa.f), so it is not counted twice, with its grids
   const auto& p = testTtProbe();
   TestTrpcage f("tbiasterm only\n" + kBias + p.clsGrid("tortors-bias", 1));
   TestSession session(2, testTrpcageArgv());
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
   // with the bias energy at the coordinates of the step (tbiasdyn.f),
   // which holds the grid biases
   const auto& p = testTtProbe();
   TestTrpcage f("tbiasterm only\nintegrator verlet\ntorsion-bias-interval 5\n" + kBias + p.clsGrid("tortors-bias", 1));
   TestRemoveFileOnExit fbias("trpcage.bias");
   {
      TestSession session(2, testTrpcageArgv());
      rc_flag = calc::xyz | calc::vel | calc::mass | calc::energy | calc::grad | calc::md;
      testMdInit(300.0);
      session.init();
      energy(calc::v0);
      const double ebias = esum;
      REQUIRE(ntgbias == p.nref);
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
   // (test_tbias.f:test_tbias_dynamic), with a grid bias, whose line the
   // header of the file holds
   const auto& p = testTtProbe();
   TestTrpcage f(kDynKeys + kBias + p.clsGrid("tortors-bias", 1));
   TestRemoveFileOnExit farc("trpcage.arc"), fdyn("trpcage.dyn"), fb1("trpcage.bias"), fb2("trpcage.bias_2"),
      fb3("trpcage.bias_3"), flog("tbiasdyn.log");

   // 25 steps saved every 10, so the samples of steps 5 and 15 wait for a
   // save and that of step 25 for the end of the run
   const auto log = runTinker9("dynamic trpcage.xyz 25 1.0 0.01 2 300");
   auto rows = readBiasRows("trpcage.bias");
   REQUIRE(rows.size() == 5);
   {
      std::ifstream fb("trpcage.bias");
      int nterm = 0;
      for (std::string line; std::getline(fb, line);)
         if (line.find(" Tortor Bias Term") == 0)
            ++nterm;
      COMPARE_INTS(nterm, 1);
   }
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

   // each saved frame prints the running correction over the samples taken
   // so far, which the save hands to Fortran on its own thread before Fortran
   // prints the frame: steps 5 and 10 at step 10, and 5 to 20 at step 20; a
   // fixed lambda has no change in correction
   const auto frame = valuesAfter(log, " Bias Correction     ");
   REQUIRE(frame.size() == 2);
   using Rows = std::vector<std::vector<double>>;
   COMPARE_REALS(frame[0], biasCorrection(Rows(rows.begin(), rows.begin() + 2), 300.0), 1.0e-4);
   COMPARE_REALS(frame[1], biasCorrection(Rows(rows.begin(), rows.begin() + 4), 300.0), 1.0e-4);
   REQUIRE(log.find("Correction Change") == std::string::npos);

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
   TestTrpcage f(kDynKeys + kBias);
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

namespace {
// The running sums of window k (from 0) of the Fortran module, in the layout
// of tbiassum (tbiasdyn.f): largest b+v, sums of exp((b+v-max)/kT) and of its
// square, largest v and sum of exp((v-max)/kT).
double* tbwSums(int k)
{
   return &tbias::tbwsum[5 * k];
}

// The correction -kT ln [sum exp((b+v)/kT) / sum exp(v/kT)] and the Kish size
// of the weights exp((b+v)/kT), found directly from the samples without the
// shifted sums of the code (test_tbias.f:tbias_wref).
void directCorrection(const std::vector<TbiasSample>& s, double kt, double& c, double& ess)
{
   double sw = 0, sw2 = 0, sv = 0;
   for (const auto& x : s) {
      const double w = std::exp((x.b + x.vost) / kt);
      sw += w;
      sw2 += w * w;
      sv += std::exp(x.vost / kt);
   }
   c = -kt * std::log(sw / sv);
   ess = sw * sw / sw2;
}

// What a Fortran routine prints, with its output unit sent to a file.
std::string fortranPrint(void (*print)())
{
   const std::string file = "tbiasprint.txt";
   int unit = tinker_f_freeunit();
   tinker_f_open(&unit, file, "replace");
   const int save = iounit::iout;
   iounit::iout = unit;
   print();
   iounit::iout = save;
   tinker_f_close(&unit);
   std::ifstream f(file);
   std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
   std::remove(file.c_str());
   return text;
}

// The line of a text that holds the label, or an empty string.
std::string lineWith(const std::string& text, const std::string& label)
{
   std::istringstream ss(text);
   for (std::string line; std::getline(ss, line);)
      if (line.find(label) != std::string::npos)
         return line;
   return "";
}

// The rows of the end of run table of windows or bins (tbiascorr): number,
// lambda, samples and correction.
std::vector<std::vector<double>> endTableRows(const std::string& text)
{
   std::istringstream ss(text);
   std::string line;
   while (std::getline(ss, line))
      if (line.find("Lambda   Samples") != std::string::npos)
         break;
   std::getline(ss, line);
   std::vector<std::vector<double>> rows;
   while (std::getline(ss, line) and line.find_first_not_of(' ') != std::string::npos) {
      std::istringstream ls(line);
      std::vector<double> v;
      for (double x; ls >> x;)
         v.push_back(x);
      rows.push_back(v);
   }
   return rows;
}

// Sets up the Fortran lambda method of an adaptive run as dynamic9 does
// (dlmda.cpp), or a fixed lambda when not ost.
void setOstRun(bool ost)
{
   dlmda::use_ostdyn = ost;
   std::memcpy(dlmda::lmdasampmode, ost ? "OST " : "NONE", 4);
   dlmda::lmdastep = 0;
}
}

TEST_CASE("TBIAS-running", "[ff][tbias][L2]")
{
   // The samples dynamics hands to Fortran at each save fill the running
   // correction of their lambda bin, which the frame and the end of the run
   // print through the Fortran of this program (test_tbias.f:
   // test_tbias_running); the OST samples are those of tb_ost.bias.
   TestRemoveFileOnExit fb1("trpcage.bias"), fb2("trpcage.bias_2"), fb3("trpcage.bias_3"), fp("tbiasprint.txt");
   const std::vector<TbiasSample> s = {
      {1, 0.0, 0.0, 0.0}, {2, 0.01, 1.0, 1.0}, {3, 0.5, 0.0, 0.0},
      {4, 0.99, 2.0, 0.0}, {5, 0.99, 2.0, 0.5}, {6, 1.0, 2.0, 3.0}};
   {
      TestTrpcage f("tbiasterm only\nintegrator verlet\n" + kBias);
      TestSession session(2, testTrpcageArgv());
      rc_flag = calc::xyz | calc::vel | calc::mass | calc::energy | calc::grad | calc::md;
      testMdInit(300.0);
      session.init();
      double kt = units::gasconst * 300.0;
      COMPARE_INTS(tbias::tbnbin, 20);
      setOstRun(true);
      double dt = 0.001;
      tinker_f_prttbiashead(&dt);
      REQUIRE(tbias::tbbinned);

      // with one bin sampled the change is n/a at every precision
      const int dsave = inform::digits;
      tbiasAdd({s[0], s[1]});
      for (int d : {4, 6, 8}) {
         inform::digits = d;
         const auto line = lineWith(fortranPrint(tinker_f_prttbiaslog), "Correction Change");
         CAPTURE(d, line);
         REQUIRE(line.find("n/a") != std::string::npos);
      }

      // a second bin gives the change between the sampled bins, printed to
      // the precision of the other values
      tbiasAdd({s[2]});
      double c1, ess1;
      directCorrection({s[0], s[1]}, kt, c1, ess1);
      for (int d : {4, 6, 8}) {
         inform::digits = d;
         const auto text = fortranPrint(tinker_f_prttbiaslog);
         CAPTURE(d, text);
         const auto chg = valuesAfter(text, "Correction Change");
         REQUIRE(chg.size() == 1);
         COMPARE_REALS(chg[0], -c1, 0.6 * std::pow(10.0, -d));
         REQUIRE(text.find("kcal/mol") != std::string::npos);
      }
      inform::digits = dsave;

      // each bin matches the direct sums over its samples
      tbiasAdd({s[3], s[4], s[5]});
      COMPARE_INTS(tbias::ntbwin, 3);
      COMPARE_REALS(tbias::tbwlmda[0], 0.025, 1.0e-12);
      COMPARE_INTS(tbias::tbwcnt[0], 2);
      COMPARE_INTS(tbias::tbwcnt[2], 3);
      COMPARE_REALS(tinker_f_tbiascw(tbwSums(0), &kt), c1, 1.0e-12);
      COMPARE_REALS(tbwSums(0)[1] * tbwSums(0)[1] / tbwSums(0)[2], ess1, 1.0e-12);
      double c20, ess20;
      directCorrection({s[3], s[4], s[5]}, kt, c20, ess20);
      COMPARE_REALS(tinker_f_tbiascw(tbwSums(2), &kt), c20, 1.0e-12);
      double dc;
      int found;
      tinker_f_tbiaschange(&dc, &found);
      REQUIRE(found);
      COMPARE_REALS(dc, c20 - c1, 1.0e-12);

      // the end of the run lists the bins in lambda order with the change
      const auto end = fortranPrint(tinker_f_tbiascorr);
      CAPTURE(end);
      const auto rows = endTableRows(end);
      REQUIRE(rows.size() == 3);
      COMPARE_REALS(rows[0][0], 1.0, 0.0);
      COMPARE_REALS(rows[0][2], 2.0, 0.0);
      COMPARE_REALS(rows[0][3], c1, 1.0e-4);
      COMPARE_REALS(rows[2][0], 20.0, 0.0);
      const auto echg = valuesAfter(end, "Bias Correction Change :");
      REQUIRE(echg.size() == 1);
      COMPARE_REALS(echg[0], c20 - c1, 1.0e-4);

      // a lambda just below a bin edge is pooled at the lambda the file
      // records, 0.050000, which starts the next bin
      tinker_f_savetbias();
      tinker_f_prttbiashead(&dt);
      tbiasAdd({{1, 0.04999996, 1.0, 0.0}});
      COMPARE_INTS(tbias::ntbwin, 1);
      COMPARE_REALS(tbias::tbwlmda[0], 0.075, 1.0e-12);

      // a run continuing the history pools the samples of its file
      tinker_f_savetbias();
      dlmda::lmdastep = 10;
      tinker_f_prttbiashead(&dt);
      COMPARE_INTS(tbias::ntbsamp, 0);
      COMPARE_INTS(tbias::ntbwin, 1);
      COMPARE_INTS(tbias::tbwcnt[0], 1);
      tbiasAdd({{5, 0.06, 0.5, 0.0}});
      COMPARE_INTS(tbias::tbwcnt[0], 2);
      setOstRun(false);
      session.end();
   }

   // with TORSION-BIAS-NBIN 1 a moving lambda has one bin and no change
   {
      TestTrpcage f("tbiasterm only\nintegrator verlet\ntorsion-bias-nbin 1\n" + kBias);
      TestSession session(2, testTrpcageArgv());
      rc_flag = calc::xyz | calc::vel | calc::mass | calc::energy | calc::grad | calc::md;
      testMdInit(300.0);
      session.init();
      COMPARE_INTS(tbias::tbnbin, 1);
      setOstRun(true);
      double dt = 0.001;
      tinker_f_prttbiashead(&dt);
      tbiasAdd(s);
      COMPARE_INTS(tbias::ntbwin, 1);
      const auto log = fortranPrint(tinker_f_prttbiaslog);
      CAPTURE(log);
      REQUIRE(log.find("Bias Correction") != std::string::npos);
      REQUIRE(log.find("Correction Change") == std::string::npos);
      const auto end = fortranPrint(tinker_f_tbiascorr);
      REQUIRE(end.find("Needs Samples") == std::string::npos);
      setOstRun(false);
      session.end();
   }
}

namespace {
// The grid bias given as the tortor parameter it adds to: a parameter of
// zeros with the grid as a class bias line equals the grid as the parameter,
// and the reverse line with the transposed grid, inverted since chkttor flips
// with the order on these classes, equals the line
// (test_tbias.f:test_tbias_ttequiv).
void tgridEquiv(bool acc)
{
   const auto& p = testTtProbe();
   const std::string tort = "tortorterm only\n" + p.clsGrid("tortors", 1);
   const std::string bias = "tortorterm only\ntbiasterm\n" + p.clsGrid("tortors", 0) + p.clsGrid("tortors-bias", 1);
   const auto t = testTtTrpcage(tort, true, false, acc);
   const auto b = testTtTrpcage(bias, true, true, acc);
   COMPARE_REALS(b.e, t.e, 1.0e-10);
   REQUIRE(std::fabs(t.e) > 1.0e-3);

   // analysis counts the biased bitorsions and keeps the bias apart from the
   // tortors of the other classes
   const double eps = testGetEps(2.0e-4, 1.0e-8);
   const auto alone = testTtTrpcage("tbiasterm only\n" + p.clsGrid("tortors-bias", 1), false, true, acc);
   const auto a = evalAnalysis(bias, acc);
   COMPARE_INTS(a.ntb, 0);
   COMPARE_INTS(a.ntg, p.nref);
   COMPARE_INTS(a.count, p.nref);
   COMPARE_REALS(a.etb, alone.e, eps);
   COMPARE_REALS(a.ett + a.etb, t.e, eps);
   COMPARE_REALS(a.esum, t.e, eps);

   const auto r = testTtTrpcage("tbiasterm only\n" + p.clsGrid("tortors-bias", 4, true), false, true, acc);
   COMPARE_REALS(r.e, alone.e, 1.0e-10);
}

// A bias line on the atoms of one bitorsion replaces the class bias on it
// and takes the angles as written, in either order of the atoms, and a grid
// of zeros on the atoms removes the bias from that bitorsion
// (test_tbias.f:test_tbias_ttatom).
void tgridAtom(bool acc)
{
   const auto& p = testTtProbe();
   const std::string only = "tbiasterm only\n";
   const std::string cls = p.clsGrid("tortors-bias", 1);
   const std::string atm = "tortors-bias" + testTtAtoms(p.atoms) + " 13 13";
   const std::string ratm = "tortors-bias" + testTtAtoms(p.atoms, true) + " 13 13";
   const auto eclass = testTtTrpcage(only + cls, false, true, acc);
   const auto fwd = testTtTrpcage(only + cls + testTtGrid(atm, p.kind), false, true, acc);
   COMPARE_REALS(fwd.e, eclass.e, 1.0e-10);
   const auto rev = testTtTrpcage(only + cls + testTtGrid(ratm, p.rkind), false, true, acc);
   COMPARE_REALS(rev.e, eclass.e, 1.0e-10);
   const auto atom = testTtTrpcage(only + testTtGrid(atm, p.kind), false, true, acc);
   const auto zero = testTtTrpcage(only + cls + testTtGrid(atm, 0), false, true, acc);
   COMPARE_REALS(zero.e, eclass.e - atom.e, 1.0e-10);
   REQUIRE(std::fabs(atom.e) > 1.0e-3);

   // the class grid on the atoms, taken as written where the class line flips
   // it, differs from the class bias
   const auto raw = testTtTrpcage(only + cls + testTtGrid(atm, 1), false, true, acc);
   REQUIRE(std::fabs(raw.e - eclass.e) > 1.0e-3);
}

// Grids alone, with no Fourier bias to launch the kernel, as Fortran finds
// them: each with one angle on uneven nodes and the other on more nodes past
// -180 to 180, which are not periodic, so that the cells are found by
// bisection and mixing up the axes changes the energy; in the torsion-torsion
// unit, which the setup of the tortors does not set when they are off; and
// with a Fourier bias they add to it in every version.
void tgridRef(bool acc)
{
   const auto& p = testTtProbe();
   const std::vector<double> uneven = testTtUnevenNodes();
   const std::vector<double> wide = testTtNodes(-195, 30, 14);
   const std::string grids = testTtGrid("tortors-bias " + p.cls + " 13 14", 1, uneven, wide)
      + testTtGrid("tortors-bias" + testTtAtoms(p.free) + " 14 13", 3, wide, uneven);
   const auto g = testTtTrpcage("tbiasterm only\n" + grids, false, true, acc);
   REQUIRE(std::fabs(g.e) > 1.0e-3);
   const auto g2 = testTtTrpcage("tbiasterm only\ntortorunit 2.0\n" + grids, false, true, acc);
   COMPARE_REALS(g2.e, 2 * g.e, 1.0e-10);

   const auto mixed = evalVersions("tbiasterm only\n" + kBias + grids, acc);
   const auto fourier = evalVersions("tbiasterm only\n" + kBias, acc);
   testRequireVersions(mixed, g, &fourier);
}
}

TEST_CASE("TBIAS-tgrid-equiv", "[ff][tbias][tortor][L1]")
{
   tgridEquiv(false);
}

// the grid cases on the OpenACC kernels, which an OpenACC build with CUDA
// does not run otherwise; a CUDA build repeats the CUDA kernels
TEST_CASE("TBIAS-tgrid-equiv-acc", "[ff][tbias][tortor][L1]")
{
   tgridEquiv(true);
}

TEST_CASE("TBIAS-tgrid-atom", "[ff][tbias][tortor][L1]")
{
   tgridAtom(false);
}

TEST_CASE("TBIAS-tgrid-atom-acc", "[ff][tbias][tortor][L1]")
{
   tgridAtom(true);
}

TEST_CASE("TBIAS-tgrid-ref", "[ff][tbias][tortor][L1]")
{
   tgridRef(false);
}

TEST_CASE("TBIAS-tgrid-ref-acc", "[ff][tbias][tortor][L1]")
{
   tgridRef(true);
}

TEST_CASE("TBIAS-tgrid-fd", "[ff][tbias][tortor][L3]")
{
   // the analytical gradient of class and atom grids with a Fourier bias
   // equals central differences of the energy
   const auto& p = testTtProbe();
   TestTrpcage f("tbiasterm only\n" + kBias + p.clsGrid("tortors-bias", 1)
      + testTtGrid("tortors-bias" + testTtAtoms(p.free) + " 13 13", 4));
   TestSession session(2, testTrpcageArgv());
   FdTestOptions opts;
   opts.eps = testGetEps(1.0e-3, 1.0e-5);
   rc_flag = testgradFlags(opts);
   session.init();
   const auto r = testgradEvaluate(opts);
   REQUIRE(std::fabs(r.energy) > 1.0e-3);
   testRequireNear(r.ganlyt, r.gnumer, testGetEps(1.0e-2, 1.0e-5));
}
