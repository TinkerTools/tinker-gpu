#include "ff/prolate.h"
#include "ff/box.h"
#include "ff/dlmda.h"
#include "ff/energy.h"
#include "ff/hippo/edisp.h"
#include "ff/hippo/erepel.h"
#include "ff/nblist.h"
#include "ff/pme.h"
#include "ff/switch.h"
#include "tool/ioprint.h"
#include "tool/platform.h"
#include "tool/xtesthelper.h"

#include "test.h"
#include "testrt.h"

#include <array>
#include <cmath>
#include <string>
#include <vector>

using namespace tinker;

// EWALD-SPLIT PROLATE, the default of the CUDA kernels. Nothing here has a reference file: the split is not in Tinker,
// so it is checked against a tight Gaussian Ewald sum and against finite differences.

namespace {
struct System
{
   const char* xyz; ///< Under test/file.
   const char* prm; ///< Under test/file.
   const char* key;
   const char* keyfile = ""; ///< Under test/file, before key.
};

// 259 waters in a truncated octahedron
const System OCT = {"trunc8/octwater.xyz", "commit_6fe8e913/water03.prm",
   "parameters water03\noctahedron\nvdw-cutoff 7.0\nlist-buffer 0.5\nneighbor-list\newald\npolar-eps 1.0D-7\n"};
// ten waters, two of them the ligand
const System WATER = {"testlmda/water2.xyz", "commit_6bd0b6fd/water03.prm",
   "parameters water03\nneighbor-list\nlist-buffer 0.4\newald\npolar-eps 1.0D-8\nmultipoleterm only\npolarizeterm\n"};
// three ions and a water, of net charge +1
const System IONS = {"testlmda/ionwat.xyz", "commit_ebe3611e/amoeba09.prm",
   "parameters amoeba09\nneighbor-list\nlist-buffer 0.4\newald\npolar-eps 1.0D-8\nmultipoleterm only\npolarizeterm\n"};

// The terms besides plain AMOEBA. The pyramid keys also have charge flux; their valence terms are off.
const System CHARGE = {"trunc8/octwater.xyz", "",
   "parameters none\noctahedron\nneighbor-list\nlist-buffer 0.5\newald\nchargeterm only\n"
   "atom 1 O \"TIP3P O\" 8 15.999 2\natom 2 H \"TIP3P H\" 1 1.008 1\nvdw 1 3.15 0.152\nvdw 2 0.0 0.0\n"
   "bond 1 2 529.6 0.9572\nangle 2 1 2 34.05 104.52\ncharge 1 -0.834\ncharge 2 0.417\n"};
const System PEPTIDE = {"trpcage/trp_charmm.xyz", "commit_11e84c69/charmm19.prm",
   "\nchargeterm only\newald\nneighbor-list\nlist-buffer 0.5\n", "trpcage/trp_charmm.key"};
// a protein, whose dipoles are two sets, in a box of 40 Angstroms
const System PROTEIN = {"trpcage/trpcage.xyz", "commit_6fe8e913/amoebapro13.prm",
   "\nmultipoleterm only\npolarizeterm\npolar-eps 1.0D-7\na-axis 40.0\newald\nneighbor-list\nlist-buffer 0.5\n",
   "trpcage/trpcage.key"};
const System HIPPO = {"trunc8/octwater.xyz", "commit_aad9340c/water21.prm",
   "parameters water21\noctahedron\nneighbor-list\nlist-buffer 0.5\newald\ndewald\ndewald-cutoff 7.0\ndpme-grid 32\n"
   "polar-eps 1.0D-7\n"};
const System APLUS = {"aplus2022/tetramer.xyz", "aplus2022/AMOEBAplus_Org.prm",
   "\newald\nlist-buffer 0.5\nvdwterm none\npolar-eps 1.0D-8\n", "aplus2022/liquid.key"};
const char* const PYR_TERMS =
   "parameters pyramid\nvalenceterm none\nvdwterm none\npolar-eps 1.0D-8\npyramid 402 0.78793392\n"
   "pyramid 411 0.84491834\npyramid 422 0.78793392\npyramid-frame plane\npyramid-even 404 dx 0.047\n"
   "pyramid-even 402 qzz 0.1\npyramid-even 402 dx 0.05\npyramid-even 402 qxx-yy 0.02\npyramid-even 411 qzz -0.12\n"
   "bndcflux 401 402 -0.02\nbndcflux 402 404 -0.027\nbndcflux 411 412 -0.025\n"
   "angcflux 401 402 404 0.05 0.05 -0.03 -0.03\nangcflux 412 411 412 0.08 0.08 -0.03 -0.03\n"
   "ewald\nneighbor-list\nlist-buffer 0.4\n";
const System PYRAMID = {"pyramid/clus.xyz", "pyramid/pyramid.prm", PYR_TERMS};

// Not 18.0, whose meshes have points at the atoms of IONS: the energy has a small step there.
const char* const CUBE = "a-axis 18.1\n";
const char* const SKEW = "a-axis 18.0\nb-axis 20.0\nc-axis 23.0\nalpha 80.0\nbeta 95.0\ngamma 75.0\n";
const char* const PROLATE = "ewald-split prolate\n";
const char* const TIGHT = "ewald-cutoff 8.4\newald-alpha 0.6\npme-density 4.0\n";

struct Run
{
   const char* argv[2] = {"dummy", "test_prolate.xyz"};
   TestFile fxyz, fkey, fprm;
   TestSession session;

   Run(const System& s, const std::string& extra)
      : fxyz(TINKER9_DIRSTR "/test/file/" + std::string(s.xyz), argv[1])
      , fkey(*s.keyfile ? TINKER9_DIRSTR "/test/file/" + std::string(s.keyfile) : "", "test_prolate.key", s.key + extra)
      , fprm(*s.prm ? TINKER9_DIRSTR "/test/file/" + std::string(s.prm) : "")
      , session(2, argv)
   {}

   void init(int rc)
   {
      rc_flag = rc;
      session.init();
   }
};
}

#if TINKER_GPULANG_CUDA
namespace {
struct Result
{
   double e;
   std::vector<double> g;
};

Result evaluate(const System& s, const std::string& extra, int vers = calc::v4, int rc = calc::xyz | calc::vmask)
{
   Run r(s, extra);
   r.init(rc);
   energy(vers);
   Result a;
   a.e = esum;
   if (vers & calc::grad)
      copyGradientFlat(vers, a.g);
   r.session.end();
   return a;
}
}

// The cutoff, the mesh, and the points of the window follow from the split unless the key sets them.
TEST_CASE("PROLATE-settings", "[ff][ewald][prolate][L1]")
{
   struct Case
   {
      const char* key;
      bool on;
      double rc;
      int nfft, order;
   };
   const Case cases[] = {
      {"", true, 6.3, 18, 6}, {"ewald-split gaussian\n", false, 7.0, 24, 5},
      {"ewald-split prolate\n", true, 6.3, 18, 6}, {"ewald-cutoff 6.5\n", true, 6.5, 16, 6},
      {"ewald-cutoff 9.0\n", true, 9.0, 12, 6},
      // EWALD-EPS sets the mesh and the points, and the cutoff if that is faster
      {"ewald-eps 2.0D-5\n", true, 6.3, 18, 6}, {"ewald-eps 1.0D-6\n", true, 6.3, 18, 7},
      {"ewald-eps 5.0D-7\n", true, 6.3, 20, 7}, {"ewald-eps 1.5D-7\n", true, 6.3, 24, 8},
      // as far as a cutoff of 7 Angstroms goes, or that of the key
      {"ewald-eps 1.0D-9\n", true, 7.0, 48, 8},
      {"ewald-eps 1.0D-9\newald-cutoff 5.5\n", true, 5.5, 54, 8},
      {"ewald-eps 1.0D-8\newald-split prolate\n", true, 7.0, 30, 8},
      // a mesh of the key takes as many points as EWALD-EPS needs, but six at least, and eight if that is not enough
      {"pme-grid 30\n", true, 6.3, 30, 6}, {"pme-density 1.2\n", true, 6.3, 30, 6},
      {"pme-grid 24\newald-eps 5.0D-7\n", true, 6.3, 24, 7}, {"ewald-cutoff 5.5\npme-grid 16\n", true, 5.5, 16, 7},
      {"ewald-cutoff 5.5\npme-grid 16\newald-eps 1.0D-6\n", true, 5.5, 16, 8},
      // and the cutoff that gives it four grid points
      {"pme-grid 16\n", true, 6.5, 16, 6},
      // PME-DENSITY adds grid points as far as the error becomes smaller
      {"pme-density 5.0\n", true, 6.3, 30, 6}, {"pme-density 5.0\npme-order 8\n", true, 6.3, 48, 8},
      {"pme-density 5.0\newald-eps 1.0D-9\n", true, 7.0, 48, 8},
      // PME-ORDER sets the points, but 4 and 5 are for B-splines unless the key also asks for prolates
      {"pme-order 7\n", true, 6.3, 18, 7}, {"pme-order 8\n", true, 6.3, 18, 8},
      {"pme-order 6\newald-eps 1.0D-9\n", true, 7.0, 30, 6},
      {"pme-order 7\npme-grid 20\newald-cutoff 5.5\n", true, 5.5, 20, 7},
      {"pme-order 4\n", true, 6.3, 18, 6}, {"pme-order 4\newald-split prolate\n", true, 7.0, 20, 4},
      {"pme-order 5\n", true, 6.3, 18, 6}, {"pme-order 5\newald-split prolate\n", true, 6.3, 20, 5},
      // no prolates for these
      {"ewald-eps 1.0D-8\npme-density 1.2\newald-split gaussian\n", false, 7.0, 32, 5},
      {"ewald-alpha 0.45\n", false, 7.0, 24, 5}, {"ewald-cutoff 4.0\npme-grid 16\n", false, 4.0, 16, 5},
      {"ewald-split gaussian\n", false, 7.0, 24, 5}, // nothing is left of the case before
   };
   for (const auto& c : cases) {
      INFO(c.key);
      Run r(OCT, c.key);
      r.init(calc::xyz | calc::energy);
      REQUIRE(useProlate() == c.on);
      REQUIRE_THAT(switchOff(Switch::EWALD), Catch::Matchers::WithinAbs(c.rc, 1.0e-5));
      CHECK(ppme_unit->bsorder == c.order);
      CHECK(ppme_unit->prolate == c.on);
      CHECK(ppme_unit->nfft1 == c.nfft);
      CHECK(ppme_unit->nfft2 == c.nfft);
      CHECK(ppme_unit->nfft3 == c.nfft);
      r.session.end();
   }
}

// Meshes whose sizes are and are not multiples of the brick sizes.
TEST_CASE("PROLATE-error-octahedron", "[ff][ewald][prolate][L2]")
{
   const auto ref = evaluate(OCT, "ewald-cutoff 10.0\newald-alpha 0.5\npme-density 5.0\n");
   struct Case
   {
      const char* key;
      double g, e;
   };
   const Case cases[] = {
      {"", 9.0e-4, 0.2},
      {"ewald-eps 1.0D-8\n", 2.0e-4, 0.05},
      {"pme-grid 20\n", 6.0e-4, 0.1},
      {"pme-grid 24\n", 4.0e-4, 0.1},
      {"ewald-cutoff 7.0\npme-grid 24\n", 2.0e-4, 0.05},
      {"ewald-cutoff 7.0\npme-grid 32\n", 2.0e-4, 0.05},
      {"ewald-cutoff 7.0\npme-grid 40\n", 2.0e-4, 0.05},
   };
   for (const auto& c : cases) {
      INFO(c.key);
      const auto a = evaluate(OCT, PROLATE + std::string(c.key));
      const double err = testGradientError(a.g, ref.g);
      INFO("gradient error " << err << ", energy error " << a.e - ref.e);
      CHECK(err > 1.0e-7);
      CHECK(err < c.g);
      CHECK(std::fabs(a.e - ref.e) < c.e);
      // the separate multipole and polarization kernels of analysis, and the energy alone
      const auto a3 = evaluate(OCT, PROLATE + std::string(c.key), calc::v3);
      const auto a0 = evaluate(OCT, PROLATE + std::string(c.key), calc::v0);
      COMPARE_REALS(a3.e, a.e, testGetEps(0.02, 1.0e-6));
      COMPARE_REALS(a0.e, a.e, testGetEps(0.02, 1.0e-6));
   }
}

// Windows of 4 to 8 points, with one and two sets of dipoles, on meshes whose bricks are all of one size and are not.
TEST_CASE("PROLATE-windows", "[ff][ewald][prolate][L2]")
{
   const char* const fine = "ewald-cutoff 10.0\newald-alpha 0.5\npme-density 5.0\n";
   struct Case
   {
      const System& s;
      int nfft[2];
      double g[5]; ///< Of 4 to 8 points, about 1.5 times the errors. Each point more takes off a factor of 4 to 8.
   };
   // In mixed precision, rounding limits 8 points.
   const double p8 = testGetEps(3.5e-5, 5.0e-6);
   const Case cases[] = {
      {PROTEIN, {48, 54}, {1.2e-3, 1.3e-4, 1.9e-5, 3.8e-6, testGetEps(2.0e-6, 1.1e-6)}},
      {OCT, {32, 36}, {1.8e-2, 2.0e-3, 3.7e-4, 9.0e-5, 3.5e-5}},
      {CHARGE, {32, 36}, {2.2e-3, 2.5e-4, 3.5e-5, 1.0e-5, p8}},
   };
   const double e[] = {0.8, 0.2, 0.05, 0.05, 0.05};
   for (const auto& c : cases) {
      const auto ref = evaluate(c.s, fine);
      for (int order = 4; order <= 8; ++order)
         for (int k = 0; k < 2; ++k) {
            const int nfft = c.nfft[k];
            const std::string key = PROLATE + format("ewald-cutoff 5.5\npme-order %d\npme-grid %d\n", order, nfft);
            INFO(c.s.xyz << " " << key);
            const auto a = evaluate(c.s, key);
            const double err = testGradientError(a.g, ref.g);
            INFO("gradient error " << err << ", energy error " << a.e - ref.e);
            CHECK(err > 1.0e-7);
            CHECK(err < c.g[order - 4]);
            CHECK(std::fabs(a.e - ref.e) < e[order - 4]);
            const auto a3 = evaluate(c.s, key, calc::v3);
            const auto a0 = evaluate(c.s, key, calc::v0);
            COMPARE_REALS(a3.e, a.e, testGetEps(0.02, 1.0e-6));
            COMPARE_REALS(a0.e, a.e, testGetEps(0.02, 1.0e-6));
         }
   }
}

TEST_CASE("PROLATE-error-small-cells", "[ff][ewald][prolate][L2]")
{
   for (const auto* s : {&WATER, &IONS})
      for (const char* box : {CUBE, SKEW}) {
         INFO(s->xyz << " " << box);
         const auto ref = evaluate(*s, box + std::string(TIGHT));
         const auto a = evaluate(*s, box + std::string(PROLATE));
         const double err = testGradientError(a.g, ref.g);
         INFO("gradient error " << err << ", energy error " << a.e - ref.e);
         CHECK(err < 1.0e-3);
         CHECK(std::fabs(a.e - ref.e) < 0.05);
      }
}

// Partial charges, HIPPO, AMOEBA+, charge flux and pyramid sites.
TEST_CASE("PROLATE-error-terms", "[ff][ewald][prolate][L2]")
{
   struct Case
   {
      const System& s;
      const char *box, *tight;
      double g, e;
   };
   const char* const fine = "ewald-cutoff 10.0\newald-alpha 0.5\npme-density 5.0\n";
   // The forces of the pyramid cluster are small; the default Gaussian has an error of 7e-3 there.
   const Case cases[] = {
      {CHARGE, "", fine, 1.0e-3, 0.2},
      {PEPTIDE, "a-axis 30.0\nb-axis 27.0\nc-axis 24.0\n", fine, 1.0e-3, 0.2},
      {PEPTIDE, "a-axis 30.0\nb-axis 32.0\nc-axis 34.0\nalpha 80.0\nbeta 95.0\ngamma 75.0\n", fine, 1.0e-3, 0.2},
      {HIPPO, "", fine, 1.0e-3, 0.3},
      {APLUS, "", "ewald-cutoff 9.0\newald-alpha 0.55\npme-density 4.0\n", 1.0e-3, 0.05},
      {PYRAMID, CUBE, TIGHT, 4.0e-3, 0.05},
      {PYRAMID, SKEW, TIGHT, 4.0e-3, 0.05},
   };
   for (const auto& c : cases) {
      INFO(c.s.xyz << " " << c.s.prm << " " << c.box);
      const auto ref = evaluate(c.s, c.box + std::string(c.tight));
      const auto a = evaluate(c.s, c.box + std::string(PROLATE));
      const double err = testGradientError(a.g, ref.g);
      INFO("gradient error " << err << ", energy error " << a.e - ref.e);
      CHECK(err > 1.0e-7);
      CHECK(err < c.g);
      CHECK(std::fabs(a.e - ref.e) < c.e);
      const auto a3 = evaluate(c.s, c.box + std::string(PROLATE), calc::v3);
      const auto a0 = evaluate(c.s, c.box + std::string(PROLATE), calc::v0);
      COMPARE_REALS(a3.e, a.e, testGetEps(0.02, 1.0e-6));
      COMPARE_REALS(a0.e, a.e, testGetEps(0.02, 1.0e-6));
   }
}

// Atoms of one polarization group of a protein are up to 6.7 Angstroms apart, but the mesh has their direct field, which
// no cutoff may leave there: the energy would jump where it cuts such a pair.
TEST_CASE("PROLATE-scaled-pairs", "[ff][ewald][prolate][L2]")
{
   const std::string key = "polar-eps 1.0D-9\npme-order 8\n";
   const auto ref = evaluate(PROTEIN, key + "ewald-split gaussian\newald-cutoff 10.0\newald-eps 1.0D-11\npme-density 4.0\n");
   for (const char* cut : {"ewald-cutoff 5.5\n", "ewald-cutoff 5.0\n", "ewald-cutoff 7.0\n"}) {
      INFO(cut);
      const auto a = evaluate(PROTEIN, key + PROLATE + cut + "pme-grid 60\n");
      const double err = testGradientError(a.g, ref.g);
      INFO("gradient error " << err << ", energy error " << a.e - ref.e);
      CHECK(err < testGetEps(1.5e-6, 4.5e-7));
      CHECK(std::fabs(a.e - ref.e) < testGetEps(2.0e-3, 2.0e-4));
   }
}

// The same for the partial charges four bonds apart, in the kernel of the charges alone, in the one with Lennard-Jones,
// which runs without analysis, and with lambda derivatives.
TEST_CASE("PROLATE-scaled-charges", "[ff][ewald][prolate][charge][L2]")
{
   const std::string key = "a-axis 40.0\npme-order 8\nvdw-cutoff 9.0\n";
   const std::string tight = key + "ewald-split gaussian\newald-cutoff 10.0\newald-eps 1.0D-11\npme-density 4.0\n";
   const std::string cut = key + PROLATE + "ewald-cutoff 3.0\npme-grid 160\n";
   const std::string lmda = "lambda-mode ost\nele-lmda-map qnt\nligand -1 20\nlambda 0.6\n";
   const int fused = calc::xyz | calc::energy | calc::grad;
   for (const auto& extra : {std::string(""), std::string("vdwterm\n"), "vdwterm\n" + lmda}) {
      INFO(extra);
      const int rc = extra.empty() ? calc::xyz | calc::vmask : fused;
      const auto ref = evaluate(PEPTIDE, tight + extra, calc::v4, rc);
      const auto a = evaluate(PEPTIDE, cut + extra, calc::v4, rc);
      const double err = testGradientError(a.g, ref.g);
      INFO("gradient error " << err << ", energy error " << a.e - ref.e);
      CHECK(err < 1.0e-5);
      CHECK(std::fabs(a.e - ref.e) < 1.0e-2);
   }

   TestLmdaFlagReset lmdaReset;
   TestlmdaResult a[2];
   for (int k = 0; k < 2; ++k) {
      FdTestOptions opts;
      opts.numer = false;
      Run r(PEPTIDE, (k ? tight : cut) + lmda);
      r.init(testlmdaFlags(opts));
      REQUIRE(useProlate() == (k == 0));
      a[k] = testlmdaEvaluate(opts);
      r.session.end();
   }
   REQUIRE(std::fabs(a[1].dedl[0]) > 1);
   for (int j = 0; j < nlmdacol; ++j) {
      COMPARE_REALS(a[0].dedl[j], a[1].dedl[j], 1.0e-2);
      COMPARE_REALS(a[0].d2edl2[j], a[1].d2edl2[j], 1.0e-2);
   }
   for (size_t i = 0; i < a[0].dfdl.size(); ++i)
      COMPARE_REALS(a[0].dfdl[i], a[1].dfdl[i], 1.0e-3);
}

// Without periodic boundaries, the Ewald sum is over a large box around the molecules, whose size follows from the
// cutoff, so both have the same one. Most bricks of the mesh are empty.
TEST_CASE("PROLATE-nonperiodic", "[ff][ewald][prolate][L2]")
{
   struct Case
   {
      const System& s;
      const char* cut;
      double g, e;
   };
   const Case cases[] = {
      {WATER, "", 1.5e-3, 0.05}, // its box is the smallest there is with either cutoff
      {WATER, "ewald-cutoff 9.0\n", 1.0e-3, 0.05},
      {PYRAMID, "ewald-cutoff 9.0\n", 5.0e-3, 0.05},
      {PEPTIDE, "ewald-cutoff 9.0\n", 1.0e-3, 0.05},
   };
   for (const auto& c : cases) {
      INFO(c.s.xyz << " " << c.cut);
      const auto ref = evaluate(c.s, "ewald-cutoff 9.0\newald-alpha 0.45\npme-grid 128\n");
      const auto a = evaluate(c.s, PROLATE + std::string(c.cut));
      const double err = testGradientError(a.g, ref.g);
      INFO("gradient error " << err << ", energy error " << a.e - ref.e);
      CHECK(err > 1.0e-7);
      CHECK(err < c.g);
      CHECK(std::fabs(a.e - ref.e) < c.e);
   }
}

// The gradient is the derivative of the energy on the mesh itself, whatever the error of the mesh.
TEST_CASE("PROLATE-numerical-gradient", "[ff][ewald][prolate][L3]")
{
   struct Case
   {
      const System& s;
      const char *box, *key;
   };
   const Case cases[] = {{IONS, CUBE, ""}, {IONS, SKEW, ""}, {PYRAMID, CUBE, ""}, {PYRAMID, SKEW, ""},
      {APLUS, CUBE, ""}, {APLUS, SKEW, ""}, {IONS, SKEW, "pme-order 4\n"}, {IONS, SKEW, "pme-order 5\n"},
      {IONS, SKEW, "pme-order 7\n"}, {IONS, SKEW, "pme-order 8\n"}};
   for (const auto& c : cases) {
      INFO(c.s.xyz << " " << c.box << c.key);
      Run r(c.s, std::string(c.box) + PROLATE + c.key);
      r.init(calc::xyz | calc::vmask);
      energy(calc::v4);
      std::vector<double> g;
      copyGradientFlat(calc::v4, g);
      for (int i = 0; i < n; ++i) {
         double num[3];
         testgradNumericalAtom(i, testGetEps(1.0e-2, 1.0e-4), num);
         for (int j = 0; j < 3; ++j)
            COMPARE_REALS(g[3 * i + j], num[j], testGetEps(0.1, 1.0e-3));
      }
      r.session.end();
   }
}

// Without the change of the self terms with the volume, which the virial leaves out as that of the B-splines does.
TEST_CASE("PROLATE-numerical-virial", "[ff][ewald][prolate][L3]")
{
   struct Case
   {
      const System& s;
      const char *box, *key;
   };
   const Case cases[] = {{IONS, CUBE, ""}, {IONS, SKEW, ""}, {PYRAMID, CUBE, ""}, {PYRAMID, SKEW, ""},
      {APLUS, CUBE, ""}, {APLUS, SKEW, ""}, {IONS, SKEW, "pme-order 5\n"}, {IONS, SKEW, "pme-order 7\n"},
      {IONS, SKEW, "pme-order 8\n"}};
   for (const auto& c : cases) {
      INFO(c.s.xyz << " " << c.box << c.key);
      Run r(c.s, std::string(c.box) + PROLATE + c.key);
      r.init(testvirFlags());
      const auto v = testvirEvaluate(testGetEps(0.02, 1.0e-3));
      REQUIRE(v.numer);
      for (int k = 0; k < 9; ++k) {
         COMPARE_REALS(v.vanlyt[k], v.vnumer[k], testGetEps(0.1, 0.05));
      }
      r.session.end();
   }
}

// Lambda derivatives of the scaled multipoles with dual topology polarization against finite differences and a tight
// Gaussian sum.
TEST_CASE("PROLATE-lambda", "[ff][ewald][prolate][ast][L3]")
{
   TestLmdaFlagReset lmdaReset;
   const std::string lmda = "lambda-mode ost\nele-lmda-map qnt\nele-lmda-range 0.0 1.0\npol-lmda-map qnt\n"
                            "pol-lmda-range 0.0 1.0\nligand -1 6\nlambda 0.5\n";
   // charge flux of the ligand and pyramid sites too
   const std::string lmdaPyr = "lambda-mode ost\nele-lmda-map qnt\npol-lmda-map qnt\nligand -19 25\nlambda 0.6\n";
   struct Case
   {
      const System& s;
      const std::string& lmda;
      const char* box;
   };
   const char* const CUBE7 = "a-axis 18.1\npme-order 7\n";
   const char* const SKEW8 = "a-axis 18.0\nb-axis 20.0\nc-axis 23.0\nalpha 80.0\nbeta 95.0\ngamma 75.0\npme-order 8\n";
   for (const auto& c : {Case{WATER, lmda, CUBE}, Case{WATER, lmda, SKEW}, Case{PYRAMID, lmdaPyr, CUBE},
           Case{PYRAMID, lmdaPyr, CUBE7}, Case{WATER, lmda, SKEW8}}) {
      INFO(c.s.xyz << " " << c.box);
      TestlmdaResult a[2];
      for (int k = 0; k < 2; ++k) {
         FdTestOptions opts;
         opts.numer = k == 0;
         opts.eps = testGetEps(1.0e-2, 1.0e-3);
         Run r(c.s, c.box + c.lmda + (k ? TIGHT + std::string("pme-order 5\n") : PROLATE));
         r.init(testlmdaFlags(opts));
         a[k] = testlmdaEvaluate(opts);
         r.session.end();
      }
      for (int j = 0; j < nlmdacol; ++j) {
         COMPARE_REALS(a[0].dedl[j], a[0].ndedl[j], testGetEps(0.05, 1.0e-3));
         COMPARE_REALS(a[0].dedl[j], a[1].dedl[j], 0.02);
         COMPARE_REALS(a[0].d2edl2[j], a[1].d2edl2[j], 0.05);
      }
      for (size_t i = 0; i < a[0].dfdl.size(); ++i)
         COMPARE_REALS(a[0].dfdl[i], a[0].ndfdl[i], testGetEps(0.1, 1.0e-2));
   }
}

// The kernel with the lambda derivatives and the one without agree on a pair of charges with a buffer.
TEST_CASE("PROLATE-charge-buffer", "[ff][ewald][prolate][charge][L2]")
{
   TestLmdaFlagReset lmdaReset;
   FdTestOptions opts;
   opts.eps = testGetEps(1.0e-2, 1.0e-3);
   Run r(CHARGE, "chg-buffer 0.05\nlambda-mode ost\nele-lmda-map qnt\nligand -1 3\nlambda 0.6\n");
   r.init(testlmdaFlags(opts));
   REQUIRE(useProlate());
   const TestlmdaResult a = testlmdaEvaluate(opts);
   for (int j = 0; j < nlmdacol; ++j)
      COMPARE_REALS(a.dedl[j], a.ndedl[j], testGetEps(0.05, 1.0e-3));
   for (size_t i = 0; i < a.dfdl.size(); ++i)
      COMPARE_REALS(a.dfdl[i], a.ndfdl[i], testGetEps(0.1, 1.0e-2));
   r.session.end();
}

// The self terms of the mesh follow the box, and come close to those of the exact split on a fine mesh.
TEST_CASE("PROLATE-self", "[ff][ewald][prolate][L2]")
{
   Run r(IONS, CUBE + std::string(PROLATE) + "pme-grid 30\n");
   r.init(calc::xyz | calc::energy);
   const EwaldSelf s = prolateSelf();
   const EwaldSelf g = ewaldSelf(ppme_unit->aewald);
   REQUIRE(s.s0 == g.s0); // the split in use, not a Gaussian
   Box b0, b1;
   boxGetCurrent(b0);
   b1 = b0;
   b1.lvec1 *= 1.01, b1.lvec2 *= 1.01, b1.lvec3 *= 1.01;
   b1.recipa *= 1 / 1.01, b1.recipb *= 1 / 1.01, b1.recipc *= 1 / 1.01;
   boxSetCurrent(b1);
   const EwaldSelf t = prolateSelf();
   REQUIRE(t.s0 != s.s0);
   COMPARE_REALS(t.s0, s.s0, 1.0e-4);
   COMPARE_REALS(t.s1, s.s1, 1.0e-4);
   COMPARE_REALS(t.s2, s.s2, 1.0e-4);
   boxSetCurrent(b0);
   REQUIRE(prolateSelf().s0 == s.s0);
   r.session.end();

   // The split is the same from 11 grid points per cutoff on. Its self terms hardly depend on the grid.
   EwaldSelf f[2];
   for (int k = 0; k < 2; ++k) {
      Run rf(IONS, CUBE + std::string(PROLATE) + "ewald-cutoff 7.0\npme-order 8\npme-grid " + (k ? "40\n" : "30\n"));
      rf.init(calc::xyz | calc::energy);
      f[k] = prolateSelf();
      rf.session.end();
   }
   CHECK_THAT(f[1].s0, Catch::Matchers::WithinRel(f[0].s0, 1.0e-6));
   CHECK_THAT(f[1].s1, Catch::Matchers::WithinRel(f[0].s1, 1.0e-6));
   CHECK_THAT(f[1].s2, Catch::Matchers::WithinRel(f[0].s2, 1.0e-6));
}

// Exchange polarization takes its pairs from the list of the multipoles, whose cutoff has to reach as far.
TEST_CASE("PROLATE-expol-cutoff", "[ff][ewald][prolate][L1]")
{
   const System expol = {"testlmda/expbox.xyz", "commit_dd1761ac/expol.prm",
      "parameters expol\newald\nmultipoleterm only\npolarizeterm\n"
      "exchpol 2 7.57187611 1.00774942 22.92257722 1\nexchpol 1 8.52625781 0.26279239 2.34042498 1\n"
      "exchpol 7 1.28799890 14.03512371 7.21629192 1\nexchpol 15 0.80994925 2.03295455 1.28410603 1\n"
      "exchpol 8 1.09975765 6.89625706 4.51567248 1\nexchpol 16 0.90156301 2.17737556 1.28742270 1\n"};
   Run r(expol, "");
   r.init(calc::xyz | calc::energy);
   REQUIRE(useProlate());
   REQUIRE(switchOff(Switch::EWALD) >= switchOff(Switch::REPULS));
   r.session.end();
}

// Dispersion has its own cutoff, mesh and split, and takes the cutoff of the multipoles unless the key sets one.
namespace {
// ten waters, and the 259 in a truncated octahedron
const char* const DISP_KEY = "parameters water21\nneighbor-list\nlist-buffer 0.4\newald\ndewald\npolar-eps 1.0D-8\n";
const System HIPPO10 = {"testlmda/water2.xyz", "commit_aad9340c/water21.prm", DISP_KEY};
const std::string OCT_BOX = "octahedron\n";
const char* const DISP_TIGHT = "ewald-split gaussian\ndewald-cutoff 8.4\newald-eps 1.0D-9\ndpme-grid 90\ndpme-order 8\n";
const std::string DISP_ONLY = "dispersionterm only\n";
}

TEST_CASE("PROLATE-disp-settings", "[ff][ewald][dewald][prolate][disp][L1]")
{
   const System oct = {OCT.xyz, HIPPO10.prm, DISP_KEY};
   struct Case
   {
      const char* key;
      bool on, shared; ///< The split, and the neighbor list of the multipoles.
      double rc;
      int nfft, order;
   };
   const Case cases[] = {
      {"", true, true, 6.3, 16, 4},
      {"ewald-split prolate\n", true, true, 6.3, 16, 4},
      {"ewald-split gaussian\n", false, true, 7.0, 24, 4},
      {"ewald-cutoff 5.5\nrepuls-cutoff 5.5\nchgtrn-cutoff 5.5\n", true, true, 5.5, 20, 5},
      // a longer cutoff than that of the multipoles needs a list of its own
      {"dewald-cutoff 7.0\n", true, false, 7.0, 12, 4},
      {"dewald-cutoff 5.0\n", true, true, 5.0, 24, 5},
      {"ewald-split gaussian\ndewald-cutoff 8.0\n", false, false, 8.0, 24, 4},
      {"dewald-alpha 0.4\n", false, false, 7.0, 24, 4},
      {"pewald-alpha 0.4\n", true, true, 7.0, 12, 4}, // the multipoles only
      // EWALD-EPS sets the mesh and the points, as far as six points go
      {"ewald-eps 1.0D-6\n", true, true, 6.3, 20, 5},
      {"ewald-eps 1.0D-9\n", true, true, 7.0, 30, 6},
      {"dpme-order 5\n", true, true, 6.3, 16, 5},
      {"dpme-order 8\n", true, true, 6.3, 16, 8},
      {"dpme-grid 30\n", true, true, 6.3, 30, 4},
      {"dpme-grid 16\newald-eps 5.0D-7\n", true, true, 6.3, 16, 6},
      {"pme-density 2.0\n", true, true, 6.3, 54, 4},
      // too coarse
      {"dpme-grid 16\ndewald-cutoff 4.0\n", false, true, 4.0, 16, 4},
      {"ewald-split gaussian\n", false, true, 7.0, 24, 4}, // nothing is left of the cases before
   };
   for (const auto& c : cases) {
      INFO(c.key);
      Run r(oct, OCT_BOX + c.key);
      r.init(calc::xyz | calc::energy);
      REQUIRE(useProlateDisp() == c.on);
      CHECK(dispOnMlist() == c.shared);
      CHECK((dsplistVersion() == Nbl::UNDEFINED) == c.shared);
      CHECK_THAT(switchOff(Switch::DEWALD), Catch::Matchers::WithinAbs(c.rc, 1.0e-5));
      CHECK(dpme_unit->bsorder == c.order);
      CHECK(dpme_unit->nfft1 == c.nfft);
      CHECK(dpme_unit->nfft2 == c.nfft);
      CHECK(dpme_unit->nfft3 == c.nfft);
      r.session.end();
   }
}

TEST_CASE("PROLATE-disp-error", "[ff][ewald][dewald][prolate][disp][L2]")
{
   const System oct = {OCT.xyz, HIPPO10.prm, DISP_KEY};
   struct Case
   {
      const System& s;
      std::string box, key;
      double g, e;
   };
   const char* const FINE = "ewald-eps 1.0D-7\n";
   const Case cases[] = {
      {oct, OCT_BOX, "", 4.0e-4, 0.05},
      {oct, OCT_BOX, "dpme-order 5\n", 4.0e-4, 0.05},
      {oct, OCT_BOX, "dpme-order 6\n", 4.0e-4, 0.05},
      {oct, OCT_BOX, "dewald-cutoff 5.0\n", 4.0e-4, 0.05},
      {oct, OCT_BOX, FINE, 1.0e-5, 5.0e-3},
      {HIPPO10, CUBE, "", 4.0e-4, 0.01},
      {HIPPO10, SKEW, "", 4.0e-4, 0.01},
      {HIPPO10, SKEW, FINE, 1.0e-5, 5.0e-3},
   };
   for (const auto& c : cases) {
      INFO(c.s.xyz << " " << c.box << c.key);
      const auto ref = evaluate(c.s, c.box + DISP_ONLY + DISP_TIGHT);
      const auto a = evaluate(c.s, c.box + DISP_ONLY + c.key);
      const double err = testGradientError(a.g, ref.g);
      INFO("gradient error " << err << ", energy error " << a.e - ref.e);
      CHECK(err > 1.0e-8);
      CHECK(err < c.g);
      CHECK(std::fabs(a.e - ref.e) < c.e);
      const auto a3 = evaluate(c.s, c.box + DISP_ONLY + c.key, calc::v3);
      const auto a0 = evaluate(c.s, c.box + DISP_ONLY + c.key, calc::v0);
      COMPARE_REALS(a3.e, a.e, testGetEps(2.0e-3, 1.0e-8));
      COMPARE_REALS(a0.e, a.e, testGetEps(2.0e-3, 1.0e-8));
   }
}

// The mesh has every pair at full strength, so the ones with a scale factor are corrected for past the cutoff, too: here
// those are atoms four bonds apart. With shorter cutoffs, the damping of the dispersion past them shows.
TEST_CASE("PROLATE-disp-scaled-pairs", "[ff][ewald][dewald][prolate][disp][L2]")
{
   const System mix = {"testlmda/hipmix.xyz", "commit_4a558d00/hippo19.prm",
      "parameters hippo19\na-axis 35.0\nb-axis 30.0\nc-axis 25.0\ndewald\ndispersionterm only\nchgflxterm none\n"};
   const auto ref = evaluate(mix, "ewald-split gaussian\ndewald-cutoff 9.0\newald-eps 1.0D-9\npme-density 4.0\ndpme-order 8\n");
   const auto a = evaluate(mix, "dewald-cutoff 4.5\ndpme-grid 72 60 50\ndpme-order 6\n");
   const double err = testGradientError(a.g, ref.g);
   INFO("gradient error " << err << ", energy error " << a.e - ref.e);
   CHECK(err < 3.0e-4);
   CHECK(std::fabs(a.e - ref.e) < 5.0e-3);
}

TEST_CASE("PROLATE-disp-numerical", "[ff][ewald][dewald][prolate][disp][L3]")
{
   for (const char* box : {CUBE, SKEW}) {
      for (const char* order : {"", "dpme-order 6\n"}) {
         INFO(box << order);
         const std::string key = box + DISP_ONLY + order;
         Run r(HIPPO10, key);
         r.init(calc::xyz | calc::vmask);
         REQUIRE(useProlateDisp());
         energy(calc::v4);
         std::vector<double> g;
         copyGradientFlat(calc::v4, g);
         for (int i = 0; i < n; ++i) {
            double num[3];
            testgradNumericalAtom(i, testGetEps(1.0e-2, 1.0e-4), num);
            for (int j = 0; j < 3; ++j)
               COMPARE_REALS(g[3 * i + j], num[j], testGetEps(1.0e-2, 1.0e-5));
         }
         r.session.end();

         Run rv(HIPPO10, key);
         rv.init(testvirFlags());
         const auto v = testvirEvaluate(testGetEps(0.02, 1.0e-3));
         REQUIRE(v.numer);
         for (int k = 0; k < 9; ++k)
            COMPARE_REALS(v.vanlyt[k], v.vnumer[k], testGetEps(1.0e-2, 1.0e-4));
         rv.session.end();
      }
   }
}

// The van der Waals lambda of two waters, on the meshes of the environment and of the ligand.
TEST_CASE("PROLATE-disp-lambda", "[ff][ewald][dewald][prolate][disp][L3]")
{
   TestLmdaFlagReset lmdaReset;
   const std::string lmda = "lambda-mode ost\nvdw-lmda-map qnt\nvdw-lmda-range 0.0 1.0\nligand -1 6\nlambda 0.6\n";
   for (const char* box : {CUBE, SKEW}) {
      INFO(box);
      TestlmdaResult a[2];
      for (int k = 0; k < 2; ++k) {
         FdTestOptions opts;
         opts.numer = k == 0;
         opts.eps = testGetEps(1.0e-2, 1.0e-3);
         Run r(HIPPO10, box + DISP_ONLY + lmda + (k ? DISP_TIGHT : "ewald-eps 1.0D-7\n"));
         r.init(testlmdaFlags(opts));
         REQUIRE(useProlateDisp() == (k == 0));
         a[k] = testlmdaEvaluate(opts);
         r.session.end();
      }
      REQUIRE(std::fabs(a[1].dedl[0]) > 0.01);
      for (int j = 0; j < nlmdacol; ++j) {
         COMPARE_REALS(a[0].dedl[j], a[0].ndedl[j], testGetEps(5.0e-3, 1.0e-5));
         COMPARE_REALS(a[0].dedl[j], a[1].dedl[j], 1.0e-3);
         COMPARE_REALS(a[0].d2edl2[j], a[1].d2edl2[j], 1.0e-3);
      }
      for (size_t i = 0; i < a[0].dfdl.size(); ++i)
         COMPARE_REALS(a[0].dfdl[i], a[0].ndfdl[i], testGetEps(5.0e-3, 1.0e-4));
   }
}

// After the solve, repulsion and dispersion take their pairs from the list of the solver, and without polarization they
// look for them.
TEST_CASE("PROLATE-solver-pairs", "[ff][ewald][dewald][prolate][disp][repuls][L2]")
{
   const System oct = {OCT.xyz, HIPPO10.prm, DISP_KEY};
   auto gradients = [&](const std::string& extra) {
      Run r(oct, OCT_BOX + extra);
      r.init(calc::xyz | calc::vmask); // with analysis, so that the terms are apart
      REQUIRE(dispOnMlist());
      std::vector<std::vector<double>> g;
      for (int vers : {calc::v1, calc::v4, calc::v5, calc::v6}) {
         energy(vers);
         for (const auto& d : {std::array<grad_prec*, 3>{dedspx, dedspy, dedspz}, {derx, dery, derz}}) {
            std::vector<double> x(n), y(n), z(n);
            copyGradient(vers, x.data(), y.data(), z.data(), d[0], d[1], d[2]);
            x.insert(x.end(), y.begin(), y.end());
            x.insert(x.end(), z.begin(), z.end());
            g.push_back(x);
         }
         if (vers & calc::energy)
            g.push_back({energy_edsp, energy_er});
         if (vers & calc::virial) {
            g.emplace_back(virial_edsp, virial_edsp + 9);
            g.emplace_back(virial_er, virial_er + 9);
         }
      }
      r.session.end();
      return g;
   };
   for (const char* key : {"", "dewald-cutoff 5.0\n"}) {
      INFO(key);
      const auto a = gradients(key), b = gradients(key + std::string("polarizeterm none\n"));
      REQUIRE(a.size() == b.size());
      for (size_t k = 0; k < a.size(); ++k) {
         INFO(k);
         REQUIRE(a[k].size() == b[k].size());
         for (size_t i = 0; i < a[k].size(); ++i)
            COMPARE_REALS(a[k][i], b[k][i], testGetEps(1.0e-3, 1.0e-9));
      }
   }
}

TEST_CASE("PROLATE-refusals", "[ff][ewald][prolate][L1]")
{
   auto refused = [](const System& s, const std::string& extra, const std::string& why) {
      INFO(extra << " " << why);
      Run r(s, extra);
      REQUIRE_THROWS_WITH(r.init(calc::xyz | calc::energy), Catch::Matchers::ContainsSubstring(why));
   };
   refused(OCT, "ewald-split bessel\n", "EWALD-SPLIT BESSEL");
   refused(OCT, "ewald-split prolate\newald-cutoff 4.0\npme-grid 16\n", "needs 3 PME grid points");
   refused(OCT, "ewald-split prolate\newald-cutoff 7.0\npme-grid 64\n", "more than 16 PME grid points");
   refused(OCT, "ewald-split prolate\newald-alpha 0.4\n", "has no EWALD-ALPHA");
   refused(OCT, "ewald-split prolate\npme-order 9\n", "PME-ORDER from 4 to 8");
   refused(HIPPO, "dpme-grid 20\ndpme-order 8\n", "A PME grid of 20 points is not supported");
   refused(WATER, "ewald-split prolate\na-axis 90.0\npme-grid 12\n", "cannot reach this EWALD-EPS with this PME grid");
   // it would take a cutoff of 10.7 Angstroms, beyond half of the box
   refused(WATER, "ewald-split prolate\na-axis 18.6\npme-grid 16\newald-eps 2.5D-9\n",
      "cannot reach this EWALD-EPS with this PME grid");
}
#endif

#if TINKER_CUDART and not TINKER_GPULANG_CUDA
// An OpenACC build has the prolate split where it runs the CUDA kernels, which it leaves without neighbor lists.
TEST_CASE("PROLATE-platform", "[ff][ewald][prolate][L1]")
{
   const System nolist = {OCT.xyz, OCT.prm, "parameters water03\noctahedron\nvdw-cutoff 7.0\newald\n"};
   for (int k = 0; k < 4; ++k) {
      INFO(k);
      // the diagonal preconditioner has no list
      Run r(k == 1 ? nolist : OCT, k == 3 ? "usolve-diagonal\n" : "");
      if (k == 2)
         r.session.useAccKernels();
      r.init(calc::xyz | calc::energy | calc::grad);
      const bool cuda = pltfm_config & Platform::CUDA;
      REQUIRE(useProlate() == cuda);
      REQUIRE(cuda == (k == 0 or k == 3));
      energy(calc::v4);
      r.session.end();
   }
}
#endif
