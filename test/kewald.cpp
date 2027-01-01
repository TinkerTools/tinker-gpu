#include "ff/energy.h"
#include "ff/pme.h"
#include "tool/ioprint.h"
#include "tool/xtesthelper.h"

#include "test.h"
#include "testrt.h"

#include <cmath>
#include <string>
#include <vector>

using namespace tinker;

namespace {
// The HIPPO octahedral water box of 26 Angstroms, with Ewald sums for the
// electrostatics and the dispersion, both cut off at 7 Angstroms.
struct Octwater
{
   const char* argv[2] = {"dummy", "test_kewald.xyz"};
   TestFile fxyz, fkey, fprm;
   TestSession session;

   Octwater(int rc, const std::string& extra, bool acc = false,
      const std::string& key = TINKER9_DIRSTR "/test/file/trunc8/octhippoc6.key")
      : fxyz(TINKER9_DIRSTR "/test/file/trunc8/octwater.xyz", argv[1])
      , fkey(key, "test_kewald.key", "\n" + extra)
      , fprm(TINKER9_DIRSTR "/test/file/trunc8/water21c6.prm")
      , session(2, argv)
   {
      rc_flag = rc;
      if (acc)
         session.useAccKernels();
      session.init();
   }
};

// The same waters with the partial charges of TIP3P.
const char* const TIP3P =
   "parameters none\noctahedron\nneighbor-list\nlist-buffer 0.5\newald\newald-cutoff 7.0\nchargeterm only\n"
   "atom 1 O \"TIP3P O\" 8 15.999 2\natom 2 H \"TIP3P H\" 1 1.008 1\nvdw 1 3.15 0.152\nvdw 2 0.0 0.0\n"
   "bond 1 2 529.6 0.9572\nangle 2 1 2 34.05 104.52\ncharge 1 -0.834\ncharge 2 0.417\n";

void checkUnit(PMEUnit u, double alpha, int nfft)
{
   auto p = u->getParams();
   REQUIRE_THAT(p.aewald, Catch::Matchers::WithinAbs(alpha, 1.0e-6));
   REQUIRE(p.nfft1 == nfft);
   REQUIRE(p.nfft2 == nfft);
   REQUIRE(p.nfft3 == nfft);
}
}

// The coefficients and the grids the PME objects take from the Fortran setup.
// The reference coefficients solve erfc(a*7)/7 = eps (test_kewald.f). Those of
// the prolate split are in PROLATE-settings.
TEST_CASE("KEWALD-settings", "[ff][ewald][dewald][L1]")
{
   const double a = 0.41802405349340, a8 = 0.54459051633620;
   struct Case
   {
      const char* key;
      double ae, ap, ad;
      int nfft, ndfft;
   };
   const Case cases[] = {
      {"", a, a, a, 24, 24},
      {"ewald-eps 1.0D-8\n", a8, a8, a8, 24, 24},
      {"pme-density 1.2\n", a, a, a, 32, 32},
      {"pme-density 1.2\npme-grid 36\n", a, a, a, 36, 32},
      {"dpme-grid 20\n", a, a, a, 24, 20},
      {"ewald-alpha 0.4\newald-eps 1.0D-8\n", 0.4, 0.4, 0.4, 24, 24},
      {"ewald-alpha 0.4\npewald-alpha 0.5\ndewald-alpha 0.3\n", 0.4, 0.5, 0.3, 24, 24},
   };
   for (const auto& c : cases) {
      INFO(c.key);
      Octwater s(calc::xyz | calc::energy, "ewald-split gaussian\n" + std::string(c.key));
      checkUnit(epme_unit, c.ae, c.nfft);
      checkUnit(ppme_unit, c.ap, c.nfft);
      checkUnit(dpme_unit, c.ad, c.ndfft);
      s.session.end();
   }
}

// The gradient of the default settings against that of long cutoffs, a tight
// tolerance and a fine grid.
TEST_CASE("KEWALD-default-error", "[ff][ewald][dewald][L2]")
{
   auto gradient = [](const std::string& extra) {
      Octwater s(calc::xyz | calc::energy | calc::grad, "polar-eps 1.0D-7\n" + extra);
      energy(calc::v4);
      std::vector<double> g;
      copyGradientFlat(calc::v4, g);
      s.session.end();
      return g;
   };
   auto g = gradient("");
   auto ref = gradient("ewald-split gaussian\newald-cutoff 10.0\ndewald-cutoff 10.0\newald-eps 1.0D-8\npme-density 2.5\n");
   const double err = testGradientError(g, ref);
   INFO("relative RMS gradient error " << err);
   REQUIRE(err > 1.0e-6);
   REQUIRE(err < 1.0e-3);
}

// Splines of order 4 to 8 of the Gaussian split, for charges and dispersion, with the CUDA and the OpenACC kernels.
TEST_CASE("KEWALD-spline-orders", "[ff][ewald][dewald][L2]")
{
   struct Case
   {
      std::string file, key;
      double g[5]; ///< Of order 4 to 8, about 1.5 times the errors.
   };
   const Case cases[] = {
      {"", TIP3P, {2.7e-3, 7.0e-4, 2.3e-4, 8.0e-5, 3.3e-5}},
      {TINKER9_DIRSTR "/test/file/trunc8/octhippoc6.key", "dispersionterm only\n",
         {5.0e-3, 1.1e-3, 3.6e-4, 1.1e-4, 4.4e-5}},
   };
   for (const auto& c : cases) {
      auto gradient = [&](const std::string& extra, bool acc) {
         Octwater s(calc::xyz | calc::energy | calc::grad, c.key + "ewald-split gaussian\n" + extra, acc, c.file);
         energy(calc::v4);
         std::vector<double> g;
         copyGradientFlat(calc::v4, g);
         s.session.end();
         return g;
      };
      const char* const fine = "ewald-alpha 0.55\newald-cutoff 10.0\ndewald-cutoff 10.0\npme-grid 90\n"
                               "dpme-grid 90\npme-order 8\ndpme-order 8\n";
      const auto ref = gradient(fine, false);
      for (int acc = 0; acc <= (TINKER_GPULANG_CUDA ? 0 : 1); ++acc)
         for (int order = 4; order <= 8; ++order) {
            const std::string key = format("ewald-eps 1.0D-8\npme-grid 36\ndpme-grid 36\npme-order %d\ndpme-order %d\n",
               order, order);
            INFO(c.key << key << "acc " << acc);
            const double err = testGradientError(gradient(key, acc), ref);
            INFO("relative RMS gradient error " << err);
            CHECK(err > 1.0e-7);
            CHECK(err < c.g[order - 4]);
         }
   }
}
