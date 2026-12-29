#include "ff/energy.h"
#include "ff/pme.h"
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

   Octwater(int rc, const std::string& extra)
      : fxyz(TINKER9_DIRSTR "/test/file/trunc8/octwater.xyz", argv[1])
      , fkey(TINKER9_DIRSTR "/test/file/trunc8/octhippoc6.key", "test_kewald.key", "\n" + extra)
      , fprm(TINKER9_DIRSTR "/test/file/trunc8/water21c6.prm")
      , session(2, argv)
   {
      rc_flag = rc;
      session.init();
   }
};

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
// The reference coefficients solve erfc(a*7)/7 = eps (test_kewald.f).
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
      Octwater s(calc::xyz | calc::energy, c.key);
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
   auto ref = gradient("ewald-cutoff 10.0\ndewald-cutoff 10.0\newald-eps 1.0D-8\npme-density 2.5\n");
   double num = 0, den = 0;
   for (size_t i = 0; i < ref.size(); ++i) {
      num += std::pow(g[i] - ref[i], 2);
      den += std::pow(ref[i], 2);
   }
   const double err = std::sqrt(num / den);
   INFO("relative RMS gradient error " << err);
   REQUIRE(err > 1.0e-6);
   REQUIRE(err < 1.0e-3);
}
