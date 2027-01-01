#include "math/random.h"
#include "md/integrator.h"
#include "md/stochastic.h"
#include <string>
#include <tinker/detail/bath.hh>

#include "test.h"
#include "testrt.h"

using namespace tinker;

namespace {
const char* fkey = "test_g3.key";
const char* fdyn = "test_g3.dyn";
const char* fxyz = "test_g3.xyz";

// g3 without the RANDOMSEED line of the stochastic fixture
std::string keyText(std::string extra)
{
   return "PARAMETERS hostsG3.prm\n" + extra;
}

struct Drawn
{
   int seed;
   double u;
};

// Resolves the seed for a key and takes the first uniform deviate.
Drawn resolve(std::string extra)
{
   TestFile fke("", fkey, keyText(extra));
   const char* argv[] = {"dummy", fxyz};
   int argc = 2;
   TestSession session(argc, argv);
   randomData(RcOp::INIT);
   return {randomSeed(), random<double>()};
}

bool fresh(int seed)
{
   return 1 <= seed and seed <= 2147483562;
}
}

TEST_CASE("RandomSeed", "[util][random][L1]")
{
   SECTION("Resolve")
   {
      TestFile fx(TINKER9_DIRSTR "/test/file/stochastic/g3.xyz", fxyz);
      TestFile fp(TINKER9_DIRSTR "/test/file/stochastic/hostsG3.prm");

      // An explicit seed is used as given, with Fortran's lower bound of 1,
      // and gives the same stream every time.
      auto a = resolve("RANDOMSEED 7\n");
      auto b = resolve("RANDOMSEED 7\n");
      COMPARE_INTS(a.seed, 7);
      REQUIRE(a.u == b.u);
      COMPARE_INTS(resolve("RANDOMSEED -3\n").seed, 1);

      // No seed, a RANDOMSEED with no value, or RANDOMSEED 0 draws a fresh
      // seed every time, in the range the SD L'Ecuyer generator accepts.
      for (std::string extra : {"", "RANDOMSEED\n", "RANDOMSEED 0\n"}) {
         CAPTURE(extra);
         auto c = resolve(extra);
         auto d = resolve(extra);
         REQUIRE(fresh(c.seed));
         REQUIRE(fresh(d.seed));
         REQUIRE(c.seed != d.seed);
         REQUIRE(c.u != d.u);
      }
   }

   SECTION("StochasticFollowsSeed")
   {
      // The SD noise uses the seed randomData() resolved, whether it came
      // from RANDOMSEED or was drawn fresh. The integrator is built directly
      // on a Verlet setup, as in the SD guard-rail test.
      for (std::string extra : {"", "RANDOMSEED 11\n"}) {
         CAPTURE(extra);
         TestFile fke("", fkey, keyText("INTEGRATOR VERLET\nFRICTION 1.0\n" + extra));
         TestFile fd(TINKER9_DIRSTR "/test/file/stochastic/g3.dyn", fdyn);
         TestFile fx(TINKER9_DIRSTR "/test/file/stochastic/g3.xyz", fxyz);
         TestFile fp(TINKER9_DIRSTR "/test/file/stochastic/hostsG3.prm");
         const char* argv[] = {"dummy", fxyz};
         int argc = 2;
         TestSession session(argc, argv);
         testMdInit(298., 0.);
         rc_flag = calc::xyz | calc::vel | calc::mass | calc::energy | calc::grad | calc::md;
         session.init();
         {
            StochasticIntegrator intg;
            REQUIRE(sdGetSeed() == (unsigned int)randomSeed());
         }
         if (extra == "")
            REQUIRE(fresh(randomSeed()));
         else
            COMPARE_INTS(randomSeed(), 11);
         session.end();
         bath::kelvin = 0.;
         bath::isothermal = 0;
      }
   }
}
