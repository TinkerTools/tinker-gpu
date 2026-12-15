#include "ff/energy.h"
#include "md/integrator.h"
#include "md/misc.h"
#include "tool/iofortstr.h"
#include <tinker/detail/bath.hh>
#include <tinker/detail/mdstuf.hh>

#include "test.h"
#include "testrt.h"

#include <string>
#include <vector>

using namespace tinker;

static const char* respa_intg = R"**(
integrator  vrespa
thermostat  bussi
barostat    montecarlo
)**";

TEST_CASE("NPT-VRESPA", "[ff][npt][respa][L4]")
{
   const char* k = "test_arbox.key";
   const char* d = "test_arbox.dyn";
   const char* x = "test_arbox.xyz";

   std::string k0 = respa_intg;
   TestFile fke(TINKER9_DIRSTR "/test/file/arbox/arbox.key", k, k0);

   TestFile fd(TINKER9_DIRSTR "/test/file/arbox/arbox.dyn", d);
   TestFile fx(TINKER9_DIRSTR "/test/file/arbox/arbox.xyz", x);
   TestFile fp(TINKER9_DIRSTR "/test/file/commit_6fe8e913/amoeba09.prm");

   const char* argv[] = {"dummy", x};
   int argc = 2;
   TestSession session(argc, argv);
   testMdInit(298., 1);

   rc_flag = calc::xyz | calc::vel | calc::mass | calc::energy | calc::grad | calc::md | calc::virial;
   session.init();

   COMPARE_INTS(mdstuf::nrespa, 2);
   COMPARE_INTS(bath::voltrial, 25);
   COMPARE_INTS(mdstuf::nfree, 645);
   COMPARE_REALS(bath::volmove, 100, 1e-12);
   COMPARE_REALS(bath::tautemp, 0.2, 1e-12);
   COMPARE_REALS(bath::taupres, 2.0, 1e-12);
   FstrView itg = mdstuf::integrate;
   REQUIRE(itg == "VRESPA");

   session.end();
   bath::kelvin = 0.;
   bath::atmsph = 0.;
   bath::isothermal = 0;
   bath::isobaric = 0;
}

// RESPA-INNER 1 takes Verlet steps: the start allocates no fast and slow
// gradients, and the trajectory is that of Verlet.
TEST_CASE("RESPA-Inner1", "[ff][respa][L4]")
{
   const char* k = "test_arbox.key";
   const char* d = "test_arbox.dyn";
   const char* x = "test_arbox.xyz";
   TestRemoveFileOnExit rmarc("test_arbox.arc");

   const int nsteps = 3;
   const double dt_ps = 0.001;
   auto run = [&](const char* itg) {
      std::string k0 = std::string("integrator  ") + itg + "\nrespa-inner  1\n";
      TestFile fke(TINKER9_DIRSTR "/test/file/arbox/arbox.key", k, k0);
      TestFile fd(TINKER9_DIRSTR "/test/file/arbox/arbox.dyn", d);
      TestFile fx(TINKER9_DIRSTR "/test/file/arbox/arbox.xyz", x);
      TestFile fp(TINKER9_DIRSTR "/test/file/commit_6fe8e913/amoeba09.prm");

      const char* argv[] = {"dummy", x};
      int argc = 2;
      TestSession session(argc, argv);
      testMdInit(0, 0);
      rc_flag = calc::xyz | calc::vel | calc::mass | calc::energy | calc::grad | calc::md | calc::virial;
      session.init();
      COMPARE_INTS(mdstuf::nrespa, 1);

      BasicIntegrator* intg;
      if (std::string(itg) == "verlet")
         intg = new VerletIntegrator(ThermostatEnum::NONE, BarostatEnum::NONE);
      else
         intg = new RespaIntegrator(ThermostatEnum::NONE, BarostatEnum::NONE);
      std::vector<double> e;
      for (int i = 1; i <= nsteps; ++i) {
         intg->dynamic(i, dt_ps);
         T_prec temp;
         kinetic(temp);
         e.push_back(esum);
         e.push_back(eksum);
      }
      delete intg;
      session.end();
      return e;
   };

   auto ev = run("verlet");
   auto er = run("vrespa");
   REQUIRE(ev.size() == er.size());
   for (size_t i = 0; i < ev.size(); ++i) {
      INFO(i);
      REQUIRE(er[i] == Approx(ev[i]).margin(1e-6));
   }
}
