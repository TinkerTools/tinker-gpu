#include "ff/amoeba/induce.h"
#include "ff/atom.h"
#include "ff/dlmda.h"
#include "ff/energy.h"
#include "ff/eost.h"
#include "ff/modamoeba.h"
#include "ff/ost.h"
#include "ff/potent.h"
#include "md/integrator.h"
#include "md/misc.h"
#include "tool/iofortstr.h"
#include <tinker/detail/bath.hh>
#include <tinker/detail/boxes.hh>
#include <tinker/detail/inform.hh>
#include <tinker/detail/polpot.hh>

#include "test.h"
#include "testrt.h"

#include <cmath>
#include <memory>
#include <string>
#include <vector>

using namespace tinker;

static int usage_ = calc::xyz | calc::vel | calc::mass | calc::energy | calc::grad | calc::md | calc::virial;

static BasicIntegrator* intg;
static Box dup_buf_box;

TEST_CASE("NPT-Berendsen-Iso", "[ff][npt][Berendsen][iso][L4]")
{
   const char* txt_intg = R"**(
   integrator   respa
   thermostat   nose-hoover
   barostat     berendsen
   tau-pressure 2.0
   respa-inner  4
   )**";

   double ref_ekin[] = {1630.7613, 1639.6582, 1631.8889, 1640.1924, 1648.8820};
   double ref_epot[] = {-9180.0031, -9190.1984, -9183.4859, -9192.0321, -9200.2299};
   double ref_latlen[] = {29.856795, 29.856795, 29.856795, 29.856852, 29.856852, 29.856852, 29.856587, 29.856587,
      29.856587, 29.856175, 29.856175, 29.856175, 29.855935, 29.855935, 29.855935};
   double ref_latang[] = {90.000000, 90.000000, 90.000000, 90.000000, 90.000000, 90.000000, 90.000000, 90.000000,
      90.000000, 90.000000, 90.000000, 90.000000, 90.000000, 90.000000, 90.000000};

   const char* k = "test_water30.key";
   const char* d = "test_water30.dyn";
   const char* x = "test_water30.xyz";

   std::string k0 = txt_intg;
   TestFile fke(TINKER9_DIRSTR "/test/file/water30/water30.key", k, k0);

   TestFile fd(TINKER9_DIRSTR "/test/file/water30/water30_iso.dyn", d);
   TestFile fx(TINKER9_DIRSTR "/test/file/water30/water30_iso.xyz", x);
   TestFile fp(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");

   const char* argv[] = {"dummy", x};
   int argc = 2;
   TestSession session(argc, argv);
   testMdInit(298., 1.);

   rc_flag = usage_;
   session.init();

   const double dt_ps = 0.002;
   const int nsteps = 5;
   const double eps_e = 0.0001;
   const double eps_l = 1e-6;
   std::vector<double> epots, eksums, latlen, latang;
   int old = inform::iwrite;
   inform::iwrite = 1;
   ThermostatEnum thermostat = ThermostatEnum::NHC;
   BarostatEnum barostat = BarostatEnum::BERENDSEN;
   intg = new RespaIntegrator(thermostat, barostat);
   for (int i = 1; i <= nsteps; ++i) {
      intg->dynamic(i, dt_ps);
      T_prec temp;
      kinetic(temp);
      epots.push_back(esum);
      eksums.push_back(eksum);
      boxGetCurrent(dup_buf_box);
      boxSetTinker(dup_buf_box);
      latlen.push_back(boxes::xbox);
      latlen.push_back(boxes::ybox);
      latlen.push_back(boxes::zbox);
      latang.push_back(boxes::alpha);
      latang.push_back(boxes::beta);
      latang.push_back(boxes::gamma);
   }
   inform::iwrite = old;

   delete intg;
   intg = nullptr;
   session.end();

   for (int i = 0; i < nsteps; ++i) {
      REQUIRE(epots[i] == Approx(ref_epot[i]).margin(eps_e));
      REQUIRE(eksums[i] == Approx(ref_ekin[i]).margin(eps_e));
   }

   for (int i = 0; i < 3 * nsteps; ++i) {
      REQUIRE(latlen[i] == Approx(ref_latlen[i]).margin(eps_l));
      REQUIRE(latang[i] == Approx(ref_latang[i]).margin(eps_l));
   }

   TestRemoveFileOnExit("test_water30.arc");
   bath::kelvin = 0.;
   bath::atmsph = 0.;
   bath::isothermal = 0;
   bath::isobaric = 0;
}

TEST_CASE("NPT-Berendsen-Semiiso", "[ff][npt][Berendsen][semiiso][L4]")
{
   const char* txt_intg = R"**(
   integrator   respa
   thermostat   nose-hoover
   barostat     berendsen
   tau-pressure 2.0
   respa-inner  4
   pressure     semi
   )**";

   double ref_ekin[] = {2483.2001, 2490.7089, 2503.0443, 2479.1654, 2533.9361};
   double ref_epot[] = {-7260.0708, -7269.5763, -7283.1096, -7256.3057, -7311.9116};
   double ref_latlen[] = {36.250446, 36.250446, 27.983411, 36.250164, 36.250164, 27.983195, 36.249754, 36.249754,
      27.982458, 36.249254, 36.249254, 27.982251, 36.248670, 36.248670, 27.982709};
   double ref_latang[] = {90.000000, 90.000000, 90.000000, 90.000000, 90.000000, 90.000000, 90.000000, 90.000000,
      90.000000, 90.000000, 90.000000, 90.000000, 90.000000, 90.000000, 90.000000};

   const char* k = "test_water30.key";
   const char* d = "test_water30.dyn";
   const char* x = "test_water30.xyz";

   std::string k0 = txt_intg;
   TestFile fke(TINKER9_DIRSTR "/test/file/water30/water30.key", k, k0);

   TestFile fd(TINKER9_DIRSTR "/test/file/water30/water30_semiiso.dyn", d);
   TestFile fx(TINKER9_DIRSTR "/test/file/water30/water30_semiiso.xyz", x);
   TestFile fp(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");

   const char* argv[] = {"dummy", x};
   int argc = 2;
   TestSession session(argc, argv);
   testMdInit(298., 1.);

   rc_flag = usage_;
   session.init();

   const double dt_ps = 0.002;
   const int nsteps = 5;
   const double eps_e = 0.0001;
   const double eps_l = 1e-6;
   std::vector<double> epots, eksums, latlen, latang;
   int old = inform::iwrite;
   inform::iwrite = 1;
   ThermostatEnum thermostat = ThermostatEnum::NHC;
   BarostatEnum barostat = BarostatEnum::BERENDSEN;
   intg = new RespaIntegrator(thermostat, barostat);
   for (int i = 1; i <= nsteps; ++i) {
      intg->dynamic(i, dt_ps);
      T_prec temp;
      kinetic(temp);
      epots.push_back(esum);
      eksums.push_back(eksum);
      boxGetCurrent(dup_buf_box);
      boxSetTinker(dup_buf_box);
      latlen.push_back(boxes::xbox);
      latlen.push_back(boxes::ybox);
      latlen.push_back(boxes::zbox);
      latang.push_back(boxes::alpha);
      latang.push_back(boxes::beta);
      latang.push_back(boxes::gamma);
   }
   inform::iwrite = old;

   delete intg;
   intg = nullptr;
   session.end();

   for (int i = 0; i < nsteps; ++i) {
      REQUIRE(epots[i] == Approx(ref_epot[i]).margin(eps_e));
      REQUIRE(eksums[i] == Approx(ref_ekin[i]).margin(eps_e));
   }

   for (int i = 0; i < 3 * nsteps; ++i) {
      REQUIRE(latlen[i] == Approx(ref_latlen[i]).margin(eps_l));
      REQUIRE(latang[i] == Approx(ref_latang[i]).margin(eps_l));
   }

   TestRemoveFileOnExit("test_water30.arc");
   bath::kelvin = 0.;
   bath::atmsph = 0.;
   bath::isothermal = 0;
   bath::isobaric = 0;
}

TEST_CASE("NPT-Berendsen-Aniso", "[ff][npt][Berendsen][aniso][L4]")
{
   const char* txt_intg = R"**(
   integrator   respa
   thermostat   nose-hoover
   barostat     berendsen
   tau-pressure 2.0
   respa-inner  4
   pressure     aniso
   )**";

   double ref_ekin[] = {2395.2322, 2375.9766, 2405.2815, 2422.3091, 2418.0882};
   double ref_epot[] = {-7792.4430, -7772.6560, -7803.0213, -7819.9987, -7814.7879};
   double ref_latlen[] = {30.546352, 26.475403, 34.816054, 30.545926, 26.475520, 34.815449, 30.545653, 26.474923,
      34.814806, 30.545557, 26.474229, 34.814264, 30.545349, 26.474246, 34.814024};
   double ref_latang[] = {92.286896, 100.717918, 88.330348, 92.287550, 100.716513, 88.331962, 92.287777, 100.715072,
      88.333794, 92.286997, 100.716222, 88.334694, 92.285760, 100.719036, 88.335105};

   const char* k = "test_water30.key";
   const char* d = "test_water30.dyn";
   const char* x = "test_water30.xyz";

   std::string k0 = txt_intg;
   TestFile fke(TINKER9_DIRSTR "/test/file/water30/water30.key", k, k0);

   TestFile fd(TINKER9_DIRSTR "/test/file/water30/water30_aniso.dyn", d);
   TestFile fx(TINKER9_DIRSTR "/test/file/water30/water30_aniso.xyz", x);
   TestFile fp(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");

   const char* argv[] = {"dummy", x};
   int argc = 2;
   TestSession session(argc, argv);
   testMdInit(298., 1.);

   rc_flag = usage_;
   session.init();

   const double dt_ps = 0.002;
   const int nsteps = 5;
   const double eps_e = 0.0001;
   const double eps_l = 1e-6;
   std::vector<double> epots, eksums, latlen, latang;
   int old = inform::iwrite;
   inform::iwrite = 1;
   ThermostatEnum thermostat = ThermostatEnum::NHC;
   BarostatEnum barostat = BarostatEnum::BERENDSEN;
   intg = new RespaIntegrator(thermostat, barostat);
   for (int i = 1; i <= nsteps; ++i) {
      intg->dynamic(i, dt_ps);
      T_prec temp;
      kinetic(temp);
      epots.push_back(esum);
      eksums.push_back(eksum);
      boxGetCurrent(dup_buf_box);
      boxSetTinker(dup_buf_box);
      latlen.push_back(boxes::xbox);
      latlen.push_back(boxes::ybox);
      latlen.push_back(boxes::zbox);
      latang.push_back(boxes::alpha);
      latang.push_back(boxes::beta);
      latang.push_back(boxes::gamma);
   }
   inform::iwrite = old;

   delete intg;
   intg = nullptr;
   session.end();

   for (int i = 0; i < nsteps; ++i) {
      REQUIRE(epots[i] == Approx(ref_epot[i]).margin(eps_e));
      REQUIRE(eksums[i] == Approx(ref_ekin[i]).margin(eps_e));
   }

   for (int i = 0; i < 3 * nsteps; ++i) {
      REQUIRE(latlen[i] == Approx(ref_latlen[i]).margin(eps_l));
      REQUIRE(latang[i] == Approx(ref_latang[i]).margin(eps_l));
   }

   TestRemoveFileOnExit("test_water30.arc");
   bath::kelvin = 0.;
   bath::atmsph = 0.;
   bath::isothermal = 0;
   bath::isobaric = 0;
}

TEST_CASE("NPT-Bussi-Iso", "[ff][npt][Bussi][iso][L4]")
{
   const char* txt_intg = R"**(
   integrator   respa
   thermostat   nose-hoover
   barostat     bussi
   tau-pressure 2.0
   respa-inner  4
   randomseed   1
   )**";

   double ref_ekin[] = {1630.8078, 1640.1455, 1632.0421, 1640.3117, 1649.4726};
   double ref_epot[] = {-9180.0031, -9190.2295, -9183.8009, -9191.9444, -9200.7501};
   double ref_latlen[] = {29.856340, 29.856340, 29.856340, 29.852355, 29.852355, 29.852355, 29.854732, 29.854732,
      29.854732, 29.850238, 29.850238, 29.850238, 29.850166, 29.850166, 29.850166};
   double ref_latang[] = {90.000000, 90.000000, 90.000000, 90.000000, 90.000000, 90.000000, 90.000000, 90.000000,
      90.000000, 90.000000, 90.000000, 90.000000, 90.000000, 90.000000, 90.000000};

   const char* k = "test_water30.key";
   const char* d = "test_water30.dyn";
   const char* x = "test_water30.xyz";

   std::string k0 = txt_intg;
   TestFile fke(TINKER9_DIRSTR "/test/file/water30/water30.key", k, k0);

   TestFile fd(TINKER9_DIRSTR "/test/file/water30/water30_iso.dyn", d);
   TestFile fx(TINKER9_DIRSTR "/test/file/water30/water30_iso.xyz", x);
   TestFile fp(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");

   const char* argv[] = {"dummy", x};
   int argc = 2;
   TestSession session(argc, argv);
   testMdInit(298., 1.);

   rc_flag = usage_;
   session.init();

   const double dt_ps = 0.002;
   const int nsteps = 5;
   const double eps_e = 0.0001;
   const double eps_l = 1e-6;
   std::vector<double> epots, eksums, latlen, latang;
   int old = inform::iwrite;
   inform::iwrite = 1;
   ThermostatEnum thermostat = ThermostatEnum::NHC;
   BarostatEnum barostat = BarostatEnum::BUSSI;
   intg = new RespaIntegrator(thermostat, barostat);
   for (int i = 1; i <= nsteps; ++i) {
      intg->dynamic(i, dt_ps);
      T_prec temp;
      kinetic(temp);
      epots.push_back(esum);
      eksums.push_back(eksum);
      boxGetCurrent(dup_buf_box);
      boxSetTinker(dup_buf_box);
      latlen.push_back(boxes::xbox);
      latlen.push_back(boxes::ybox);
      latlen.push_back(boxes::zbox);
      latang.push_back(boxes::alpha);
      latang.push_back(boxes::beta);
      latang.push_back(boxes::gamma);
   }
   inform::iwrite = old;

   delete intg;
   intg = nullptr;
   session.end();

   for (int i = 0; i < nsteps; ++i) {
      REQUIRE(epots[i] == Approx(ref_epot[i]).margin(eps_e));
      REQUIRE(eksums[i] == Approx(ref_ekin[i]).margin(eps_e));
   }

   for (int i = 0; i < 3 * nsteps; ++i) {
      REQUIRE(latlen[i] == Approx(ref_latlen[i]).margin(eps_l));
      REQUIRE(latang[i] == Approx(ref_latang[i]).margin(eps_l));
   }

   TestRemoveFileOnExit("test_water30.arc");
   bath::kelvin = 0.;
   bath::atmsph = 0.;
   bath::isothermal = 0;
   bath::isobaric = 0;
}

TEST_CASE("NPT-Bussi-Semiiso", "[ff][npt][Bussi][semiiso][L4]")
{
   const char* txt_intg = R"**(
   integrator   respa
   thermostat   nose-hoover
   barostat     bussi
   tau-pressure 2.0
   respa-inner  4
   randomseed   1
   pressure     semi
   )**";

   double ref_ekin[] = {2483.6009, 2491.2271, 2502.6250, 2479.2909, 2534.6026};
   double ref_epot[] = {-7260.0708, -7269.9113, -7282.9434, -7256.1782, -7312.3660};
   double ref_latlen[] = {36.249871, 36.249871, 27.977816, 36.252843, 36.252843, 27.972122, 36.252561, 36.252561,
      27.975256, 36.252182, 36.252182, 27.972261, 36.253807, 36.253807, 27.973773};
   double ref_latang[] = {90.000000, 90.000000, 90.000000, 90.000000, 90.000000, 90.000000, 90.000000, 90.000000,
      90.000000, 90.000000, 90.000000, 90.000000, 90.000000, 90.000000, 90.000000};

   const char* k = "test_water30.key";
   const char* d = "test_water30.dyn";
   const char* x = "test_water30.xyz";

   std::string k0 = txt_intg;
   TestFile fke(TINKER9_DIRSTR "/test/file/water30/water30.key", k, k0);

   TestFile fd(TINKER9_DIRSTR "/test/file/water30/water30_semiiso.dyn", d);
   TestFile fx(TINKER9_DIRSTR "/test/file/water30/water30_semiiso.xyz", x);
   TestFile fp(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");

   const char* argv[] = {"dummy", x};
   int argc = 2;
   TestSession session(argc, argv);
   testMdInit(298., 1.);

   rc_flag = usage_;
   session.init();

   const double dt_ps = 0.002;
   const int nsteps = 5;
   const double eps_e = 0.0001;
   const double eps_l = 1e-6;
   std::vector<double> epots, eksums, latlen, latang;
   int old = inform::iwrite;
   inform::iwrite = 1;
   ThermostatEnum thermostat = ThermostatEnum::NHC;
   BarostatEnum barostat = BarostatEnum::BUSSI;
   intg = new RespaIntegrator(thermostat, barostat);
   for (int i = 1; i <= nsteps; ++i) {
      intg->dynamic(i, dt_ps);
      T_prec temp;
      kinetic(temp);
      epots.push_back(esum);
      eksums.push_back(eksum);
      boxGetCurrent(dup_buf_box);
      boxSetTinker(dup_buf_box);
      latlen.push_back(boxes::xbox);
      latlen.push_back(boxes::ybox);
      latlen.push_back(boxes::zbox);
      latang.push_back(boxes::alpha);
      latang.push_back(boxes::beta);
      latang.push_back(boxes::gamma);
   }
   inform::iwrite = old;

   delete intg;
   intg = nullptr;
   session.end();

   for (int i = 0; i < nsteps; ++i) {
      REQUIRE(epots[i] == Approx(ref_epot[i]).margin(eps_e));
      REQUIRE(eksums[i] == Approx(ref_ekin[i]).margin(eps_e));
   }

   for (int i = 0; i < 3 * nsteps; ++i) {
      REQUIRE(latlen[i] == Approx(ref_latlen[i]).margin(eps_l));
      REQUIRE(latang[i] == Approx(ref_latang[i]).margin(eps_l));
   }

   TestRemoveFileOnExit("test_water30.arc");
   bath::kelvin = 0.;
   bath::atmsph = 0.;
   bath::isothermal = 0;
   bath::isobaric = 0;
}

TEST_CASE("NPT-Bussi-Aniso", "[ff][npt][Bussi][aniso][L4]")
{
   const char* txt_intg = R"**(
   integrator   respa
   thermostat   nose-hoover
   barostat     bussi
   tau-pressure 2.0
   respa-inner  4
   randomseed   1
   pressure     aniso
   )**";

   double ref_ekin[] = {2395.1316, 2375.2157, 2405.8953, 2424.0660, 2417.4291};
   double ref_epot[] = {-7792.4430, -7772.7046, -7802.0534, -7820.9024, -7814.4314};
   double ref_latlen[] = {30.545563, 26.475237, 34.818195, 30.546440, 26.480260, 34.827251, 30.540042, 26.467732,
      34.826972, 30.535697, 26.463083, 34.828659, 30.543441, 26.456023, 34.841808};
   double ref_latang[] = {92.279010, 100.707326, 88.356676, 92.296240, 100.704386, 88.320012, 92.288353, 100.719537,
      88.360633, 92.274497, 100.698152, 88.357561, 92.275963, 100.709548, 88.342357};

   const char* k = "test_water30.key";
   const char* d = "test_water30.dyn";
   const char* x = "test_water30.xyz";

   std::string k0 = txt_intg;
   TestFile fke(TINKER9_DIRSTR "/test/file/water30/water30.key", k, k0);

   TestFile fd(TINKER9_DIRSTR "/test/file/water30/water30_aniso.dyn", d);
   TestFile fx(TINKER9_DIRSTR "/test/file/water30/water30_aniso.xyz", x);
   TestFile fp(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");

   const char* argv[] = {"dummy", x};
   int argc = 2;
   TestSession session(argc, argv);
   testMdInit(298., 1.);

   rc_flag = usage_;
   session.init();

   const double dt_ps = 0.002;
   const int nsteps = 5;
   const double eps_e = 0.0001;
   const double eps_l = 1e-6;
   std::vector<double> epots, eksums, latlen, latang;
   int old = inform::iwrite;
   inform::iwrite = 1;
   ThermostatEnum thermostat = ThermostatEnum::NHC;
   BarostatEnum barostat = BarostatEnum::BUSSI;
   intg = new RespaIntegrator(thermostat, barostat);
   for (int i = 1; i <= nsteps; ++i) {
      intg->dynamic(i, dt_ps);
      T_prec temp;
      kinetic(temp);
      epots.push_back(esum);
      eksums.push_back(eksum);
      boxGetCurrent(dup_buf_box);
      boxSetTinker(dup_buf_box);
      latlen.push_back(boxes::xbox);
      latlen.push_back(boxes::ybox);
      latlen.push_back(boxes::zbox);
      latang.push_back(boxes::alpha);
      latang.push_back(boxes::beta);
      latang.push_back(boxes::gamma);
   }
   inform::iwrite = old;

   delete intg;
   intg = nullptr;
   session.end();

   for (int i = 0; i < nsteps; ++i) {
      REQUIRE(epots[i] == Approx(ref_epot[i]).margin(eps_e));
      REQUIRE(eksums[i] == Approx(ref_ekin[i]).margin(eps_e));
   }

   for (int i = 0; i < 3 * nsteps; ++i) {
      REQUIRE(latlen[i] == Approx(ref_latlen[i]).margin(eps_l));
      REQUIRE(latang[i] == Approx(ref_latang[i]).margin(eps_l));
   }

   TestRemoveFileOnExit("test_water30.arc");
   bath::kelvin = 0.;
   bath::atmsph = 0.;
   bath::isothermal = 0;
   bath::isobaric = 0;
}

TEST_CASE("NPT-Monte-Iso", "[ff][npt][Monte][iso][L4]")
{
   const char* txt_intg = R"**(
   integrator   respa
   thermostat   nose-hoover
   barostat     montecarlo
   volume-trial 1
   respa-inner  4
   randomseed   1
   )**";

   double ref_ekin[] = {1630.7613, 1639.6501, 1632.2015, 1640.8841, 1650.4826};
   double ref_epot[] = {-9181.0131, -9191.1161, -9185.8960, -9193.7436, -9201.9307};
   double ref_latlen[] = {29.835733, 29.835733, 29.835733, 29.837187, 29.837187, 29.837187, 29.800276, 29.800276,
      29.800276, 29.832554, 29.832554, 29.832554, 29.847617, 29.847617, 29.847617};
   double ref_latang[] = {90.000000, 90.000000, 90.000000, 90.000000, 90.000000, 90.000000, 90.000000, 90.000000,
      90.000000, 90.000000, 90.000000, 90.000000, 90.000000, 90.000000, 90.000000};

   const char* k = "test_water30.key";
   const char* d = "test_water30.dyn";
   const char* x = "test_water30.xyz";

   std::string k0 = txt_intg;
   TestFile fke(TINKER9_DIRSTR "/test/file/water30/water30.key", k, k0);

   TestFile fd(TINKER9_DIRSTR "/test/file/water30/water30_iso.dyn", d);
   TestFile fx(TINKER9_DIRSTR "/test/file/water30/water30_iso.xyz", x);
   TestFile fp(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");

   const char* argv[] = {"dummy", x};
   int argc = 2;
   TestSession session(argc, argv);
   testMdInit(298., 1.);

   rc_flag = usage_ & ~calc::md;
   session.init();
   rc_flag = usage_;

   const double dt_ps = 0.002;
   const int nsteps = 5;
   const double eps_e = 0.0001;
   const double eps_l = 1e-6;
   std::vector<double> epots, eksums, latlen, latang;
   int old = inform::iwrite;
   inform::iwrite = 1;
   ThermostatEnum thermostat = ThermostatEnum::NHC;
   BarostatEnum barostat = BarostatEnum::MONTECARLO;
   intg = new RespaIntegrator(thermostat, barostat);
   for (int i = 1; i <= nsteps; ++i) {
      intg->dynamic(i, dt_ps);
      T_prec temp;
      kinetic(temp);
      epots.push_back(esum);
      eksums.push_back(eksum);
      boxGetCurrent(dup_buf_box);
      boxSetTinker(dup_buf_box);
      latlen.push_back(boxes::xbox);
      latlen.push_back(boxes::ybox);
      latlen.push_back(boxes::zbox);
      latang.push_back(boxes::alpha);
      latang.push_back(boxes::beta);
      latang.push_back(boxes::gamma);
   }
   inform::iwrite = old;

   delete intg;
   intg = nullptr;
   rc_flag = usage_ & ~calc::md;
   session.end();

   for (int i = 0; i < nsteps; ++i) {
      REQUIRE(epots[i] == Approx(ref_epot[i]).margin(eps_e));
      REQUIRE(eksums[i] == Approx(ref_ekin[i]).margin(eps_e));
   }

   for (int i = 0; i < 3 * nsteps; ++i) {
      REQUIRE(latlen[i] == Approx(ref_latlen[i]).margin(eps_l));
      REQUIRE(latang[i] == Approx(ref_latang[i]).margin(eps_l));
   }

   TestRemoveFileOnExit("test_water30.arc");
   bath::kelvin = 0.;
   bath::atmsph = 0.;
   bath::isothermal = 0;
   bath::isobaric = 0;
}

TEST_CASE("NPT-Monte-Semiiso", "[ff][npt][Monte][semiiso][L4]")
{
   const char* txt_intg = R"**(
   integrator   respa
   thermostat   nose-hoover
   barostat     montecarlo
   volume-trial 1
   respa-inner  4
   randomseed   1
   pressure     semi
   )**";

   double ref_ekin[] = {2483.2001, 2490.7130, 2503.0679, 2479.2190, 2534.0016};
   double ref_epot[] = {-7260.0708, -7269.4032, -7282.8047, -7256.8510, -7313.8268};
   double ref_latlen[] = {36.250908, 36.250908, 27.983082, 36.252860, 36.252860, 27.984588, 36.252860, 36.252860,
      27.988686, 36.235927, 36.235927, 27.988686, 36.235927, 36.235927, 27.923599};
   double ref_latang[] = {90.000000, 90.000000, 90.000000, 90.000000, 90.000000, 90.000000, 90.000000, 90.000000,
      90.000000, 90.000000, 90.000000, 90.000000, 90.000000, 90.000000, 90.000000};

   const char* k = "test_water30.key";
   const char* d = "test_water30.dyn";
   const char* x = "test_water30.xyz";

   std::string k0 = txt_intg;
   TestFile fke(TINKER9_DIRSTR "/test/file/water30/water30.key", k, k0);

   TestFile fd(TINKER9_DIRSTR "/test/file/water30/water30_semiiso.dyn", d);
   TestFile fx(TINKER9_DIRSTR "/test/file/water30/water30_semiiso.xyz", x);
   TestFile fp(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");

   const char* argv[] = {"dummy", x};
   int argc = 2;
   TestSession session(argc, argv);
   testMdInit(298., 1.);

   rc_flag = usage_ & ~calc::md;
   session.init();
   rc_flag = usage_;

   const double dt_ps = 0.002;
   const int nsteps = 5;
   const double eps_e = 0.0001;
   const double eps_l = 1e-6;
   std::vector<double> epots, eksums, latlen, latang;
   int old = inform::iwrite;
   inform::iwrite = 1;
   ThermostatEnum thermostat = ThermostatEnum::NHC;
   BarostatEnum barostat = BarostatEnum::MONTECARLO;
   intg = new RespaIntegrator(thermostat, barostat);
   for (int i = 1; i <= nsteps; ++i) {
      intg->dynamic(i, dt_ps);
      T_prec temp;
      kinetic(temp);
      epots.push_back(esum);
      eksums.push_back(eksum);
      boxGetCurrent(dup_buf_box);
      boxSetTinker(dup_buf_box);
      latlen.push_back(boxes::xbox);
      latlen.push_back(boxes::ybox);
      latlen.push_back(boxes::zbox);
      latang.push_back(boxes::alpha);
      latang.push_back(boxes::beta);
      latang.push_back(boxes::gamma);
   }
   inform::iwrite = old;

   delete intg;
   intg = nullptr;
   rc_flag = usage_ & ~calc::md;
   session.end();

   for (int i = 0; i < nsteps; ++i) {
      REQUIRE(epots[i] == Approx(ref_epot[i]).margin(eps_e));
      REQUIRE(eksums[i] == Approx(ref_ekin[i]).margin(eps_e));
   }

   for (int i = 0; i < 3 * nsteps; ++i) {
      REQUIRE(latlen[i] == Approx(ref_latlen[i]).margin(eps_l));
      REQUIRE(latang[i] == Approx(ref_latang[i]).margin(eps_l));
   }

   TestRemoveFileOnExit("test_water30.arc");
   bath::kelvin = 0.;
   bath::atmsph = 0.;
   bath::isothermal = 0;
   bath::isobaric = 0;
}

TEST_CASE("NPT-Monte-Aniso", "[ff][npt][Monte][aniso][L4]")
{
   const char* txt_intg = R"**(
   integrator   respa
   thermostat   nose-hoover
   barostat     montecarlo
   volume-trial 1
   respa-inner  4
   randomseed   1
   pressure     aniso
   )**";

   double ref_ekin[] = {2395.2322, 2375.9915, 2405.3009, 2422.3755, 2418.1604};
   double ref_epot[] = {-7792.4430, -7772.4746, -7802.7683, -7819.6740, -7814.3372};
   double ref_latlen[] = {30.546417, 26.474856, 34.816662, 30.548606, 26.476753, 34.819157, 30.548606, 26.476753,
      34.819157, 30.548606, 26.476753, 34.819157, 30.548606, 26.476753, 34.819157};
   double ref_latang[] = {92.286064, 100.715959, 88.330294, 92.286064, 100.715959, 88.330294, 92.286064, 100.715959,
      88.330294, 92.286064, 100.715959, 88.330294, 92.286064, 100.715959, 88.330294};

   const char* k = "test_water30.key";
   const char* d = "test_water30.dyn";
   const char* x = "test_water30.xyz";

   std::string k0 = txt_intg;
   TestFile fke(TINKER9_DIRSTR "/test/file/water30/water30.key", k, k0);

   TestFile fd(TINKER9_DIRSTR "/test/file/water30/water30_aniso.dyn", d);
   TestFile fx(TINKER9_DIRSTR "/test/file/water30/water30_aniso.xyz", x);
   TestFile fp(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");

   const char* argv[] = {"dummy", x};
   int argc = 2;
   TestSession session(argc, argv);
   testMdInit(298., 1.);

   rc_flag = usage_ & ~calc::md;
   session.init();
   rc_flag = usage_;

   const double dt_ps = 0.002;
   const int nsteps = 5;
   const double eps_e = 0.0001;
   const double eps_l = 1e-6;
   std::vector<double> epots, eksums, latlen, latang;
   int old = inform::iwrite;
   inform::iwrite = 1;
   ThermostatEnum thermostat = ThermostatEnum::NHC;
   BarostatEnum barostat = BarostatEnum::MONTECARLO;
   intg = new RespaIntegrator(thermostat, barostat);
   for (int i = 1; i <= nsteps; ++i) {
      intg->dynamic(i, dt_ps);
      T_prec temp;
      kinetic(temp);
      epots.push_back(esum);
      eksums.push_back(eksum);
      boxGetCurrent(dup_buf_box);
      boxSetTinker(dup_buf_box);
      latlen.push_back(boxes::xbox);
      latlen.push_back(boxes::ybox);
      latlen.push_back(boxes::zbox);
      latang.push_back(boxes::alpha);
      latang.push_back(boxes::beta);
      latang.push_back(boxes::gamma);
   }
   inform::iwrite = old;

   delete intg;
   intg = nullptr;
   rc_flag = usage_ & ~calc::md;
   session.end();

   for (int i = 0; i < nsteps; ++i) {
      REQUIRE(epots[i] == Approx(ref_epot[i]).margin(eps_e));
      REQUIRE(eksums[i] == Approx(ref_ekin[i]).margin(eps_e));
   }

   for (int i = 0; i < 3 * nsteps; ++i) {
      REQUIRE(latlen[i] == Approx(ref_latlen[i]).margin(eps_l));
      REQUIRE(latang[i] == Approx(ref_latang[i]).margin(eps_l));
   }

   TestRemoveFileOnExit("test_water30.arc");
   bath::kelvin = 0.;
   bath::atmsph = 0.;
   bath::isothermal = 0;
   bath::isobaric = 0;
}

namespace {
// The shared Fortran/C++ rejection fixture uses 19 solves at the same perturbed
// geometries. ASPC stores 17 slots in Fortran (the last coefficient is zero) and
// 16 here; both histories are full and prediction is active before the trial.
// The caller ends the returned session.
std::unique_ptr<TestSession> loadWater30Predictor()
{
   const char* k = "test_water30.key";
   const char* x = "test_water30.xyz";
   TestFile fke(TINKER9_DIRSTR "/test/file/barostat/water30.key", k);
   TestFile fx(TINKER9_DIRSTR "/test/file/barostat/water30.xyz", x);
   TestFile fp(TINKER9_DIRSTR "/test/file/commit_6fe8e913/water03.prm");

   const char* argv[] = {"dummy", x};
   int argc = 2;
   auto session = std::make_unique<TestSession>(argc, argv);
   testMdInit(298., 1.);
   rc_flag = usage_;
   session->init();
   REQUIRE(n == 2700);
   REQUIRE(use(Potent::POLAR));
   REQUIRE(polpred == UPred::ASPC);
   REQUIRE_FALSE(polpot::use_tholed);
   REQUIRE(bath::kelvin == 298.);
   REQUIRE(bath::atmsph == 1.);
   REQUIRE(bath::voltrial == 1);
   REQUIRE(bath::volmove == 10.);
   REQUIRE(FstrView(bath::volscale) == "MOLECULAR");

   std::vector<pos_prec> xb(n);
   for (int step = 0; step < 19; ++step) {
      darray::copyout(g::q0, n, xb.data(), xpos);
      waitFor(g::q0);
      for (int i = 0; i < n; ++i)
         xb[i] += 0.01 * ((i + step) % 3 - 1);
      darray::copyin(g::q0, n, xpos, xb.data());
      waitFor(g::q0);
      copyPosToXyz(true);
      energy(calc::v1);
   }
   return session;
}

std::vector<real> grab(real (*dev)[3])
{
   std::vector<real> v(3 * n);
   darray::copyout(g::q0, n, reinterpret_cast<real(*)[3]>(v.data()), dev);
   waitFor(g::q0);
   return v;
}

// A rejected Monte Carlo volume move: the trial energy solves the induced
// dipoles at the trial geometry, and the reject restores them along with the
// coordinates. The predictor history never sees the trial.
void checkRejectKeepsInduced()
{
   real(*slots[])[3] = {udalt_00, udalt_01, udalt_02, udalt_03, udalt_04, udalt_05, udalt_06, udalt_07, udalt_08,
      udalt_09, udalt_10, udalt_11, udalt_12, udalt_13, udalt_14, udalt_15};
   real(*pslots[])[3] = {upalt_00, upalt_01, upalt_02, upalt_03, upalt_04, upalt_05, upalt_06, upalt_07, upalt_08,
      upalt_09, upalt_10, upalt_11, upalt_12, upalt_13, upalt_14, upalt_15};
   REQUIRE(nualt >= maxualt);
   const auto uind0 = grab(uind);
   const auto uinp0 = grab(uinp);
   const auto udir0 = grab(udir);
   const auto udirp0 = grab(udirp);
   std::vector<std::vector<real>> slots0, pslots0;
   for (int i = 0; i < maxualt; ++i) {
      slots0.push_back(grab(slots[i]));
      pslots0.push_back(grab(pslots[i]));
   }
   const int nualt0 = nualt;
   std::vector<pos_prec> xb(n), yb(n), zb(n);
   darray::copyout(g::q0, n, xb.data(), xpos);
   darray::copyout(g::q0, n, yb.data(), ypos);
   darray::copyout(g::q0, n, zb.data(), zpos);
   waitFor(g::q0);
   Box box0;
   boxGetCurrent(box0);
   constexpr energy_prec rejectEnergy = -1.0e30;

   {
      MonteCarloBarostat mc;
      // an old energy far below any trial energy rejects the move for certain
      monteCarloBarostat(rejectEnergy, 298., false, false);
   }

   std::vector<pos_prec> xa(n), ya(n), za(n);
   darray::copyout(g::q0, n, xa.data(), xpos);
   darray::copyout(g::q0, n, ya.data(), ypos);
   darray::copyout(g::q0, n, za.data(), zpos);
   waitFor(g::q0);
   REQUIRE(xa == xb);
   REQUIRE(ya == yb);
   REQUIRE(za == zb);
   REQUIRE(esum == rejectEnergy);
   Box box1;
   boxGetCurrent(box1);
   REQUIRE(box1.box_shape == box0.box_shape);
   const real3 vectors0[] = {box0.lvec1, box0.lvec2, box0.lvec3, box0.recipa, box0.recipb, box0.recipc};
   const real3 vectors1[] = {box1.lvec1, box1.lvec2, box1.lvec3, box1.recipa, box1.recipb, box1.recipc};
   for (int i = 0; i < 6; ++i) {
      REQUIRE(vectors1[i].x == vectors0[i].x);
      REQUIRE(vectors1[i].y == vectors0[i].y);
      REQUIRE(vectors1[i].z == vectors0[i].z);
   }
   REQUIRE(grab(uind) == uind0);
   REQUIRE(grab(uinp) == uinp0);
   REQUIRE(grab(udir) == udir0);
   REQUIRE(grab(udirp) == udirp0);
   REQUIRE(nualt == nualt0);
   for (int i = 0; i < maxualt; ++i) {
      REQUIRE(grab(slots[i]) == slots0[i]);
      REQUIRE(grab(pslots[i]) == pslots0[i]);
   }
}
}

TEST_CASE("NPT-Monte-Reject-Keeps-Induced", "[ff][npt][Monte][reject][L4]")
{
   auto session = loadWater30Predictor();
   checkRejectKeepsInduced();
   session->end();
}

TEST_CASE("NPT-Monte-Reject-After-Expol", "[ff][npt][Monte][reject][L4]")
{
   // A HIPPO system with exchange polarization first. Its polinv and polscale
   // stay dangling after finish(), so a snapshot that picked its buffers by
   // pointer rather than by use_expol read freed memory in the AMOEBA system.
   {
      const char* x = "water30_2.xyz";
      TestFile fx(TINKER9_DIRSTR "/test/file/tinkernist/water30_2.xyz", x);
      TestFile fk(TINKER9_DIRSTR "/test/file/tinkernist/water30_2.key");
      TestFile fp(TINKER9_DIRSTR "/test/file/commit_aad9340c/water21.prm");

      const char* argv[] = {"dummy", x};
      int argc = 2;
      TestSession session(argc, argv);
      rc_flag = calc::xyz | calc::vmask;
      session.init();
      REQUIRE(polpot::use_expol);
      energy(calc::v0);
      session.end();
   }

   auto session = loadWater30Predictor();
   REQUIRE_FALSE(polpot::use_expol);
   checkRejectKeepsInduced();
   session->end();
}

#if TINKER_GPULANG_CUDA
namespace {
// The six atom ion and water box of the Fortran case (test_barostat.f:
// test_barostat_ost): periodic, no polarization, with orthogonal space
// tempering at a main lambda of one half. The caller ends the returned session.
std::unique_ptr<TestSession> loadIonwatOst()
{
   const std::string files = TINKER9_DIRSTR "/test/file/";
   const char* x = "ionwat.xyz";
   const char* k = "24_ionwat_ewald_l05.key";
   TestFile fx(files + "testlmda/ionwat.xyz", x);
   TestFile fk(files + "testlmda/24_ionwat_ewald_l05.key", k);
   TestFile fp(files + "commit_ebe3611e/amoeba09.prm");

   const char* argv[] = {"dummy", x, "-k", k};
   int argc = 4;
   auto session = std::make_unique<TestSession>(argc, argv);
   testMdInit(298., 1.);
   rc_flag = usage_ & ~calc::md;
   session->init();
   REQUIRE(n == 6);
   REQUIRE(use_ost);
   REQUIRE(bath::kelvin == 298.);
   return session;
}

template <class T>
std::vector<T> grab1(const T* dev)
{
   std::vector<T> v(n);
   darray::copyout(g::q0, n, v.data(), dev);
   waitFor(g::q0);
   return v;
}
}

TEST_CASE("NPT-Monte-OST", "[ff][npt][Monte][ost][L4]")
{
   // The bias of orthogonal space tempering follows dU/dlambda and so changes
   // with the box: a rejected volume move leaves the lambda derivatives, the
   // saved bias and the forces as they were, and an accepted move returns the
   // energy, lambda derivative and bias of the new box while the forces of the
   // step stay in place (test_barostat.f:test_barostat_ost).
   TestLmdaFlagGuard guard;
   auto session = loadIonwatOst();
   const int voltrial0 = bath::voltrial;
   const double volmove0 = bath::volmove;
   FstrView volscale = bath::volscale;
   const std::string volscale0 = volscale.trim();
   bath::voltrial = 1;
   bath::volmove = 200.;
   volscale = "MOLECULAR";
   const T_prec temp = 298.;

   // deposit one gaussian off center in dU/dlambda, so the bias has a slope
   // along dU/dlambda at the current configuration
   energy(calc::v4);
   lmdaavg = lambda;
   dedlavg = dedl + 0.5 * wfhist;
   ostDeposit(1);
   energy(calc::v4);
   const energy_prec e0 = esum;
   REQUIRE(std::fabs(bdgdfl) > 1.0e-6);

   const auto x0 = grab1(xpos), y0 = grab1(ypos), z0 = grab1(zpos);
   const auto gx0 = grab1(gx), gy0 = grab1(gy), gz0 = grab1(gz);
   Box box0;
   boxGetCurrent(box0);
   const energy_prec dedl0 = dedl, d2edl20 = d2edl2;
   const double bgbias0 = bgbias, bdgdl0 = bdgdl, bdgdfl0 = bdgdfl;
   const double bostlmda0 = bostlmda, lmdadfdl0 = lmdadfdl;

   // the barostat owns device arrays, so it has to go before the session ends
   {
      MonteCarloBarostat mc;

      // an old energy far below any trial energy rejects the move
      constexpr energy_prec rejectEnergy = -1.0e30;
      monteCarloBarostat(rejectEnergy, temp, false, false);
      REQUIRE(esum == rejectEnergy);
      Box box1;
      boxGetCurrent(box1);
      REQUIRE(box1.lvec1.x == box0.lvec1.x);
      REQUIRE(grab1(xpos) == x0);
      REQUIRE(grab1(ypos) == y0);
      REQUIRE(grab1(zpos) == z0);
      REQUIRE(grab1(gx) == gx0);
      REQUIRE(grab1(gy) == gy0);
      REQUIRE(grab1(gz) == gz0);
      REQUIRE(dedl == dedl0);
      REQUIRE(d2edl2 == d2edl20);
      REQUIRE(bgbias == bgbias0);
      REQUIRE(bdgdl == bdgdl0);
      REQUIRE(bdgdfl == bdgdfl0);
      REQUIRE(bostlmda == bostlmda0);
      REQUIRE(lmdadfdl == lmdadfdl0);

      // an old energy far above the trial energy accepts the move
      monteCarloBarostat(e0 + 200., temp, false, false);
      boxGetCurrent(box1);
      REQUIRE(box1.lvec1.x != box0.lvec1.x);
      REQUIRE(grab1(gx) == gx0);
      REQUIRE(grab1(gy) == gy0);
      REQUIRE(grab1(gz) == gz0);
      const energy_prec eacc = esum, dedlacc = dedl;
      const double biasacc = bgbias - bostlmda;
      REQUIRE(std::fabs(dedlacc - dedl0) > 1.0e-6);
      energy(calc::v4);
      CAPTURE(eacc, esum, dedlacc, dedl, biasacc, bgbias - bostlmda);
      REQUIRE(std::fabs(dedlacc - dedl) <= 1.0e-6);
      REQUIRE(std::fabs(biasacc - (bgbias - bostlmda)) <= 1.0e-8);
      REQUIRE(std::fabs(eacc - esum) <= 1.0e-6);
   }

   bath::voltrial = voltrial0;
   bath::volmove = volmove0;
   volscale = volscale0;
   session->end();
   bath::kelvin = 0.;
   bath::atmsph = 0.;
   bath::isothermal = 0;
   bath::isobaric = 0;
}

TEST_CASE("OST-Update-At-Step-End", "[ff][npt][ost][L4]")
{
   // The integrator leaves the adaptive bias and the lambda particle alone;
   // they are advanced by lmdaWinDyn() once the step is complete, so a Monte
   // Carlo box change in the step sees the lambda and bias of its force call.
   TestLmdaFlagGuard guard;
   auto session = loadIonwatOst();
   int old = inform::iwrite;
   inform::iwrite = 1;
   rc_flag = usage_;
   intg = new VerletIntegrator(ThermostatEnum::NONE, BarostatEnum::NONE);

   const double sentinel = 12345.;
   const double lmda0 = lambda;
   deffdl = sentinel;
   intg->dynamic(1, 0.001);
   REQUIRE(deffdl == sentinel);
   REQUIRE(lambda == lmda0);

   const double eff = dedl + bdgdl + bdgdfl * d2edl2 - lmdadfdl;
   lmdaWinDyn(1);
   REQUIRE(std::fabs(deffdl - eff) <= 1.0e-10);
   REQUIRE(deffdl != sentinel);

   inform::iwrite = old;
   delete intg;
   intg = nullptr;
   rc_flag = usage_ & ~calc::md;
   session->end();
   bath::kelvin = 0.;
   bath::atmsph = 0.;
   bath::isothermal = 0;
   bath::isobaric = 0;
}

TEST_CASE("OST-Dlmda-Only-Step", "[ff][ost][L4]")
{
   // A lambda dynamics step that does not save its energy keeps only the lambda
   // derivatives and the bias (calc::dlmda_only): its energy reads as stale,
   // the energy calls after it find the full energy, and the lambda
   // derivatives, bias and forces are those of a full call.
   TestLmdaFlagGuard guard;
   // Guards destroyed in reverse order put everything back even when a check
   // fails: the dynamics state before the session ends, since the session
   // would otherwise end with calc::md set and free mdsave events it never
   // made, and the bath after it ends.
   struct BathReset
   {
      ~BathReset()
      {
         bath::kelvin = 0.;
         bath::atmsph = 0.;
         bath::isothermal = 0;
         bath::isobaric = 0;
      }
   } bathReset;
   auto session = loadIonwatOst();
   struct MdReset
   {
      int iwrite = inform::iwrite;
      ~MdReset()
      {
         inform::iwrite = iwrite;
         delete intg;
         intg = nullptr;
         rc_flag = usage_ & ~calc::md;
      }
   } mdReset;
   inform::iwrite = 1000;

   // deposit one gaussian off center in dU/dlambda, so the bias and its force
   // along the dU/dlambda gradient are not zero
   energy(calc::v4);
   lmdaavg = lambda;
   dedlavg = dedl + 0.5 * wfhist;
   ostDeposit(1);

   rc_flag = usage_;
   intg = new VerletIntegrator(ThermostatEnum::NONE, BarostatEnum::NONE);

   // run-to-run noise of a mixed-precision energy call, from its float atomics
   auto near = [](double a, double b, double rel) { return std::fabs(a - b) <= rel * std::fmax(1.0, std::fabs(b)); };
   auto grad = [] {
      std::vector<double> g(3 * n);
      copyGradient(calc::grad, &g[0], &g[n], &g[2 * n]);
      return g;
   };
   auto check = [&](bool stale) {
      CAPTURE(stale);
      REQUIRE((esum_epoch != xyz_epoch) == stale);
      const double dedl0 = dedl, d2edl20 = d2edl2, bias0 = bgbias - bostlmda, bdgdfl0 = bdgdfl;
      const energy_prec e0 = esum;
      const auto g0 = grad();
      CAPTURE(bias0, bdgdfl0);
      REQUIRE(std::fabs(bias0) > 1.0e-6);
      REQUIRE(std::fabs(bdgdfl0) > 1.0e-6);
      if (stale)
         REQUIRE(std::fabs(e0 - bias0) <= 1.0e-10);

      energy(calc::v4);
      REQUIRE(esum_epoch == xyz_epoch);
      CAPTURE(e0, esum, dedl0, dedl, d2edl20, d2edl2, bgbias - bostlmda, bdgdfl);
      REQUIRE(near(dedl, dedl0, 1.0e-6));
      REQUIRE(near(d2edl2, d2edl20, 1.0e-6));
      REQUIRE(near(bgbias - bostlmda, bias0, 1.0e-6));
      REQUIRE(near(bdgdfl, bdgdfl0, 1.0e-6));
      if (not stale)
         REQUIRE(near(esum, e0, 1.0e-6));
      else
         REQUIRE(std::fabs(esum - e0) > 1.0e-6);
      // the terms lambda does not drive ran without their energy, a kernel
      // version whose mixed-precision forces differ by round-off
      const auto g1 = grad();
      for (int i = 0; i < 3 * n; ++i) {
         CAPTURE(i, g0[i], g1[i]);
         REQUIRE(near(g1[i], g0[i], 1.0e-4));
      }
   };

   // a step that does not save keeps only the lambda derivatives
   intg->dynamic(1, 0.001);
   check(true);

   // the energy call outside a step finds the full energy even right after one
   intg->dynamic(2, 0.001);
   energy(calc::v4);
   REQUIRE(esum_epoch == xyz_epoch);
   REQUIRE(std::fabs(esum - (bgbias - bostlmda)) > 1.0e-6);

   // a step that saves keeps the energy
   inform::iwrite = 3;
   intg->dynamic(3, 0.001);
   check(false);
}
#endif
